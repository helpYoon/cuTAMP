"""GraspGenX grasp generation and the hand's checks that filter each pick's grasps."""

from __future__ import annotations

from typing import TYPE_CHECKING

import functools
import hashlib
import importlib.util
import logging
import os
import platform
import random
import threading
from typing import Callable, Dict, NamedTuple, Optional, Sequence, Union

import numpy as np
import torch
import trimesh
from curobo.scene import Obstacle

from cutamp.utils.collision import sphere_to_sphere_overlap
from cutamp.stepping.stance import UNIT_M
from cutamp.utils.common import mat4x4_to_grasp_7dof, strict_fp32, transform_spheres

if TYPE_CHECKING:
    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.task_planning import PlanSkeleton

_log = logging.getLogger(__name__)


def drop_grasps(
    obj_from_G: torch.Tensor, hand_spheres: torch.Tensor, obj_spheres: torch.Tensor, obj_bottom_z: float, *,
    G_from_tool: torch.Tensor,
) -> torch.Tensor:
    """Return ``[K]`` bool, True where the hand placed at grasp ``obj_from_G`` stays above the object's bottom face
    and clear of the object's spheres."""
    # Placed in float64 because TF32 float32 matmuls would move the spheres.
    hand = transform_spheres(hand_spheres.double(), obj_from_G.double() @ G_from_tool.double())  # [K, S, 4], obj frame
    below = (hand[..., 2] - hand[..., 3] < obj_bottom_z).any(-1)
    touching = sphere_to_sphere_overlap(obj_spheres.double(), hand) > 0
    return ~(below | touching)


PUSH_STEP = UNIT_M / 2
"""m: how far apart ``push_depth`` checks the hand along a grasp's approach."""


def push_depth(obj_from_G: torch.Tensor, clear: Callable[[torch.Tensor], torch.Tensor], reach: float) -> torch.Tensor:
    """Return ``[K]`` metres each grasp can go on along its approach, the gripper's +z, and stop ``UNIT_M``, the
    planner's position tolerance, short of the first pose that is not ``clear``, looking at most ``reach`` ahead."""
    passed = obj_from_G.new_zeros(len(obj_from_G))  # steps before the first contact
    rows = torch.arange(len(obj_from_G), device=obj_from_G.device)
    for n in range(1, int(reach / PUSH_STEP) + 1):
        if not len(rows):
            break
        ahead = obj_from_G[rows].clone()
        ahead[:, :3, 3] += n * PUSH_STEP * ahead[:, :3, 2]
        rows = rows[clear(ahead)]
        passed[rows] = n
    return (passed * PUSH_STEP - UNIT_M).clamp(min=0)


def pads_touch(
    obj_from_G: torch.Tensor, pad_sweeps: torch.Tensor, mesh: trimesh.Trimesh, G_from_tool: torch.Tensor,
) -> torch.Tensor:
    """Return ``[K]`` bool, True where closing the hand at grasp ``obj_from_G`` brings the thumb's pad and at least
    one finger's pad within ``UNIT_M`` of ``mesh``, past its near edge along the approach: pads that close in front
    of the object slip off it."""
    if not len(obj_from_G):  # trimesh's closest_point refuses an empty query
        return torch.zeros(0, dtype=torch.bool, device=obj_from_G.device)
    obj_from_tool = obj_from_G.detach().double().cpu().numpy() @ G_from_tool.detach().double().cpu().numpy()
    sweeps = pad_sweeps.detach().double().cpu().numpy()
    points = np.einsum("kij,psj->kpsi", obj_from_tool[:, :3, :3], sweeps) + obj_from_tool[:, None, None, :3, 3]
    samples = points.reshape(-1, 3)
    # Only samples within UNIT_M of the mesh's bounding box can be within UNIT_M of its surface.
    near = ((samples >= mesh.bounds[0] - UNIT_M) & (samples <= mesh.bounds[1] + UNIT_M)).all(1)
    approach = obj_from_G[:, :3, 2].detach().double().cpu().numpy()
    along = np.einsum("kpsi,ki->kps", points, approach)
    near &= (along >= (mesh.vertices @ approach.T).min(0)[:, None, None]).reshape(-1)
    distance = np.full(len(samples), np.inf)
    if near.any():
        distance[near] = trimesh.proximity.closest_point(mesh, samples[near])[1]
    on = (distance.reshape(points.shape[:3]) <= UNIT_M).any(-1)  # [K, 5]: which pads close onto the object
    return torch.from_numpy(on[:, 0] & on[:, 1:].any(-1)).to(obj_from_G.device)


GRASP_GATE = 0.7
"""The lowest GraspGenX score a grasp may have to be a candidate, GraspGenX's own default threshold."""

GRASP_PROPOSALS = 2048
"""The number of grasps the planner asks GraspGenX for per object shape and hand, before any check."""

GRASP_SEED = 0
"""Seed of each shape's surface sample and of every generator right before GraspGenX runs."""

_README_FOLDERS = {
    "GRASPGENX_CHECKPOINT_DIR": "~/graspgenx-model/7c834043",
    "GRASPGENX_GRIPPER_CFG_DIR": "~/graspgenx-model/no-gripper-descriptions",
}
"""Each variable's folder as README.md's Installation section gives it."""


class GraspSet(NamedTuple):
    """One object shape's GraspGenX grasps and their scores."""

    grasps: torch.Tensor
    """``[K, 7]`` float32: GraspGenX's gripper frame in the object frame, as ``[x, y, z, qw, qx, qy, qz]``."""
    scores: torch.Tensor
    """``[K]`` float32 in [0, 1]: GraspGenX's discriminator scores."""


_SETS: dict[tuple, tuple[GraspSet, int, int]] = {}
"""Per shape, gripper description, checkpoint, device and budget: the grasp pool and its learned and box counts."""


def mesh_sha256(obj: Obstacle) -> str:
    """Return the sha256 of ``obj``'s unit-pose mesh vertices and faces, which same-shaped objects share."""
    mesh = obj.get_trimesh_mesh()
    digest = hashlib.sha256(np.ascontiguousarray(mesh.vertices, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(mesh.faces, dtype=np.int64).tobytes())
    return digest.hexdigest()


def _checked_model_dir() -> str:
    """Return the absolute ``GRASPGENX_CHECKPOINT_DIR`` after defaulting both GraspGenX folder variables to their
    README folders and checking that the folders exist."""
    for var, folder in _README_FOLDERS.items():
        os.environ[var] = os.path.abspath(os.path.expanduser(os.environ.get(var) or folder))
    ckpt, grippers = os.environ["GRASPGENX_CHECKPOINT_DIR"], os.environ["GRASPGENX_GRIPPER_CFG_DIR"]
    has_model = all(os.path.isfile(os.path.join(ckpt, "release", side, "config.yaml")) for side in ("gen", "dis"))
    if not (has_model and os.path.isdir(grippers)):
        raise RuntimeError(
            f"GraspGenX's model folders are missing: GRASPGENX_CHECKPOINT_DIR ({ckpt}) must hold "
            f"release/gen/config.yaml and release/dis/config.yaml, and GRASPGENX_GRIPPER_CFG_DIR ({grippers}) must be "
            "an existing folder. See README.md, Installation, the GraspGenX paragraph."
        )
    return ckpt


def _deterministic(fn):
    """Return ``fn`` wrapped to run with torch's deterministic algorithms on, restoring the caller's mode after."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        mode = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            return fn(*args, **kwargs)
        finally:
            torch.use_deterministic_algorithms(mode, warn_only=warn_only)

    wrapper.cutamp_deterministic = True
    return wrapper


@functools.cache
def _load_model(ckpt: str) -> tuple:
    """Return GraspGenX's ``(cfg, model)`` from checkpoint folder ``ckpt``, loaded once per process."""
    root = logging.getLogger()
    level, handlers = root.level, root.handlers[:]
    try:  # graspgenx's import changes the root logger, which is restored below
        import graspgenx  # noqa: F401
        from graspgenx import grasp_server
        from graspgenx.models.ptv3 import ptv3_vanilla
        from graspgenx.utils.checkpoint_io import load_model_cfg
    finally:
        root.setLevel(level)
        root.handlers[:] = handlers
    for name in ("graspgenx", "graspgenx.dataset.dataset"):  # dataset.py gives its logger its own INFO level
        logging.getLogger(name).setLevel(logging.WARNING)
    # PTv3's segment reduction is nondeterministic on CUDA, so it is wrapped to run deterministically.
    if not getattr(ptv3_vanilla.segment_csr_vanilla, "cutamp_deterministic", False):
        ptv3_vanilla.segment_csr_vanilla = _deterministic(ptv3_vanilla.segment_csr_vanilla)
    cfg = load_model_cfg(f"{ckpt}/release/gen", f"{ckpt}/release/dis")  # the latest epoch_*.pth of each
    # The model build draws from torch's CPU generator, so its state is restored afterwards.
    cpu_rng = torch.get_rng_state()
    try:
        return cfg, grasp_server.load_grasp_gen_model(cfg)
    finally:
        torch.set_rng_state(cpu_rng)


def _sampler(cfg, model, sweep_volume: dict):
    """Return GraspGenX's sampler on ``model`` for the gripper that ``sweep_volume`` describes."""
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.serving.types import FLAT_FIELD_ORDER, SweepVolumeParams

    flat = [x for field in FLAT_FIELD_ORDER for x in sweep_volume[field]]
    params = SweepVolumeParams.from_flat(flat, fingertip_depth=sweep_volume["fingertip_depth"])
    return GraspGenXSampler.from_sweep_volume(cfg, params, model=model)


_LOAD: Optional[threading.Thread] = None
"""The background load ``start_sampler_load`` started, if any."""


def start_sampler_load() -> None:
    """Start loading GraspGenX's model once per process on a background thread, which ``wait_for_sampler_load``
    joins."""
    global _LOAD
    if _LOAD is not None or importlib.util.find_spec("graspgenx") is None:
        return

    def load():
        try:
            _load_model(_checked_model_dir())
        except Exception:  # noqa: BLE001 — grasp_sets loads again and raises there
            pass

    # Not a daemon, so process exit waits for the load instead of killing it mid-copy.
    _LOAD = threading.Thread(target=load, name="graspgenx-load")
    _LOAD.start()


def wait_for_sampler_load() -> None:
    """Return once the background load, if one was started, has ended."""
    if _LOAD is not None:
        _LOAD.join()


def _bounded_grasp_proposals(points, sampler, budget):
    """Return GraspGenX's scored grasps for ``points`` from its box and diffusion generators, which share
    ``budget``."""
    from graspgenx.samplers.planner import run_planner_on_batch

    # Box proposals take five face centres times this many wrist rotations, and diffusion the rest.
    yaws = budget // 8
    return run_planner_on_batch(
        [points], sampler, planner="graspmoe" if yaws else "diffusion",
        num_grasps=budget - 5 * yaws, grasp_threshold=-1.0, topk_num_grasps=-1,
        moe_obb_density="dense-topandside", moe_obb_position_spacing_cm=0.0,
        moe_num_yaws=yaws, moe_z_offsets_cm=(0.0,),
        moe_obb_mode="advanced",  # the box fit by convex hull and rotating calipers
    )[0]


def grasp_sets(objs: Sequence[Obstacle], device: Union[torch.device, str], *,
               max_grasps: int, sweep_volume: dict, counts: dict) -> Dict[str, GraspSet]:
    """Return each of ``objs``' GraspGenX grasps keyed by name, made once per shape and gripper and seeded to repeat
    exactly, and write their counts into ``counts``."""
    if importlib.util.find_spec("graspgenx") is None:  # finds the package without running its first-import hook
        raise RuntimeError(
            "GraspGenX is not installed, and planning needs it: every picked object's grasps come from it "
            f"(cutamp/sampling/grasps.py). uv sync installs it on x86_64 only, and this machine is {platform.machine()}. "
            "See README.md, Installation, the GraspGenX paragraph."
        )
    if type(max_grasps) is not int or max_grasps < 1:
        raise ValueError("max_grasps must be a positive integer")
    ckpt = _checked_model_dir()
    sv = sweep_volume
    shape_of = {obj.name: (mesh_sha256(obj), sv["sha256"], ckpt, str(device), max_grasps) for obj in objs}
    new = {shape_of[obj.name]: obj for obj in objs if shape_of[obj.name] not in _SETS}
    if new:
        wait_for_sampler_load()  # a background load must end before the random state is saved
        rng = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()
        with strict_fp32():
            try:
                sampler = _sampler(*_load_model(ckpt), sv)
                for shape, obj in new.items():
                    mesh = obj.get_trimesh_mesh()
                    points = trimesh.sample.sample_surface(mesh, 3000, seed=GRASP_SEED)[0]  # not centred
                    # Seeding every generator here makes a cold model's grasps match a warm one's.
                    random.seed(GRASP_SEED)
                    np.random.seed(GRASP_SEED)
                    torch.manual_seed(GRASP_SEED)  # and every CUDA generator
                    grasps, scores, tags, _ = _bounded_grasp_proposals(points, sampler, max_grasps)
                    if len(grasps) > max_grasps:
                        raise RuntimeError(f"GraspGenX returned {len(grasps)} poses for a budget of {max_grasps}")
                    candidates = GraspSet(
                        mat4x4_to_grasp_7dof(torch.from_numpy(grasps).to(device)), torch.from_numpy(scores).to(device)
                    )
                    n_box, names = tags.count("obb"), ", ".join(n for n, s in shape_of.items() if s == shape)
                    _SETS[shape] = candidates, len(tags) - n_box, n_box
                    _log.debug(f"GraspGenX: {len(tags)} grasps for {names}, {len(tags) - n_box} diffusion and "
                               f"{n_box} box")
            finally:
                random.setstate(rng[0])
                np.random.set_state(rng[1])
                torch.set_rng_state(rng[2])
                torch.cuda.set_rng_state_all(rng[3])
    for name, shape in shape_of.items():
        _, learned, geometric = _SETS[shape]
        counts[name] = dict(requested=max_grasps, diffusion=learned, box=geometric,
                            total=learned + geometric, cached=shape not in new)
    return {name: _SETS[shape][0] for name, shape in shape_of.items()}


class NoGraspCandidates(ValueError):
    """The geometric gripper filters removed every grasp of the assigned hand."""


def pick_pools(world: TAMPWorld, plan_skeleton: PlanSkeleton) -> Dict[str, GraspSet]:
    """Return each pick's usable :class:`GraspSet` keyed by its grasp parameter, raising :class:`NoGraspCandidates`
    for a pick with none."""
    pools = {}
    for idx, ground_op in enumerate(plan_skeleton):
        if ground_op.operator.metadata.action_type != "pick":
            continue
        arm = ground_op.operator.metadata.arm
        obj, grasp, _q = ground_op.values
        candidates = world.grasp_candidates(obj, arm)
        if not len(candidates.grasps):
            counts = world.grasp_counts[(obj, arm)]
            raise NoGraspCandidates(f"{idx + 1}. {ground_op}: none of {obj}'s {counts[0]} grasps is left for the {arm} "
                                    f"hand: each scores under {GRASP_GATE}, or reaches below its bottom face or touches "
                                    f"it or the scene, or closes without the thumb's pad and a finger's on it (given, "
                                    f"over {GRASP_GATE}, by the spheres, kept) = {counts}")
        pools[grasp] = candidates
    return pools
