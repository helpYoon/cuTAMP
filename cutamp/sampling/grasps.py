"""Grasps. ``grasp_sets`` makes each object shape's grasps with GraspGenX, in this process, when a
skeleton first picks the object; the model loads once, on a background thread (``start_sampler_load``) when motion
planning is on, else on the first call. Init chooses among them, after ``drop_grasps`` removes those the hand can't
take. The motion solver's grasp geometry: each pick and place approaches along the grasp's axis and leaves the same
way, or lifts and comes in from above.

``world_from_ee`` is the hand's tool frame (``model.tool_frames``; the T1's ``*_base_link``), whose +x is GraspGenX's
approach axis (G's +z). The knobs are search settings, not robot limits.
"""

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
from typing import Dict, NamedTuple, Optional, Sequence, Union

import numpy as np
import torch
import trimesh
from curobo.scene import Obstacle
from curobo.types import DeviceCfg

from cutamp.utils.collision import sphere_to_sphere_overlap
from cutamp.robots.t1 import LEFT_TOOL_FRAME, get_t1_tool_from_ee, load_sweep_volume
from cutamp.stepping.stance import UNIT_M
from cutamp.utils.common import mat4x4_to_grasp_7dof, strict_fp32, transform_spheres

if TYPE_CHECKING:
    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.task_planning import PlanSkeleton

_log = logging.getLogger(__name__)


def drop_grasps(
    obj_from_G: torch.Tensor, hand_spheres: torch.Tensor, obj_spheres: torch.Tensor, obj_bottom_z: float, *,
    G_from_tool: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[K]`` bool, True where the hand can take the grasp ``obj_from_G`` ``[K, 4, 4]`` (G in the object frame). With
    the hand's spheres ``hand_spheres`` ``[S, 4]`` (its tool frame) placed at the grasp, it is dropped when either
    holds:

    - a sphere's lowest point (z - r, in the object frame) is below ``obj_bottom_z``, the object's bottom face. Objects
      stand upright on a support at every pick and place, so such a grasp goes into the support;
    - a sphere overlaps one of the object's own spheres ``obj_spheres`` ``[M, 4]`` (object frame). GN's collision row
      would push the hand off such a grasp's target, and the checker rejects the conf.

    ``G_from_tool`` ``[4, 4]``: the tool frame in G (the robot container's ``tool_from_ee`` of the hand's tool frame);
    None is the T1's (``*_base_link``, both hands alike).
    """
    if G_from_tool is None:
        G_from_tool = get_t1_tool_from_ee(DeviceCfg(device=obj_from_G.device))[LEFT_TOOL_FRAME]  # both hands share it
    # In float64: CUDA float32 matmuls run in TF32 here (torch.backends.cuda.matmul.allow_tf32 is on), which moves the
    # spheres by about 0.1 mm and flipped 3 of blocks_t1's 4,100 grasps per hand.
    hand = transform_spheres(hand_spheres.double(), obj_from_G.double() @ G_from_tool.double())  # [K, S, 4], obj frame
    below = (hand[..., 2] - hand[..., 3] < obj_bottom_z).any(-1)
    touching = sphere_to_sphere_overlap(obj_spheres.double(), hand) > 0
    return ~(below | touching)


def pads_touch(
    obj_from_G: torch.Tensor, pad_sweeps: torch.Tensor, mesh: trimesh.Trimesh, G_from_tool: torch.Tensor,
    tol: float = UNIT_M,
) -> torch.Tensor:
    """``[K]`` bool on ``obj_from_G``'s device, True where closing the hand at the grasp ``obj_from_G`` ``[K, 4, 4]``
    (G in the object frame) brings the thumb's pad and at least one finger's pad onto the object: some sample of the
    thumb's sweep, and some sample of one finger's, placed at the grasp (``obj_from_G @ G_from_tool``), lies within
    ``tol`` of ``mesh``'s surface. A whole-hand clamp holds an object only against its thumb: one caught under the
    ring and little fingers alone has nothing behind it, and GraspGenX, told only the clamp's boxes, cannot know that.

    ``pad_sweeps`` ``[5, S, 3]``: each touch pad's origin, thumb first, at S shapes from the open clamp to the closed,
    in the tool frame (the robot file's ``cutamp.pad_sweeps``). ``G_from_tool`` ``[4, 4]``: the tool frame in G.
    ``mesh``: the object's at the unit pose, so in the object frame. ``tol``: the position tolerance the planner holds
    a hand pose to; the sweeps' samples lie no further apart than it, so a pad that closes through the surface has a
    sample within it.
    """
    if not len(obj_from_G):  # trimesh's closest_point refuses an empty query
        return torch.zeros(0, dtype=torch.bool, device=obj_from_G.device)
    obj_from_tool = obj_from_G.detach().double().cpu().numpy() @ G_from_tool.detach().double().cpu().numpy()
    sweeps = pad_sweeps.detach().double().cpu().numpy()
    points = np.einsum("kij,psj->kpsi", obj_from_tool[:, :3, :3], sweeps) + obj_from_tool[:, None, None, :3, 3]
    _, distance, _ = trimesh.proximity.closest_point(mesh, points.reshape(-1, 3))
    on = (distance.reshape(points.shape[:3]) <= tol).any(-1)  # [K, 5]: which pads close onto the object
    return torch.from_numpy(on[:, 0] & on[:, 1:].any(-1)).to(obj_from_G.device)


# ---- GraspGenX's grasps, made in-process for the objects a skeleton picks -----------------------------------------

GRASP_GATE = 0.7  # GraspGenX/SKILL.md: "`grasp_threshold`: `0.7` keeps confident grasps"
"""The lowest GraspGenX score a grasp may have to be a candidate (``TAMPWorld.grasp_candidates``); GraspGenX's own
default threshold for a confident grasp."""

GRASP_PROPOSALS = 2048
"""The grasps the planner asks GraspGenX for, per object shape and hand description, before any check; not tied to the
number of candidates. Most fail the hand's checks: of the 75 x 15 mm part's 128 proposals one per T2 hand was left, of
2048 26 (left) and 34 (right). GraspGenX takes 0.13 s for 2048 and 0.08 s for 128 (RTX 4090, 2026-12-02)."""

GRASP_SEED = 0
"""Seeds each shape's surface sample, and every generator right before GraspGenX runs: every process, and a cold
sampler as well as a warm one, then gives the same grasps."""

_README_FOLDERS = {
    "GRASPGENX_CHECKPOINT_DIR": "~/graspgenx-model/7c834043",
    "GRASPGENX_GRIPPER_CFG_DIR": "~/graspgenx-model/no-gripper-descriptions",
}
"""Each variable's folder in README.md, Installation, the GraspGenX paragraph."""


class GraspSet(NamedTuple):
    """One object shape's GraspGenX grasps, every one kept with no threshold: a pick's particles take its usable ones
    in the order the grasp choice deals them (``sampling.grasp_choice``), or else in score order
    (``sampling.plan.sample_grasps_and_placements``)."""

    grasps: torch.Tensor
    """``[K, 7]`` float32 on the device: GraspGenX's gripper frame G in the object frame, ``[x, y, z, qw, qx, qy, qz]``
    (``utils.common.grasp_7dof_to_mat4x4``), with a unit quaternion."""
    scores: torch.Tensor
    """``[K]`` float32 in [0, 1]: GraspGenX's discriminator scores."""


_SETS: dict[tuple, tuple[GraspSet, int, int]] = {}
"""Per shape, gripper description, checkpoint, device and budget: the grasp pool and its learned and box counts."""


def mesh_sha256(obj: Obstacle) -> str:
    """The sha256 of the mesh the sphere fitting uses, ``obj.get_trimesh_mesh()`` at the unit pose: its float64
    vertices, then its int64 faces, both C-ordered. Same-shaped objects share it, whatever their poses."""
    mesh = obj.get_trimesh_mesh()
    digest = hashlib.sha256(np.ascontiguousarray(mesh.vertices, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(mesh.faces, dtype=np.int64).tobytes())
    return digest.hexdigest()


def _checked_model_dir() -> str:
    """The checked ``GRASPGENX_CHECKPOINT_DIR``. An unset or empty variable is set to its README folder
    (``_README_FOLDERS``), and every value is made absolute in ``os.environ`` (``load_model_cfg`` doesn't expand ``~``),
    so GraspGenX's first-import hook finds both folders and never clones."""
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
    """``fn`` with torch's deterministic algorithms on for each call; the caller's mode and warn-only flag come back
    after it."""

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
    """``(cfg, model)``: GraspGenX's config and model from the checkpoint folder ``ckpt``. Imports GraspGenX, keeping
    its logging out of cuTAMP's; makes PTv3's segment reduction deterministic; and loads the model's weights onto the
    GPU (538 MB). The model is gripper-independent: each gripper's sampler runs on it (``_sampler``). Cached: the model
    stays for the life of the process."""
    root = logging.getLogger()
    level, handlers = root.level, root.handlers[:]
    try:  # graspgenx's import sets the root logger to INFO and adds a stdout handler (utils/logging_config.py)
        import graspgenx  # noqa: F401
        from graspgenx import grasp_server
        from graspgenx.models.ptv3 import ptv3_vanilla
        from graspgenx.utils.checkpoint_io import load_model_cfg
    finally:
        root.setLevel(level)
        root.handlers[:] = handlers
    for name in ("graspgenx", "graspgenx.dataset.dataset"):  # dataset.py gives its logger its own INFO level
        logging.getLogger(name).setLevel(logging.WARNING)
    # PTv3's scatter_reduce_ (ptv3_vanilla.py:257-279) is nondeterministic on CUDA: seeded runs differ by up to 1.8 um.
    # Its callers look the name up at each call, so the wrapper reaches all of them.
    if not getattr(ptv3_vanilla.segment_csr_vanilla, "cutamp_deterministic", False):
        ptv3_vanilla.segment_csr_vanilla = _deterministic(ptv3_vanilla.segment_csr_vanilla)
    cfg = load_model_cfg(f"{ckpt}/release/gen", f"{ckpt}/release/dis")  # the latest epoch_*.pth: gen 736, dis 1056
    # The model build draws its initial weights from torch's CPU generator, and from no other. Put back here, so a
    # background load (start_sampler_load) leaves the generator as it found it. That holds only while no other thread
    # draws from it during the load: run_cutamp's setup, which the load overlaps, draws nothing.
    cpu_rng = torch.get_rng_state()
    try:
        return cfg, grasp_server.load_grasp_gen_model(cfg)
    finally:
        torch.set_rng_state(cpu_rng)


_load_sampler = _load_model
"""The model loader's former name, which T1's tests clear the cache by (``_load_sampler.cache_clear()``)."""


def _sampler(cfg, model, sweep_volume: dict):
    """GraspGenX's sampler for the gripper ``sweep_volume`` describes (``load_sweep_volume``'s form), on ``model``
    (``_load_model``). Building one draws no random numbers and loads nothing."""
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.serving.types import FLAT_FIELD_ORDER, SweepVolumeParams

    flat = [x for field in FLAT_FIELD_ORDER for x in sweep_volume[field]]
    params = SweepVolumeParams.from_flat(flat, fingertip_depth=sweep_volume["fingertip_depth"])
    return GraspGenXSampler.from_sweep_volume(cfg, params, model=model)


_LOAD: Optional[threading.Thread] = None
"""The background load ``start_sampler_load`` started, if any."""


def start_sampler_load() -> None:
    """Start loading GraspGenX's model (``_load_model``: the import and the weights, about 2 s) on a background
    thread, once per process, and return at once. ``grasp_sets`` waits for it and samples with that model, whatever
    the gripper, so the model loads once. It changes no process-wide setting. It does copy the weights to the GPU, so
    the caller must ``wait_for_sampler_load`` before any CUDA graph capture.

    Does nothing when GraspGenX or its model folders are missing, and a load that fails is tried again by
    ``grasp_sets``, which raises on its caller's thread."""
    global _LOAD
    if _LOAD is not None or importlib.util.find_spec("graspgenx") is None:
        return

    def load():
        try:
            _load_model(_checked_model_dir())
        except Exception:  # noqa: BLE001 — grasp_sets loads again and raises there
            pass

    # Not a daemon: a process that ends without picking anything still waits for the load, not killed mid-copy.
    _LOAD = threading.Thread(target=load, name="graspgenx-load")
    _LOAD.start()


def wait_for_sampler_load() -> None:
    """Return once the background load, if one was started, has ended."""
    if _LOAD is not None:
        _LOAD.join()


def _bounded_grasp_proposals(points, sampler, budget):
    """Budget both source generators before the discriminator scores their outputs."""
    from graspgenx.samplers.planner import run_planner_on_batch

    # Five OBB face centers, one depth, evenly spaced wrist rotations. Other proposals
    # come from one diffusion pass. The scalar API retries up to a minimum of 40.
    yaws = budget // 8
    return run_planner_on_batch(
        [points], sampler, planner="graspmoe" if yaws else "diffusion",
        num_grasps=budget - 5 * yaws, grasp_threshold=-1.0, topk_num_grasps=-1,
        moe_obb_density="dense-topandside", moe_obb_position_spacing_cm=0.0,
        moe_num_yaws=yaws, moe_z_offsets_cm=(0.0,),
    )[0]


def grasp_sets(objs: Sequence[Obstacle], device: Union[torch.device, str], *,
               max_grasps: int, counts: dict | None = None, sweep_volume: dict | None = None) -> Dict[str, GraspSet]:
    """Each object's GraspGenX grasps for the gripper ``sweep_volume`` describes, keyed by name, made in this process.

    ``sweep_volume``: the gripper's GraspGenX description, loaded (``load_sweep_volume``'s form, with its ``sha256``);
    None is T1's gripper (``load_sweep_volume()``). Every gripper samples on the one model (``_load_model``), and each
    gets its own grasps: same-shaped objects (``mesh_sha256``) share one ``GraspSet`` per description, and each shape
    and description is made once per process (``_SETS``). A new shape samples 3,000 points of its unit-pose mesh, in
    the object frame. Diffusion and geometric generation share ``max_grasps`` (the planner passes ``GRASP_PROPOSALS``)
    before scoring.

    The grasps repeat bit for bit across calls and processes: each run is seeded with ``GRASP_SEED`` and runs in FP32,
    with PTv3's segment reduction deterministic. The caller's random state (Python's, numpy's, torch's CPU and every
    CUDA generator) and both TF32 flags are restored afterwards.

    Call it only from ``run_cutamp``, which makes a skeleton's grasps on the main thread with no other CUDA work
    running, and in tests: deterministic mode and the TF32 pin are process-wide, which is safe only while no other CUDA
    work runs. The model is loaded once per process: by ``start_sampler_load``'s background thread when one was
    started, which a call that needs the model waits for, else by the first such call. A call that makes grasps builds
    its gripper's sampler on that model (``_sampler``).

    Every call first checks that GraspGenX is installed, which it is on x86_64 only (``pyproject.toml``), and then its
    model folders (``_checked_model_dir``), before anything imports ``graspgenx`` or touches CUDA. Either check raises
    ``RuntimeError`` naming the README.
    """
    if importlib.util.find_spec("graspgenx") is None:  # finds the package only: its first-import hook doesn't run
        raise RuntimeError(
            "GraspGenX is not installed, and planning needs it: every picked object's grasps come from it "
            f"(cutamp/sampling/grasps.py). uv sync installs it on x86_64 only, and this machine is {platform.machine()}. "
            "See README.md, Installation, the GraspGenX paragraph."
        )
    if type(max_grasps) is not int or max_grasps < 1:
        raise ValueError("max_grasps must be a positive integer")
    ckpt = _checked_model_dir()
    sv = load_sweep_volume() if sweep_volume is None else sweep_volume
    shape_of = {obj.name: (mesh_sha256(obj), sv["sha256"], ckpt, str(device), max_grasps) for obj in objs}
    new = {shape_of[obj.name]: obj for obj in objs if shape_of[obj.name] not in _SETS}
    if new:
        wait_for_sampler_load()  # before the random state is saved: a background load puts the CPU generator back
        rng = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()
        with strict_fp32():
            try:
                sampler = _sampler(*_load_model(ckpt), sv)
                for shape, obj in new.items():
                    mesh = obj.get_trimesh_mesh()
                    points = trimesh.sample.sample_surface(mesh, 3000, seed=GRASP_SEED)[0]  # not centred
                    # The model build draws from torch's CPU generator: seeding here makes a cold model match a
                    # warm one.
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
    if counts is not None:
        for name, shape in shape_of.items():
            _, learned, geometric = _SETS[shape]
            counts[name] = dict(requested=max_grasps, diffusion=learned, box=geometric,
                                total=learned + geometric, cached=shape not in new)
    return {name: _SETS[shape][0] for name, shape in shape_of.items()}


class NoGraspCandidates(ValueError):
    """The geometric gripper filters removed every grasp of the assigned hand."""


def pick_pools(world: TAMPWorld, plan_skeleton: PlanSkeleton) -> Dict[str, GraspSet]:
    """Each pick's :class:`GraspSet` (grasps ``[m, 7]`` and scores ``[m]``), keyed by its grasp parameter: every grasp
    its hand can take (``world.grasp_candidates``), top or side, from any direction. Raises
    :class:`NoGraspCandidates` for a pick whose hand can take none."""
    pools = {}
    for idx, ground_op in enumerate(plan_skeleton):
        if ground_op.operator.metadata.action_type != "pick":
            continue
        arm = ground_op.operator.metadata.arm
        obj, grasp, _q = ground_op.values
        candidates = world.grasp_candidates(obj, arm)
        if not len(candidates.grasps):
            counts = world.grasp_counts[(obj, arm)]
            thumb = (", or closes without the thumb's pad and a finger's on it"
                     if world.model.pad_sweeps is not None else "")
            raise NoGraspCandidates(f"{idx + 1}. {ground_op}: none of {obj}'s {counts[0]} grasps is left for the {arm} "
                                    f"hand: each scores under {GRASP_GATE}, or reaches below its bottom face or touches "
                                    f"it or the scene{thumb} (given, over {GRASP_GATE}, by the spheres, kept) = "
                                    f"{counts}")
        pools[grasp] = candidates
    return pools
