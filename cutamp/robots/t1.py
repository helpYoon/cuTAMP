"""
T1 Robot Module — Single-MotionPlanner Humanoid Support for cuTAMP
================================================================================

The planning model of the Booster T1, ``REAL_LEGS`` (a :class:`T1Model`): bfm_wm's pinned 33-DOF T1
(``assets/t1_29dof``), its legs on six massless base joints whose limits are the legs' reach, standing
on the home stance, its limits cut to route A's envelope (``assets/envelopes``). The 21-DOF simplified
model the paper's ablation arms ran on lives on branch ``ablation-baseline``.

Consumers read names, slices, home and the support region from ``world.model``.

The head (2 DOF) and grippers (4+4 DOF) are construction-time lock_joints in
``t1_29dof.yml``. Both arms expose tool frames ``left_base_link`` and
``right_base_link``.
"""

import copy
import hashlib
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
from typing import Dict, Literal, NamedTuple, Tuple, Union

import numpy as np
import rerun as rr
import roma
import torch
import trimesh
from yourdfpy import URDF

from curobo.config_io import load_yaml
from curobo.kinematics import Kinematics, KinematicsCfg
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Scene
from curobo.types import DeviceCfg

from cutamp.robots.envelope import Envelope, load_envelope
from cutamp.utils.common import file_version
from cutamp.utils.rerun_utils import clean_rerun_path, log_scene

# =============================================================================
# Arms, tool frames and grippers
# =============================================================================

LEFT_ARM_JOINT_NAMES: Tuple[str, ...] = (
    "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw", "Left_Wrist_Pitch",
    "Left_Wrist_Yaw", "Left_Hand_Roll",
)
RIGHT_ARM_JOINT_NAMES: Tuple[str, ...] = (
    "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw", "Right_Wrist_Pitch",
    "Right_Wrist_Yaw", "Right_Hand_Roll",
)

LEFT_TOOL_FRAME = "left_base_link"
RIGHT_TOOL_FRAME = "right_base_link"
TOOL_FRAMES: Tuple[str, str] = (LEFT_TOOL_FRAME, RIGHT_TOOL_FRAME)
TOOL_FRAME_FOR_ARM: Dict[str, str] = {"left": LEFT_TOOL_FRAME, "right": RIGHT_TOOL_FRAME}

# Gripper (4-bar parallel linkage): 4 joints, 1 effective DOF.
GRIPPER_OPEN: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
GRIPPER_CLOSED: Tuple[float, ...] = (1.0, -1.0, -1.0, 1.0)
# Each hand's four gripper joints, in GRIPPER_OPEN's and GRIPPER_CLOSED's order (t1_planner.urdf names them so).
GRIPPER_JOINT_NAMES: Dict[str, Tuple[str, ...]] = {
    side: tuple(f"{side}_{link}" for link in ("Link1", "Link11", "Link2", "Link22")) for side in ("left", "right")
}

# =============================================================================
# Planning models
# =============================================================================

T1_29DOF_DIR = Path(__file__).parent / "assets" / "t1_29dof"


class Support(NamedTuple):
    """The frame the floor's wrench and the ZMP are measured in."""
    link: str                            # the support frame, z = 0 on the sole plane, its origin the home mid-sole


@dataclass(frozen=True, eq=False)        # identity hash: usable in lru_cache keys
class T1Model:
    """The planning model of the T1: its cuRobo config, cspace layout, home and support region."""
    name: str                            # "real_legs", which every saved plan records
    cfg_path: Path                       # the cuRobo robot YAML
    asset_root: Path                     # where its relative asset paths resolve
    joint_names: Tuple[str, ...]         # == world.kinematics.joint_names
    base: slice
    body: slice                          # legs and trunk joints
    legs: slice                          # the two legs' Hip, Knee and Ankle joints (body without the Waist)
    left_arm: slice
    right_arm: slice
    home: Tuple[float, ...]
    support: Support
    sole_frames: Tuple[str, str]         # ("left_sole_link", "right_sole_link")
    sole_box: Tuple[float, float]        # full physical length and width in the sole frame, metres
    envelope: Envelope                   # what the policy may be sent; its limits are cut to it


def _span(names: Tuple[str, ...], members) -> slice:
    """The slice of ``names`` that ``members`` fill; raises unless they fill it without a gap."""
    idx = sorted(names.index(n) for n in members)
    if not idx or idx != list(range(idx[0], idx[0] + len(idx))):
        raise ValueError(f"joints {sorted(members)} are not contiguous in {names}")
    return slice(idx[0], idx[-1] + 1)


def _load_real_legs() -> T1Model:
    """The real-leg model, from the ``cutamp`` block that build_planner_model.py writes into
    t1_29dof.yml: cuRobo's joint order for that file's tool frames, home (bfm_wm's default_q, on the base pose
    that stands the soles flat on the floor) and the sole geometry."""
    cfg_path = T1_29DOF_DIR / "t1_29dof.yml"
    block = load_yaml(str(cfg_path))["cutamp"]
    names = tuple(block["joint_order"])
    base = _span(names, [n for n in names if n.startswith("base_j_")])
    left_arm, right_arm = _span(names, LEFT_ARM_JOINT_NAMES), _span(names, RIGHT_ARM_JOINT_NAMES)
    taken = set(names[base] + names[left_arm] + names[right_arm])
    body = _span(names, [n for n in names if n not in taken])
    legs = _span(names, [n for n in names if any(k in n for k in ("_Hip_", "_Knee_", "_Ankle_"))])
    if (base, left_arm, right_arm, body) != (slice(0, 6), slice(6, 13), slice(13, 20), slice(20, 33)):
        raise ValueError(f"{cfg_path.name}: base, arms and body moved in the joint order {names}")
    home = tuple(float(v) for v in block["home"])
    if len(home) != len(names):
        raise ValueError(f"{cfg_path.name}: {len(home)} home values for {len(names)} joints")
    return T1Model(
        name="real_legs",
        cfg_path=cfg_path,
        asset_root=T1_29DOF_DIR,
        joint_names=names,
        base=base,
        body=body,
        legs=legs,
        left_arm=left_arm,
        right_arm=right_arm,
        home=home,
        # The stance link sits at the home mid-sole, on the floor.
        support=Support("stance"),
        sole_frames=("left_sole_link", "right_sole_link"),
        sole_box=tuple(block["sole_box"]),
        envelope=load_envelope("route_a_start"),  # by name: route A has no checkpoint to pick it by
    )


REAL_LEGS = _load_real_legs()


# =============================================================================
# Config loading
# =============================================================================

@lru_cache(maxsize=None)
def t1_curobo_cfg(model: T1Model) -> dict:
    """``model``'s cuRobo robot config, its asset paths resolved to absolutes, without the YAML's ``cutamp``
    block (the model's own data, which cuRobo never reads), its limits cut to ``model.envelope``. Shared:
    deep-copy it before editing."""
    cfg = load_yaml(str(model.cfg_path))
    cfg.pop("cutamp", None)
    kinematics = cfg["robot_cfg"]["kinematics"]

    if isinstance(kinematics.get("urdf_path"), str):
        kinematics["urdf_path"] = str(model.asset_root / kinematics["urdf_path"])
    if isinstance(kinematics.get("collision_spheres"), str):
        kinematics["collision_spheres"] = str(model.asset_root / kinematics["collision_spheres"])
    kinematics["asset_root_path"] = str(model.asset_root)
    _cut_to_envelope(kinematics, model.envelope)
    return cfg


def _cut_to_envelope(kinematics: dict, envelope: Envelope) -> None:
    """Narrow the limits in ``kinematics`` to ``envelope``'s, in place, never widening one: each listed
    joint's range cuts its soft range (the URDF range less ``position_limit_clip`` at both ends) at
    either end on its own. cuRobo reads a URDF joint's limits only from the URDF, so a cut joint's range is written into
    a copy of it, clip 0, which ``urdf_path`` then names (meshes resolve against ``asset_root_path``). Raises if a range leaves
    nothing of the soft range."""
    urdf = ET.parse(kinematics["urdf_path"]).getroot()
    urdf_limits = {joint.get("name"): joint.find("limit") for joint in urdf.findall("joint")}
    cspace = kinematics["cspace"]
    clip = cspace["position_limit_clip"]
    cut = False
    for joint, (lo, hi) in envelope.joint_ranges.items():
        i = cspace["joint_names"].index(joint)
        limit = urdf_limits[joint]
        soft = (float(limit.get("lower")) + clip[i], float(limit.get("upper")) - clip[i])
        new = (max(soft[0], lo), min(soft[1], hi))
        if new[0] >= new[1]:
            raise ValueError(f"envelope {envelope.name!r}: {joint}'s range {(lo, hi)} leaves nothing of its soft range "
                             f"{soft}")
        if new != soft:
            limit.set("lower", repr(float(new[0])))
            limit.set("upper", repr(float(new[1])))
            clip[i] = 0.0
            cut = True
    if cut:  # per user and content, atomically: concurrent runs may write it at once; a file there not ours is replaced
        data = ET.tostring(urdf)
        path = Path(tempfile.gettempdir()) / f"cutamp-{os.getuid()}" / \
            f"{Path(kinematics['urdf_path']).stem}-{envelope.name}-{hashlib.sha1(data).hexdigest()[:16]}.urdf"
        if not path.exists() or path.read_bytes() != data:
            path.parent.mkdir(mode=0o700, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        kinematics["urdf_path"] = str(path)


def _check_joint_order(model: T1Model, joint_names) -> None:
    """Raise unless a build's joints are ``model.joint_names``, in that order (the YAML's lock_joints, the head and
    fingers, are not among them).

    cuRobo orders the cspace by walking the tool frames, then adds ``position_limit_clip`` (the soft limits)
    without reordering it (``CSpaceParams.inplace_reindex``). A build
    in another order would put the soft limits on the wrong joints, silently, and every consumer indexes q by
    ``model``'s slices."""
    if tuple(joint_names) != model.joint_names:
        raise RuntimeError(f"cuRobo built the {model.name} model's joints as {list(joint_names)}, "
                           f"not {list(model.joint_names)}")


# =============================================================================
# Kinematics and MotionPlanner factories
# =============================================================================

@lru_cache(maxsize=4)
def _nominal_kinematics_cfg(config_json, device_cfg, _asset_versions):
    """Parsed nominal robot tensors. Callers copy them before changing a chart or attaching geometry."""
    cfg = KinematicsCfg.from_robot_yaml_file(json.loads(config_json), device_cfg=device_cfg)
    if device_cfg.device.type == "cuda":
        torch.cuda.current_stream(device_cfg.device).synchronize()  # publish a complete template to other workers
    return cfg


def get_t1_kinematics(model: T1Model, device_cfg: DeviceCfg = None, *, robot_cfg=None) -> Kinematics:
    """``model``'s Kinematics over its whole cspace (both arms and the base, which nothing here locks).

    Always built with ``compute_com=True`` so ``KinematicsState.robot_com``
    is populated on every FK call (COM constraint/gate consumers). ``TAMPWorld`` builds its other Kinematics (the
    Jacobian twin, the FK sites, the gate's torques) on this one's config.
    """
    if device_cfg is None:
        device_cfg = DeviceCfg()
    # The cuRobo loader replaces each extra-link dictionary with a LinkParams
    # in place. Other consumers use the original YAML units and field names.
    if robot_cfg is None and device_cfg.device != torch.device("cuda"):
        cfg = t1_curobo_cfg(model)
        parameters = cfg["robot_cfg"]["kinematics"]
        paths = (parameters["urdf_path"], parameters.get("collision_spheres"))
        versions = tuple(file_version(Path(p)) for p in paths if isinstance(p, str))
        kin_cfg = copy.deepcopy(_nominal_kinematics_cfg(json.dumps(cfg), device_cfg, versions))
    else:
        cfg = robot_cfg if robot_cfg is not None else t1_curobo_cfg(model)
        kin_cfg = KinematicsCfg.from_robot_yaml_file(copy.deepcopy(cfg), device_cfg=device_cfg)
    kin = Kinematics(kin_cfg, compute_com=True)
    _check_joint_order(model, kin.joint_names)
    return kin


TRAJOPT_POSITION_BOUND_WEIGHT = 1e6
"""Trajopt's joint-position bound cost weight, cuRobo's 1e4 times 100. The bound is a soft cost there (active within
1% of a joint's range of it) and the success test a hard one; home's ankle pitch is the envelope's cap, so every
return to home ends on it, and at 1e4 paths crossed it mid-motion (by up to 0.014 rad) and failed: 12 of 15 blocks_t1
cases planned, 15 of 15 at 1e6 (2026-11-06)."""

TRAJOPT_INITIAL_ITERS = 100
"""L-BFGS iterations in trajopt's first solve: cuRobo v0.8's budget (v0.9.0's is 50). On the five blocks_t1 cases
v0.9.0 planned worst (timeopt off), 50 planned 4 of 5 and 100 all 5, with 16 candidates for 19 (2026-11-06)."""


MOTION_INTERPOLATION_DT = 0.025
"""Seconds per supported motion frame, shared by the direct path and cuRobo trajectory interpolation."""


def _trajopt_optimizer_dict() -> dict:
    """cuRobo's trajopt optimizer YAML with the position bound's weight at ``TRAJOPT_POSITION_BOUND_WEIGHT``."""
    from curobo.config_io import join_path, resolve_config
    from curobo.content import get_task_configs_path

    d = resolve_config(join_path(get_task_configs_path(), "trajopt/lbfgs_bspline_trajopt.yml"))
    d["rollout"]["cost_cfg"]["cspace_cfg"]["weight"][0] = TRAJOPT_POSITION_BOUND_WEIGHT  # position, vel, acc, jerk, tau
    return d


def _trajopt_metrics_dict() -> dict:
    """cuRobo's metrics YAML for trajopt's success test, without its torque bound. With timeopt off, trajopt judges a
    segment at the fastest pace its speed, acceleration and jerk caps allow, so a torque bound there drops segments
    that fit slower: at h 0.2 (2026-11-09), every segment dropped on torque fit at half speed. The balance gate slows
    each segment until every effort holds (``motion_solver._retime``); trajopt's cost still penalizes torque."""
    from curobo.config_io import join_path, resolve_config
    from curobo.content import get_task_configs_path

    d = resolve_config(join_path(get_task_configs_path(), "metrics_base.yml"))
    d["rollout"]["constraint_cfg"]["cspace_cfg"]["weight"][4] = 0.0  # position, vel, acc, jerk, tau; 0 skips the bound
    return d


def get_t1_motion_planner(
    model: T1Model,
    scene: Scene,
    *,
    use_cuda_graph: bool = True,
    device_cfg: DeviceCfg = None,
    initial_soles: torch.Tensor,
    robot_cfg=None,
) -> MotionPlanner:
    """Single MotionPlanner for the T1, with every joint free, the base included.

    The planner also:

    - runs cuRobo's RNEA in trajopt (``load_dynamics``), whose cspace cost penalizes every joint's torque past the
      URDF's effort, with the floor's push on the planted soles (``install_floor_wrench``, hooked before any plan or
      warm-up: cuRobo's CUDA graphs keep the hook they were captured with). Its success test bounds no torque
      (``_trajopt_metrics_dict``): the balance gate slows each segment until every effort holds. cuRobo's energy term
      keeps its default weight;
    - holds both soles on the stance at every waypoint (pose tracking at non-terminal scale 1.0, stage 2's verified
      weight), tracks the hands at the terminal only, and leaves the ``stance`` frame untracked (it is world-fixed,
      and the CoM cost's support frame);
    - turns cuRobo's timeopt off (its RNEA has no floor push; the balance gate paces each segment) and gives
      trajopt's first solve ``TRAJOPT_INITIAL_ITERS``;
    - seeds the graph-seeded attempts with cuRobo's GPU bidirectional RRT, not its default PRM.

    The planner gets a soft cost penalizing trajectories whose mass-weighted
    COM projects outside the keyframes' support region of the stance ``initial_soles`` (``[2, 3]``, left then right
    sole as x, y, yaw; ``planner.set_support_stance`` moves it), on trajopt's FK with the CoM on
    (``install_floor_wrench`` turns it on).

    The joint limits are bfm_wm's soft limits cut by the envelope, with no further margin; trajopt bounds
    them at ``TRAJOPT_POSITION_BOUND_WEIGHT``.
    """
    if device_cfg is None:
        device_cfg = DeviceCfg()
    cfg_dict = copy.deepcopy(t1_curobo_cfg(model) if robot_cfg is None else robot_cfg)
    cfg_dict["robot_cfg"]["load_dynamics"] = True
    cfg = MotionPlannerCfg.create(
        robot=cfg_dict,
        scene_model=scene,
        interpolation_dt=MOTION_INTERPOLATION_DT,
        use_cuda_graph=use_cuda_graph,
        # 2.5 mm, the trajopt margin in cuRobo's lbfgs_bspline_trajopt.yml (MotionPlannerCfg.create's default, 0.01,
        # is untested here). It only shapes the optimizers' collision cost: cuRobo still judges success at 0
        # (metrics_base.yml). At 0 the optimum hugs obstacles, and retracts after a place grazed the block just
        # released by up to 0.2 mm.
        optimizer_collision_activation_distance=0.0025,
        device_cfg=device_cfg,
        trajopt_optimizer_configs=[_trajopt_optimizer_dict()],
        trajopt_metrics_rollout=_trajopt_metrics_dict(),
        # cuRobo's timeopt retimes each plan to its torque limits on its own RNEA, without the floor's push
        # (motion_trajectory_timeopt.py), so the soles' load never reaches the legs and the floor-push check rejects
        # its timing; the balance gate paces each segment instead.
        enable_timeopt=False,
        # cuRobo's GPU bidirectional RRT seeds the graph-seeded attempts (create's default is its PRM). On the 8
        # check cases (2026-11-09) its paths led to a plan on 2 of 2 tries, the PRM's on 1 of 3; trajopt refines
        # every seed either way. Its samples are a fixed Halton sequence, so same-seed runs repeat.
        graph_planner_algorithm="rrt",
    )
    planner = MotionPlanner(cfg)
    # The first solve runs TRAJOPT_INITIAL_ITERS L-BFGS iterations, cuRobo v0.8's budget, where v0.9.0 stops at 50
    # (MotionPlannerCfg.create doesn't take it; the solver reads its config on every solve).
    planner.trajopt_solver.config.initial_max_iters = TRAJOPT_INITIAL_ITERS
    planner.trajopt_solver.config.initial_check_interval = TRAJOPT_INITIAL_ITERS
    _check_joint_order(model, planner.kinematics.joint_names)
    from curobo.types import ToolPoseCriteria
    from cutamp.motion.floor_wrench import install_floor_wrench

    install_floor_wrench(planner, model.joint_names[model.base], model.sole_frames)
    criteria = {
        frame: ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=0.0)  # the hands
        for frame in planner.kinematics.tool_frames
    }
    criteria.update({
        frame: ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=1.0)
        for frame in model.sole_frames
    })
    criteria[model.support.link] = ToolPoseCriteria.disabled()
    planner.update_tool_pose_criteria(criteria)
    from cutamp._curobo_internals import add_extra_cost
    from cutamp.optimization.objective.balance import ComOverAchievedStanceCost, ComOverStanceCostCfg

    # A barrier on the trajectory's CoM: zero inside the stance's keyframe support region less COM_INSIDE_MARGIN,
    # quadratic past it, at weight 5e5 (tuned on the simplified model, branch ablation-baseline, and kept on the real
    # legs).
    rollout_device_cfg = planner.trajopt_solver.optimizer_rollouts[0].device_cfg
    cost = ComOverAchievedStanceCost(ComOverStanceCostCfg(weight=[5.0e5], device_cfg=rollout_device_cfg),
                                     initial_soles, model.sole_box)
    planner.set_support_stance = cost.set_stance
    add_extra_cost(planner, "com_polygon", cost)
    return planner


# =============================================================================
# Tool frames and gripper spheres
# =============================================================================

def get_t1_tool_from_ee(
    device_cfg: DeviceCfg = None,
) -> Dict[str, torch.Tensor]:
    """``world_from_ee = world_from_obj @ obj_from_G @ tool_from_ee``, with ``tool_from_ee = G_from_base``.

    A grasp is the pose of GraspGenX's gripper frame G in the object frame. The EE frames are ``left_base_link`` /
    ``right_base_link``, and ``load_sweep_volume()["base_from_G"]`` places G in that base frame, so the rigid inverse
    of it is the tool transform. Both arms share it.
    """
    if device_cfg is None:
        device_cfg = DeviceCfg()
    base_from_G = torch.tensor(load_sweep_volume()["base_from_G"], device=device_cfg.device, dtype=torch.float32)
    G_from_base = torch.eye(4, device=device_cfg.device, dtype=torch.float32)
    G_from_base[:3, :3] = base_from_G[:3, :3].T
    G_from_base[:3, 3] = -base_from_G[:3, :3].T @ base_from_G[:3, 3]
    return {LEFT_TOOL_FRAME: G_from_base, RIGHT_TOOL_FRAME: G_from_base.clone()}


SWEEP_VOLUME_PATH = Path(__file__).parent / "assets" / "t1_description" / "graspgenx" / "sweep_volume.json"


def load_sweep_volume() -> dict:
    """The gripper's GraspGenX swept-volume numbers (``cutamp.scripts.graspgenx_sweep_volume`` writes the file)."""
    with open(SWEEP_VOLUME_PATH) as f:
        return json.load(f)


def get_t1_gripper_spheres(
    arm: Literal["left", "right"],
    device_cfg: DeviceCfg,
) -> torch.Tensor:
    """``[n, 4]`` collision spheres of the named gripper, in its base frame: the ``{arm}_base_link`` spheres of
    ``t1_29dof_spheres.yml``, the file cuRobo loads (the finger links hold none)."""
    if arm not in ("left", "right"):
        raise ValueError(f"Invalid arm: {arm}")
    spheres = load_yaml(str(T1_29DOF_DIR / "t1_29dof_spheres.yml"))["collision_spheres"][TOOL_FRAME_FOR_ARM[arm]]
    return torch.tensor([[*s["center"], s["radius"]] for s in spheres], dtype=torch.float32, device=device_cfg.device)


# =============================================================================
# Visualization
# =============================================================================

def trunk_pose_from_q(model: T1Model, q) -> torch.Tensor:
    """``[..., 4, 4]`` float64 world_from_Trunk of confs ``q`` ``[..., len(model.joint_names)]``.

    The floating base's six joints (x, y, z, pitch, roll, yaw) chain ``base_link_z`` -> ``base_link_pitch``
    (Y_ROT) -> ``base_link_roll`` (X_ROT) -> ``base_link_yaw`` (Z_ROT) -> ``Trunk`` with identity offsets
    (t1_29dof.yml), so the Trunk sits at (x, y, z) with R = Ry(pitch) Rx(roll) Rz(yaw). Use to anchor the URDF
    visualization at the planned base pose.
    """
    q = torch.as_tensor(q, dtype=torch.float64)
    base = q[..., [model.joint_names.index(f"base_j_{a}") for a in ("x", "y", "z", "pitch", "roll", "yaw")]]
    pose = torch.eye(4, dtype=torch.float64).repeat(*q.shape[:-1], 1, 1)
    pose[..., :3, :3] = roma.euler_to_rotmat("YXZ", base[..., 3:])  # intrinsic: Ry(pitch) Rx(roll) Rz(yaw)
    pose[..., :3, 3] = base[..., :3]
    return pose


#: The point midway between the two hip pitch joints, in the Trunk frame: the Waist joint's origin in the planner
#: URDF. The hips sit 0.106 m to either side of it and the Waist turns about a vertical axis through it, so the point
#: does not move with the Waist.
HIP_POINT_IN_TRUNK = (0.0625, 0.0, -0.1155)
#: That point's height over the soles, metres: upright (the model's home), and in the deepest squat the legs reach
#: with the soles flat (the knees at their upper limit, the ankle pitch at the value that lowers the hips most).
#: tests/test_functional_stability.py recomputes both.
HIP_HEIGHT_UPRIGHT, HIP_HEIGHT_DEEPEST = 0.5635, 0.2811


def hip_height(model: T1Model, q: torch.Tensor) -> torch.Tensor:
    """``[...]``: the height of the point midway between the hip joints of confs ``q`` ``[..., dof]``, in metres over
    the soles' plane. With the Trunk at (x, y, z) and R = Ry(pitch) Rx(roll) Rz(yaw) (:func:`trunk_pose_from_q`), it
    is z plus the third row of R on :data:`HIP_POINT_IN_TRUNK`. Differentiable in ``q``."""
    z, pitch, roll, yaw = (q[..., model.joint_names.index(f"base_j_{a}")] for a in ("z", "pitch", "roll", "yaw"))
    px, py, pz = HIP_POINT_IN_TRUNK
    sp, cp, sr, cr, sy, cy = pitch.sin(), pitch.cos(), roll.sin(), roll.cos(), yaw.sin(), yaw.cos()
    return z + px * (cp * sr * sy - sp * cy) + py * (sp * sy + cp * sr * cy) + pz * cp * cr


def hip_height_percent(model: T1Model, q: torch.Tensor) -> torch.Tensor:
    """``[...]``: :func:`hip_height` of ``q`` as a percentage of the way from the deepest squat (0) to upright (100),
    the hip-height scale of Sugama et al. (2020). Not clamped."""
    return 100.0 * (hip_height(model, q) - HIP_HEIGHT_DEEPEST) / (HIP_HEIGHT_UPRIGHT - HIP_HEIGHT_DEEPEST)


def _get_scene_transforms(
    scene: trimesh.Scene, root_node: str, root_path: Union[str, None] = None
) -> Dict[str, np.ndarray]:
    """Get the transformations for each link in the scene in the expected rerun keys that we use."""
    stack = [(root_node, root_path)]
    path_to_transform = {}

    while stack:
        node, path = stack.pop()
        rerun_path = f"{path}/{node}" if path else node
        rerun_path = clean_rerun_path(rerun_path)

        # Get parent and children for this node
        parent = scene.graph.transforms.parents.get(node)
        children = scene.graph.transforms.children.get(node)
        node_data = scene.graph.get(frame_to=node, frame_from=parent)

        if node_data and parent:
            assert rerun_path not in path_to_transform
            path_to_transform[rerun_path] = node_data[0]

        # Add children to stack
        if children:
            for child in children:
                stack.append((child, rerun_path))

    return path_to_transform


class T1RerunRobot:
    """Rerun URDF robot for the T1 on ``model``, its base pose logged as a ``Transform3D`` on the robot's root
    entity (``name``), so the rendered robot moves with the planner.

    It accepts the model's 33-DOF conf, in ``model.joint_names`` order. The six base joints, cuRobo
    ``extra_links`` the URDF doesn't include, give the Trunk's world pose (:func:`trunk_pose_from_q`). Every URDF
    joint is set by name: the model's from the conf, the fingers from the gripper state (:meth:`set_grippers`), and
    the others the planner locks (the head) at their locked values, 0.
    """

    def __init__(self, name: str, urdf: URDF, model: T1Model, load_mesh: bool = True):
        self.name = name
        self.urdf = urdf
        self.model = model
        self._left_gripper: Tuple[float, ...] = GRIPPER_OPEN
        self._right_gripper: Tuple[float, ...] = GRIPPER_OPEN
        self._locked = dict(t1_curobo_cfg(model)["robot_cfg"]["kinematics"].get("lock_joints") or {})
        unset = set(urdf.actuated_joint_names) - set(model.joint_names) - set(self._locked)
        if unset:
            raise ValueError(f"URDF joints {sorted(unset)} are neither in the {model.name} model nor locked")
        rr.log(self.urdf.base_link, rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        log_scene(scene=self.urdf.scene, node=self.urdf.base_link, path=self.name, add_mesh=load_mesh)

    def set_grippers(self, left=GRIPPER_OPEN, right=GRIPPER_OPEN) -> None:
        self._left_gripper = tuple(left)
        self._right_gripper = tuple(right)

    def _log_base_transform(self, q_curobo) -> None:
        """Apply the Trunk pose of the conf ``q_curobo`` to the robot's root entity."""
        m = trunk_pose_from_q(self.model, q_curobo).numpy()
        rr.log(self.name, rr.Transform3D(translation=m[:3, 3], mat3x3=m[:3, :3]))

    def _real_legs_conf(self, joint_positions: list) -> list:
        """``joint_positions``, checked to be a conf: the model's joints, in ``model.joint_names`` order."""
        n = len(self.model.joint_names)
        if len(joint_positions) != n:
            raise ValueError(f"Expected the {self.model.name} model's {n} joints, got {len(joint_positions)} values")
        return joint_positions

    def _real_legs_urdf_cfg(self, q: list) -> list:
        """Every one of the URDF's actuated joints, by name, at the conf ``q``."""
        value = {**self._locked, **dict(zip(self.model.joint_names, q))}
        for side, state in (("left", self._left_gripper), ("right", self._right_gripper)):
            value.update(zip(GRIPPER_JOINT_NAMES[side], state))
        return [value[n] for n in self.urdf.actuated_joint_names]

    def set_joint_positions(self, joint_positions) -> None:
        if hasattr(joint_positions, "tolist"):
            joint_positions = joint_positions.tolist()
        elif hasattr(joint_positions, "__iter__"):
            joint_positions = list(joint_positions)

        q = self._real_legs_conf(joint_positions)
        self._log_base_transform(q)
        self.urdf.update_cfg(self._real_legs_urdf_cfg(q))
        log_scene(scene=self.urdf.scene, node=self.urdf.base_link, path=self.name, add_mesh=False)

    def get_rr_columns(self, joint_positions: torch.Tensor, *, head=None) -> Dict[str, rr.Transform3D.columns]:
        """
        Gets the Rerun columns for a batch of joint positions for use in columnar logging. This is especially helpful
        for logging joint trajectories, as it's much faster than individual row-oriented logging.

        See rerun documentation for more details: https://rerun.io/docs/howto/logging/send-columns

        Parameters
        ----------
        joint_positions: torch.Tensor
           Batch of joint positions for which to get the rerun components.

        Returns
        -------
        Dict[str, rr.Transform3D.columns]
           Mapping of the rerun path to the columns for each joint position.
        """
        if joint_positions.ndim != 2:
            raise ValueError(f"joint_positions must be a 2D tensor of shape (n, d), got {joint_positions.shape}")

        confs = [self._real_legs_conf(q) for q in joint_positions.tolist()]
        base_mats = trunk_pose_from_q(self.model, confs).numpy()
        base_columns = rr.Transform3D.columns(mat3x3=base_mats[:, :3, :3], translation=base_mats[:, :3, 3])
        joint_positions = torch.tensor([self._real_legs_urdf_cfg(q) for q in confs], dtype=torch.float64)

        if head is not None:
            if head.shape != (len(confs), 2):
                raise ValueError("Expected one head yaw and pitch for each motion frame")
            cols = [self.urdf.actuated_joint_names.index(n) for n in ("AAHead_yaw", "Head_pitch")]
            joint_positions[:, cols] = torch.as_tensor(head, dtype=joint_positions.dtype, device="cpu")
        path_to_tforms = {}  # map of path to list of transforms

        # Update the URDF with joint position and get the transformations
        for q in joint_positions:
            self.urdf.update_cfg(q.numpy())
            for path, tform in _get_scene_transforms(self.urdf.scene, self.urdf.base_link, self.name).items():
                if path not in path_to_tforms:
                    path_to_tforms[path] = []
                path_to_tforms[path].append(tform)
        path_to_tforms = {k: np.stack(v) for k, v in path_to_tforms.items()}

        # Convert transformations into rerun components
        path_to_components = {}
        for path, tforms in path_to_tforms.items():
            components = rr.Transform3D.columns(mat3x3=tforms[:, :3, :3], translation=tforms[:, :3, 3])
            path_to_components[path] = components
        path_to_components[self.name] = base_columns
        return path_to_components


def load_t1_rerun(model: T1Model, load_mesh: bool = True) -> T1RerunRobot:
    """Load ``model``'s URDF, the one its cuRobo config plans on, for Rerun visualization."""
    urdf_path = Path(t1_curobo_cfg(model)["robot_cfg"]["kinematics"]["urdf_path"])
    if not urdf_path.exists():
        raise FileNotFoundError(f"T1 URDF not found at {urdf_path}")

    def _locate_t1_asset(fname: str) -> str:
        full_path = model.asset_root / fname
        return str(full_path) if full_path.exists() else fname

    urdf = URDF.load(str(urdf_path), filename_handler=_locate_t1_asset)
    return T1RerunRobot("t1", urdf, model, load_mesh=load_mesh)
