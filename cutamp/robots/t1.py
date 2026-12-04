"""
T1 Robot Module — Single-MotionPlanner Humanoid Support for cuTAMP
================================================================================

The planning model of the Booster T1, ``REAL_LEGS`` (a :class:`~cutamp.robots.model.RobotModel`, which
``T1Model`` names): bfm_wm's pinned 33-DOF T1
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
import logging
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from functools import lru_cache
from typing import Dict, Literal, Tuple, Union

import numpy as np
import rerun as rr
import torch
import trimesh
from yourdfpy import URDF

from curobo.config_io import load_yaml
from curobo.kinematics import Kinematics, KinematicsCfg
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Scene
from curobo.types import DeviceCfg

from cutamp.robots.envelope import Envelope, load_envelope
from cutamp.robots.model import (  # noqa: F401 (hip_height, hip_height_percent: re-exported, under their old names)
    RobotModel,
    StepFacts,
    Support,
    _span,
    checked_posture_cut,
    read_comfort,
    read_human_posture,
    hip_height,
    hip_height_percent,
    tool_from_ee,
    tool_link_spheres,
    trunk_pose_from_q,
)
from cutamp.robots.model import load_sweep_volume as _load_sweep_volume
from cutamp.utils.common import file_version
from cutamp.utils.rerun_utils import clean_rerun_path, log_scene

_log = logging.getLogger(__name__)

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
SWEEP_VOLUME_PATH = Path(__file__).parent / "assets" / "t1_description" / "graspgenx" / "sweep_volume.json"

#: The T1's planning model is the type every robot plans on.
T1Model = RobotModel

#: The point midway between the two hip pitch joints, in the Trunk frame: the Waist joint's origin in the planner
#: URDF. The hips sit 0.106 m to either side of it and the Waist turns about a vertical axis through it, so the point
#: does not move with the Waist.
HIP_POINT_IN_TRUNK = (0.0625, 0.0, -0.1155)
#: That point's height over the soles, metres: upright (the model's home), and in the deepest squat the legs reach
#: with the soles flat (the knees at their upper limit, the ankle pitch at the value that lowers the hips most).
#: tests/test_functional_stability.py recomputes both.
HIP_HEIGHT_UPRIGHT, HIP_HEIGHT_DEEPEST = 0.5635, 0.2811

#: The T1's stepping facts. The command ranges are the box the step controller was trained on (bfm_wm's
#: src/landing.py ``LandingCfg``: ``box_x``, ``box_y``, ``box_yaw``, ``travel``, ``sole_gap``).
T1_STEP = StepFacts(
    bundle=Path(__file__).resolve().parents[2] / "models" / "t1_landing" / "landing-seed3.pt",
    step_set=T1_29DOF_DIR / "step_set.npz",  # cutamp/scripts/build_step_set.py
    step_region=T1_29DOF_DIR / "step_region.npz",  # cutamp/scripts/build_step_region.py
    reach_map=T1_29DOF_DIR / "t1-nominal-hand-map.npz",  # cutamp/scripts/build_reach_map.py build
    x_max=0.33,
    y_range=(0.14, 0.48),
    yaw_range=(math.radians(-20.0), math.radians(50.0)),
    travel=(0.05, 0.60),
    sole_gap=0.02,
    lag=2,
)


def _foot_box(urdf_path: Path) -> Tuple[float, float, float]:
    """``left_foot_link``'s collision box in ``urdf_path``, full sizes, metres (the right foot's is its mirror)."""
    for link in ET.parse(str(urdf_path)).getroot().findall("link"):
        if link.get("name") == "left_foot_link":
            return tuple(float(v) for v in link.find("collision").find("geometry").find("box").get("size").split())
    raise ValueError(f"{urdf_path.name} has no left_foot_link")


def _load_real_legs() -> RobotModel:
    """The real-leg model, from the ``cutamp`` block that build_planner_model.py writes into
    t1_29dof.yml: cuRobo's joint order for that file's tool frames, home (bfm_wm's default_q, on the base pose
    that stands the soles flat on the floor) and the sole geometry; and the T1's hand, head, foot and hip facts."""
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
    return RobotModel(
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
        robot="t1",
        step=T1_STEP,
        tool_frames=TOOL_FRAME_FOR_ARM,
        # Each hand's own links: the palm (the tool frame), the hand link it is fixed to and the four finger links.
        hand_links={side: (f"{side}_base_link", f"{side}_hand_link",
                           *(f"{side}_{link}" for link in ("Link1", "Link11", "Link2", "Link22")))
                    for side in ("left", "right")},
        # The hand link's spheres and the wrist's (AL6 / AR6): Hand_Roll moves the wrist sphere less than 2 mm in the
        # tool frame across its range, so the set is taken as rigid there (TAMPWorld.hand_spheres).
        hand_sphere_links={"left": ("left_hand_link", "AL6"), "right": ("right_hand_link", "AR6")},
        finger_joints=GRIPPER_JOINT_NAMES,
        fingers_open=GRIPPER_OPEN,
        fingers_closed=GRIPPER_CLOSED,
        head_joints=("AAHead_yaw", "Head_pitch"),  # the URDF's yaw and pitch joints, locked in t1_29dof.yml
        foot_box=_foot_box(T1_29DOF_DIR / "t1_planner.urdf"),
        hip_point=HIP_POINT_IN_TRUNK,
        hip_chain=(),  # the hip point is fixed in the Trunk
        hip_heights=(HIP_HEIGHT_UPRIGHT, HIP_HEIGHT_DEEPEST),
        sweep_volume={"left": SWEEP_VOLUME_PATH, "right": SWEEP_VOLUME_PATH},  # the two grippers are alike
        pad_sweeps=None,
        mesh_root=T1_29DOF_DIR,
        posture_weights=read_human_posture(cfg_path.parent / "human_posture.json", names, (left_arm, right_arm)),
        posture_cut=checked_posture_cut(cfg_path.parent / "human_posture.json", "t1"),
        comfort=read_comfort(cfg_path.parent / "human_posture.json"),
    )


REAL_LEGS = _load_real_legs()


# =============================================================================
# Config loading
# =============================================================================

@lru_cache(maxsize=None)
def t1_curobo_cfg(model: RobotModel) -> dict:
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


def _check_joint_order(model: RobotModel, joint_names) -> None:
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


def get_t1_kinematics(model: RobotModel, device_cfg: DeviceCfg = None, *, robot_cfg=None) -> Kinematics:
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


TRAJOPT_ZMP_WEIGHT = 5.0e5
"""Weight of trajopt's ZMP cost (``ZmpOverAchievedStanceCost``), the CoM cost's own. A tuning choice, not a balance
limit: the cost pushes toward the functional region and trajopt's success test holds every interpolated frame to it.
Of three weights tried on the T2 (shelf at seed 0, cup at 0.75 m at seed 0, blocks at 0.75 m at seed 2; 2026-12-01
feasibility study, ``docs/superpowers/specs/assets/2026-11-30-human-posture-cost/t2_zmp_cost/runs/table.txt``, no
success test then), cuRobo's own trajectories left the region on 8 of 16 segments at 5e4 (worst by 5.26 cm), on 1 at
5e5 (the shelf, by 0.01 cm) and on 2 at 5e6 (the shelf, worst by 1.71 cm); 3 of 19 calls needed more than one cuRobo
attempt at 5e5, 6 of 16 at 5e6."""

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
    segment at the fastest pace its speed, acceleration and jerk caps allow, so a torque bound there dropped segments
    that fit slower: at h 0.2 (2026-11-09), every segment dropped on torque fit at half speed, when the balance gate
    still slowed segments. The gate now checks every effort at the segment's own timing (on 2026-12-01 no segment of
    the T1's four scenes or the T2's five at seed 0 failed it there); trajopt's cost still penalizes torque."""
    from curobo.config_io import join_path, resolve_config
    from curobo.content import get_task_configs_path

    d = resolve_config(join_path(get_task_configs_path(), "metrics_base.yml"))
    d["rollout"]["constraint_cfg"]["cspace_cfg"]["weight"][4] = 0.0  # position, vel, acc, jerk, tau; 0 skips the bound
    return d


def get_t1_motion_planner(
    model: RobotModel,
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
      (``_trajopt_metrics_dict``): the balance gate checks every effort. cuRobo's energy term keeps its default
      weight;
    - holds every interpolated frame's CoM and ZMP to the functional stability region in trajopt's success test
      (``ZmpOverAchievedStanceCost.violation``; the frames returned and gated, not trajopt's own), so an unbalanced
      trajectory is not a success and ``plan_cspace`` goes on to its next attempt;
    - holds both soles on the stance at every waypoint (pose tracking at non-terminal scale 1.0, stage 2's verified
      weight; the motion stage's fallback holds them at ``step_preview.sole_tracking_scale``), tracks the hands at the
      terminal only, and leaves the ``stance`` frame untracked (it is world-fixed, and the CoM cost's support frame);
    - turns cuRobo's timeopt off (its RNEA has no floor push; trajopt's own timing is kept) and gives trajopt's first
      solve ``TRAJOPT_INITIAL_ITERS``;
    - times a trajectory that starts while the robot still moves at its own interval (``time_moving_starts``);
    - seeds the graph-seeded attempts with cuRobo's GPU bidirectional RRT, not its default PRM, and has it draw its
      samples near the straight line between the two postures, the arms first (``motion/near_line.py``);
    - ends a ``plan_cspace`` call with the attempt whose RRT call finds no path: that attempt solves from the
      straight line, the remaining ones are skipped (``skip_pathless_rrt``).

    The planner gets a soft cost penalizing trajectories whose mass-weighted
    COM projects outside the functional stability region of the stance ``initial_soles`` (``[2, 3]``, left then right
    sole as x, y, yaw; ``planner.set_support_stance`` moves it), each frame at its own hip height, on trajopt's FK
    with the CoM on (``install_floor_wrench`` turns it on), and the same cost on the exact ZMP (RNEA's first pass,
    ``ZmpOverAchievedStanceCost``, at ``TRAJOPT_ZMP_WEIGHT``).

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
        # its timing; trajopt's own timing is kept, and the balance gate checks it.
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
    from cutamp._curobo_internals import (
        add_extra_cost,
        add_success_constraint,
        set_rrt_draw,
        skip_pathless_rrt,
        time_moving_starts,
    )
    from cutamp.optimization.objective.balance import (
        ComOverAchievedStanceCost,
        ComOverStanceCostCfg,
        ZmpOverAchievedStanceCost,
    )

    # A barrier on the trajectory's CoM: zero inside the stance's functional stability region less COM_INSIDE_MARGIN,
    # quadratic past it, at weight 5e5 (tuned on the simplified model, branch ablation-baseline, and kept on the real
    # legs). The region is the one the planner's postures are held to; until 2026-11-30 it was the keyframe support
    # region (looser, except by up to 2 mm on a few staggered stepped stances), and cuRobo's hand transfers on the T2
    # rocked the trunk back until the CoM reached it.
    rollout_device_cfg = planner.trajopt_solver.optimizer_rollouts[0].device_cfg
    cost = ComOverAchievedStanceCost(ComOverStanceCostCfg(weight=[5.0e5], device_cfg=rollout_device_cfg),
                                     initial_soles, model)
    planner.set_support_stance = cost.set_stance
    add_extra_cost(planner, "com_polygon", cost)
    # The same barrier on the exact ZMP, on the CoM cost's stance buffers, so set_support_stance moves both.
    support = list(planner.trajopt_solver.tool_frames).index(model.support.link)
    zmp = ZmpOverAchievedStanceCost(ComOverStanceCostCfg(weight=[TRAJOPT_ZMP_WEIGHT], device_cfg=rollout_device_cfg),
                                    initial_soles, model, support, planner.trajopt_solver.joint_names)
    zmp.sides = cost.sides
    add_extra_cost(planner, "zmp_polygon", zmp)
    # The costs push toward the region on trajopt's own frames; the success test holds every interpolated frame to it.
    add_success_constraint(planner, "functional_balance", zmp.violation)
    time_moving_starts(planner)
    from cutamp.motion.near_line import near_line_samples, sole_shares

    rrt = planner.graph_planner
    lows, highs = rrt.resources.action_bound_lows, rrt.resources.action_bound_highs
    shares = sole_shares(rrt.resources.kinematics, model, lows, highs)
    set_rrt_draw(planner, lambda samples, starts, goals, step: near_line_samples(
        samples, starts, goals, step, shares, lows, highs, rrt.config.max_iterations))
    skip_pathless_rrt(planner)
    return planner


# =============================================================================
# Tool frames and gripper spheres
# =============================================================================

def get_t1_tool_from_ee(
    device_cfg: DeviceCfg = None,
) -> Dict[str, torch.Tensor]:
    """``REAL_LEGS``'s :func:`~cutamp.robots.model.tool_from_ee`: ``G_from_base`` for ``left_base_link`` and
    ``right_base_link``, both from T1's one description (``load_sweep_volume()``)."""
    return tool_from_ee(REAL_LEGS, device_cfg)


def load_sweep_volume() -> dict:
    """The T1 gripper's GraspGenX swept-volume numbers, both arms' (``cutamp.scripts.graspgenx_sweep_volume`` writes
    the file)."""
    return _load_sweep_volume(SWEEP_VOLUME_PATH)


def get_t1_gripper_spheres(
    arm: Literal["left", "right"],
    device_cfg: DeviceCfg,
) -> torch.Tensor:
    """``REAL_LEGS``'s :func:`~cutamp.robots.model.tool_link_spheres`: the ``{arm}_base_link`` spheres of
    ``t1_29dof_spheres.yml``, in that frame (the finger links hold none)."""
    return tool_link_spheres(REAL_LEGS, arm, device_cfg)


# =============================================================================
# Visualization
# =============================================================================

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


class RerunRobot:
    """Rerun URDF robot for the robot on ``model``, its base pose logged as a ``Transform3D`` on the robot's root
    entity (``name``), so the rendered robot moves with the planner.

    It accepts the model's conf, in ``model.joint_names`` order. The six base joints, cuRobo ``extra_links`` the URDF
    doesn't include, give the trunk's world pose (:func:`trunk_pose_from_q`). Every actuated URDF joint is set by
    name: the model's from the conf, each hand's driven finger joints (``model.finger_joints``) from its shape
    (:meth:`set_grippers`; both open at the start), and the others the planner locks (the head) at their locked
    values, 0. The URDF's coupled (mimic) finger joints follow the driven ones.
    """

    def __init__(self, name: str, urdf: URDF, model: RobotModel, load_mesh: bool = True):
        self.name = name
        self.urdf = urdf
        self.model = model
        self._grippers: Dict[str, Tuple[float, ...]] = {"left": model.fingers_open, "right": model.fingers_open}
        self._locked = dict(t1_curobo_cfg(model)["robot_cfg"]["kinematics"].get("lock_joints") or {})
        unset = set(urdf.actuated_joint_names) - set(model.joint_names) - set(self._locked)
        if unset:
            raise ValueError(f"URDF joints {sorted(unset)} are neither in the {model.name} model nor locked")
        rr.log(self.urdf.base_link, rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        log_scene(scene=self.urdf.scene, node=self.urdf.base_link, path=self.name, add_mesh=load_mesh)

    def set_grippers(self, left="open", right="open") -> None:
        """Each hand's shape: its driven finger joints' values (``model.finger_joints``' order), or ``"open"`` /
        ``"closed"`` for the model's own shapes."""
        shapes = {"open": self.model.fingers_open, "closed": self.model.fingers_closed}
        for side, state in (("left", left), ("right", right)):
            state = tuple(shapes[state] if isinstance(state, str) else state)
            if len(state) != len(self.model.finger_joints[side]):
                raise ValueError(f"Expected the {side} hand's {len(self.model.finger_joints[side])} finger joints, "
                                 f"got {len(state)} values")
            self._grippers[side] = state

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
        for side, state in self._grippers.items():
            value.update(zip(self.model.finger_joints[side], state))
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
            cols = [self.urdf.actuated_joint_names.index(n) for n in self.model.head_joints]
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


#: The T1's name for the Rerun robot, which shows either robot.
T1RerunRobot = RerunRobot


def load_t1_rerun(model: RobotModel, load_mesh: bool = True) -> RerunRobot:
    """Load ``model``'s URDF, the one its cuRobo config plans on, for Rerun visualization, as the entity
    ``model.robot``. Its meshes come from ``model.mesh_root``; where that folder is missing (the T2's are in a
    booster_assets checkout, not in this repository) it warns once and loads none, so the robot's frames still show."""
    urdf_path = Path(t1_curobo_cfg(model)["robot_cfg"]["kinematics"]["urdf_path"])
    if not urdf_path.exists():
        raise FileNotFoundError(f"The {model.robot}'s URDF is not at {urdf_path}")
    has_meshes = model.mesh_root.is_dir()
    if not has_meshes:
        _log.warning(f"The {model.robot}'s meshes are not at {model.mesh_root}: the viewer shows its frames only")

    def _locate_mesh(fname: str) -> str:
        full_path = model.mesh_root / fname
        return str(full_path) if full_path.exists() else fname

    urdf = URDF.load(str(urdf_path), filename_handler=_locate_mesh, load_meshes=has_meshes)
    return RerunRobot(model.robot, urdf, model, load_mesh=load_mesh)
