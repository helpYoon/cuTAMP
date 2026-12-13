# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#
# Modifications copyright (c) 2026 Yoonwoo Kim.

"""cuRobo for any robot on a :class:`~cutamp.robots.model.RobotModel`: its robot config, Kinematics and
MotionPlanner, and its Rerun robot. Every robot fact is read from the model given."""

import copy
import hashlib
import json
import logging
import os
import tempfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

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

from cutamp.robots.envelope import Envelope
from cutamp.robots.model import HEADING_JOINT, RobotModel, trunk_pose_from_q
from cutamp.utils.common import file_version
from cutamp.utils.rerun_utils import clean_rerun_path, log_scene

_log = logging.getLogger(__name__)

# =============================================================================
# Config loading
# =============================================================================

@lru_cache(maxsize=None)
def curobo_cfg(model: RobotModel) -> dict:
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


def _check_joint_order(model: RobotModel, joint_names, heading: bool = False) -> None:
    """Raise unless a build's joints are ``model.joint_names``, in that order (the YAML's lock_joints, the head and
    fingers, are not among them), with the heading joint first where the build frees it (``heading``).

    cuRobo orders the cspace by walking the tool frames, then adds ``position_limit_clip`` (the soft limits)
    without reordering it (``CSpaceParams.inplace_reindex``). A build
    in another order would put the soft limits on the wrong joints, silently, and every consumer indexes q by
    ``model``'s slices."""
    want = ((HEADING_JOINT,) if heading else ()) + model.joint_names
    if tuple(joint_names) != want:
        raise RuntimeError(f"cuRobo built the {model.name} model's joints as {list(joint_names)}, not {list(want)}")


def heading_index(kin) -> Optional[int]:
    """The heading joint's column in ``kin``'s joint order (0: :func:`_check_joint_order`), None where ``kin`` has
    it locked or the robot has none. Kept on ``kin`` after the first call."""
    if not hasattr(kin, "_heading_index"):
        names = list(kin.joint_names)
        kin._heading_index = names.index(HEADING_JOINT) if HEADING_JOINT in names else None
        kin._joint_name_list = names
    return kin._heading_index


def joint_state(kin, q: torch.Tensor, heading, *, locked: Optional[float], velocity=None, acceleration=None):
    """The cuRobo JointState of the postures ``q`` ``[..., dof]`` (the model's joints, each in the chart of
    ``heading``, ``[...]`` or a number; ``cutamp.stepping.chart``) for ``kin``: the one door between a posture and a
    kinematics. Where ``kin`` has the heading joint free, the heading goes in its column, at rest; ``velocity`` and
    ``acceleration`` (``q``'s shape) ride along. Where it does not, ``q`` passes as it is and the heading must be the
    one ``kin`` is locked at, ``locked`` (None: the robot has no heading joint, nothing to check)."""
    from curobo.types import JointState

    i = heading_index(kin)
    names = kin._joint_name_list
    width = len(names) - (i is not None)
    if q.shape[-1] != width:
        raise ValueError(f"a posture has the model's {width} joints, not {q.shape[-1]}")
    if i is None:
        if locked is not None and not bool((torch.as_tensor(heading) - locked).abs().max() <= 1e-6):
            raise ValueError(f"these kinematics have the heading locked at {locked}; the postures' chart is not it")
        cols = [None if x is None else x.contiguous() for x in (q, velocity, acceleration)]
    else:
        h = torch.as_tensor(heading, dtype=q.dtype, device=q.device).expand(q.shape[:-1])[..., None]
        rest = torch.zeros_like(h)
        cols = [None if x is None else torch.cat((x[..., :i], first, x[..., i:]), -1)
                for x, first in ((q, h), (velocity, rest), (acceleration, rest))]
    if velocity is None and acceleration is None:
        return JointState.from_position(cols[0], joint_names=names)
    return JointState(position=cols[0], velocity=cols[1], acceleration=cols[2], joint_names=names)


def strip_heading(kin, x: torch.Tensor) -> torch.Tensor:
    """``x`` ``[..., kin's joints]`` (a Jacobian, torques, limits, a gradient) without the heading's column: the
    model's joints. ``x`` itself where ``kin`` has no free heading joint."""
    i = heading_index(kin)
    if i is None:
        return x
    return x[..., 1:] if i == 0 else torch.cat((x[..., :i], x[..., i + 1:]), -1)


def _unlock_heading(cfg: dict) -> dict:
    """A copy of the robot config ``cfg`` with the heading joint freed: out of ``lock_joints`` and first in the
    cspace (home 0, no soft limit)."""
    cfg = copy.deepcopy(cfg)
    kin = cfg["robot_cfg"]["kinematics"]
    del kin["lock_joints"][HEADING_JOINT]
    cs = kin["cspace"]
    cs["joint_names"] = [HEADING_JOINT, *cs["joint_names"]]
    for key, first in (("default_joint_position", 0.0), ("position_limit_clip", 0.0), ("cspace_distance_weight", 1.0),
                       ("null_space_weight", 1.0), ("velocity_scale", 1.0)):
        cs[key] = [first, *cs[key]]
    return cfg


def _at_heading(cfg: dict, heading: float) -> dict:
    """A copy of the robot config ``cfg`` with the heading joint locked at ``heading`` (rad); a robot without the
    joint has nothing to lock."""
    cfg = copy.deepcopy(cfg)
    locks = cfg["robot_cfg"]["kinematics"]["lock_joints"]
    if HEADING_JOINT in locks:
        locks[HEADING_JOINT] = float(heading)
    return cfg


# =============================================================================
# Kinematics and MotionPlanner factories
# =============================================================================

# Eight: each robot's file as shipped, with the heading free, and locked at the heading of a plan's start stance.
@lru_cache(maxsize=8)
def _nominal_kinematics_cfg(config_json, device_cfg, _asset_versions):
    """Parsed nominal robot tensors. Callers copy them before changing a chart or attaching geometry."""
    cfg = KinematicsCfg.from_robot_yaml_file(json.loads(config_json), device_cfg=device_cfg)
    if device_cfg.device.type == "cuda":
        torch.cuda.current_stream(device_cfg.device).synchronize()  # publish a complete template to other workers
    return cfg


def get_kinematics(model: RobotModel, device_cfg: DeviceCfg = None, *, robot_cfg=None,
                   unlock_heading: bool = False, heading: float = 0.0) -> Kinematics:
    """``model``'s Kinematics over its whole cspace (both arms and the base, which nothing here locks).

    Always built with ``compute_com=True`` so ``KinematicsState.robot_com``
    is populated on every FK call (COM constraint/gate consumers). ``TAMPWorld`` builds its other Kinematics (the
    Jacobian twin, the FK sites, the gate's torques) on this one's config. With ``unlock_heading``, on a model that
    has a heading joint, the joint is free and first in the joint order (:func:`heading_index`): the planner's own
    kinematics, which take a heading per row (``TAMPWorld.joint_state``); else it is locked at ``heading``, the chart
    the motion stage plans a stance's arm motions in (``robot_cfg``: default the shipped file).
    """
    if device_cfg is None:
        device_cfg = DeviceCfg()
    unlock = unlock_heading and model.heading_joint is not None
    # The cuRobo loader replaces each extra-link dictionary with a LinkParams
    # in place. Other consumers use the original YAML units and field names.
    if robot_cfg is None and device_cfg.device != torch.device("cuda"):
        cfg = _unlock_heading(curobo_cfg(model)) if unlock else _at_heading(curobo_cfg(model), heading)
        parameters = cfg["robot_cfg"]["kinematics"]
        paths = (parameters["urdf_path"], parameters.get("collision_spheres"))
        versions = tuple(file_version(Path(p)) for p in paths if isinstance(p, str))
        kin_cfg = copy.deepcopy(_nominal_kinematics_cfg(json.dumps(cfg), device_cfg, versions))
    else:
        cfg = robot_cfg if robot_cfg is not None else curobo_cfg(model)
        cfg = _unlock_heading(cfg) if unlock else _at_heading(cfg, heading)
        kin_cfg = KinematicsCfg.from_robot_yaml_file(cfg, device_cfg=device_cfg)
    kin = Kinematics(kin_cfg, compute_com=True)
    _check_joint_order(model, kin.joint_names, heading=unlock)
    return kin


TRAJOPT_POSITION_BOUND_WEIGHT = 1e6
"""Trajopt's joint-position bound cost weight, cuRobo's 1e4 times 100. The bound is a soft cost there (active within
1% of a joint's range of it) and the success test a hard one; home's ankle pitch is the envelope's cap, so every
return to home ends on it, and at 1e4 paths crossed it mid-motion (by up to 0.014 rad) and failed: 12 of 15 blocks
cases planned, 15 of 15 at 1e6."""

TRAJOPT_INITIAL_ITERS = 100
"""L-BFGS iterations in trajopt's first solve: cuRobo v0.8's budget (v0.9.0's is 50). On the five blocks cases
v0.9.0 planned worst (timeopt off), 50 planned 4 of 5 and 100 all 5, with 16 candidates for 19."""


TRAJOPT_ZMP_WEIGHT = 5.0e5
"""Weight of trajopt's ZMP cost (``ZmpOverAchievedStanceCost``), the CoM cost's own. A tuning choice, not a balance
limit: the cost pushes toward the functional region and trajopt's success test holds every interpolated frame to it.
Of three weights tried on the T2 (shelf at seed 0, cup at 0.75 m at seed 0, blocks at 0.75 m at seed 2, without the
balance success test), cuRobo's own trajectories left the region on 8 of 16 segments at 5e4 (worst by 5.26 cm), on 1 at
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
    segment at the fastest pace its speed, acceleration and jerk caps allow, so a torque bound there drops segments
    that fit at a slower pace (at h 0.2, every segment dropped on torque fit at half speed). The balance gate checks
    every effort at the segment's own timing (no segment of the T1's four scenes or the T2's five at seed 0 failed it
    there); trajopt's cost still penalizes torque."""
    from curobo.config_io import join_path, resolve_config
    from curobo.content import get_task_configs_path

    d = resolve_config(join_path(get_task_configs_path(), "metrics_base.yml"))
    d["rollout"]["constraint_cfg"]["cspace_cfg"]["weight"][4] = 0.0  # position, vel, acc, jerk, tau; 0 skips the bound
    return d


def get_motion_planner(
    model: RobotModel,
    scene: Scene,
    *,
    use_cuda_graph: bool = True,
    device_cfg: DeviceCfg = None,
    initial_soles: torch.Tensor,
    heading: float,
    robot_cfg=None,
) -> MotionPlanner:
    """Single MotionPlanner for ``model``'s robot, with every joint free, the base included. ``heading`` is the chart
    its kinematics lock their heading joint at (:mod:`cutamp.stepping.chart`; 0 on a robot without one), which the
    floor's push and the balance costs read the base joints in.

    The planner also:

    - runs cuRobo's RNEA in trajopt (``load_dynamics``), whose cspace cost penalizes every joint's torque past the
      URDF's effort, with the floor's push on the planted soles (``install_floor_wrench``, hooked before any plan or
      warm-up: cuRobo's CUDA graphs keep the hook they were captured with). Its success test bounds no torque
      (``_trajopt_metrics_dict``): the balance gate checks every effort. cuRobo's energy term keeps its default
      weight;
    - holds every interpolated frame's CoM and ZMP to the functional stability region in trajopt's success test
      (``ZmpOverAchievedStanceCost.violation``; the frames returned and gated, not trajopt's own), so an unbalanced
      trajectory is not a success and ``plan_cspace`` goes on to its next attempt;
    - holds both soles on the stance at every waypoint (pose tracking at non-terminal scale 1.0, the least weight that
      passed on ten T1 table reaches; the motion stage's fallback holds them at ``step_preview.sole_tracking_scale``),
      tracks the hands at the terminal only, and leaves the ``stance`` frame untracked (it is world-fixed, and the CoM
      cost's support frame);
    - turns cuRobo's timeopt off (its RNEA has no floor push; trajopt's own timing is kept) and gives trajopt's first
      solve ``TRAJOPT_INITIAL_ITERS``;
    - times a trajectory that starts while the robot still moves at its own interval (``time_moving_starts``);
    - weighs trajopt's self-collision cost as its scene-collision cost (``match_self_collision_weight``);
    - seeds the graph-seeded attempts with cuRobo's GPU bidirectional RRT, not its default PRM, and has it draw its
      samples near the curve ``plan_cspace`` is given as ``around`` (a JointState of postures from the start to the
      goal), else near the straight line between the two postures, the arms first (``motion/near_line.py``);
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
    cfg_dict = _at_heading(curobo_cfg(model) if robot_cfg is None else robot_cfg, heading)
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
        # check cases its paths led to a plan on 2 of 2 tries, the PRM's on 1 of 3; trajopt refines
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

    install_floor_wrench(planner, model.joint_names[model.base], model.sole_frames, heading=heading)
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
        match_self_collision_weight,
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
    # quadratic past it, at weight 5e5 (tuned on the simplified T1 model, branch ablation-baseline). The region is the
    # one the planner's postures are held to.
    rollout_device_cfg = planner.trajopt_solver.optimizer_rollouts[0].device_cfg
    cost = ComOverAchievedStanceCost(ComOverStanceCostCfg(weight=[5.0e5], device_cfg=rollout_device_cfg),
                                     initial_soles, model, heading=heading)
    planner.set_support_stance = cost.set_stance
    add_extra_cost(planner, "com_polygon", cost)
    # The same barrier on the exact ZMP, plus its pull wherever the ZMP is nearer the side than the plan's shallower
    # end posture, on the CoM cost's stance buffers, so set_support_stance moves both.
    support = list(planner.trajopt_solver.tool_frames).index(model.support.link)
    zmp = ZmpOverAchievedStanceCost(ComOverStanceCostCfg(weight=[TRAJOPT_ZMP_WEIGHT], device_cfg=rollout_device_cfg),
                                    initial_soles, model, support, planner.trajopt_solver.joint_names,
                                    heading=heading)
    zmp.sides = cost.sides
    add_extra_cost(planner, "zmp_polygon", zmp)
    # Every cspace plan gives the ZMP cost its two end postures first: where its pull starts (zmp.set_ends).
    plan_cspace, names, curve = planner.plan_cspace, list(model.joint_names), []

    def in_order(js):  # [K, D] postures in the model's joint order
        return js.position.reshape(-1, len(js.joint_names))[:, [list(js.joint_names).index(j) for j in names]]

    def plan_between(goal, start, *args, around=None, **kwargs):
        zmp.set_ends(planner.kinematics, torch.cat([in_order(js)[:1] for js in (start, goal)]))
        curve[:] = [] if around is None else [in_order(around)]  # this call's, so no call draws around another's
        return plan_cspace(goal, start, *args, **kwargs)

    planner.plan_cspace, planner.zmp_ends_depth = plan_between, zmp.ends_depth
    # The costs push toward the region on trajopt's own frames; the success test holds every interpolated frame to it.
    add_success_constraint(planner, "functional_balance", zmp.violation)
    match_self_collision_weight(planner)
    time_moving_starts(planner)
    from cutamp.motion.near_line import near_line_samples, sole_shares

    rrt = planner.graph_planner
    lows, highs = rrt.resources.action_bound_lows, rrt.resources.action_bound_highs
    shares = sole_shares(rrt.resources.kinematics, model, lows, highs)
    set_rrt_draw(planner, lambda samples, starts, goals, step: near_line_samples(
        samples, starts, goals, step, shares, lows, highs, rrt.config.max_iterations, *curve))
    skip_pathless_rrt(planner)
    return planner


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
        self._locked = dict(curobo_cfg(model)["robot_cfg"]["kinematics"].get("lock_joints") or {})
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

    def _model_conf(self, joint_positions: list) -> list:
        """``joint_positions``, checked to be a conf: the model's joints, in ``model.joint_names`` order."""
        n = len(self.model.joint_names)
        if len(joint_positions) != n:
            raise ValueError(f"Expected the {self.model.name} model's {n} joints, got {len(joint_positions)} values")
        return joint_positions

    def _urdf_cfg(self, q: list) -> list:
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

        q = self._model_conf(joint_positions)
        self._log_base_transform(q)
        self.urdf.update_cfg(self._urdf_cfg(q))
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

        confs = [self._model_conf(q) for q in joint_positions.tolist()]
        base_mats = trunk_pose_from_q(self.model, confs).numpy()
        base_columns = rr.Transform3D.columns(mat3x3=base_mats[:, :3, :3], translation=base_mats[:, :3, 3])
        joint_positions = torch.tensor([self._urdf_cfg(q) for q in confs], dtype=torch.float64)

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


def load_rerun(model: RobotModel, load_mesh: bool = True) -> RerunRobot:
    """Load ``model``'s URDF, the one its cuRobo config plans on, for Rerun visualization, as the entity
    ``model.robot``. Its meshes come from ``model.mesh_root``; where that folder is missing (the T2's are in a
    booster_assets checkout, not in this repository) it warns once and loads none, so the robot's frames still show."""
    urdf_path = Path(curobo_cfg(model)["robot_cfg"]["kinematics"]["urdf_path"])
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
