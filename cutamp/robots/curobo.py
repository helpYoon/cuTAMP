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

"""cuRobo's robot config, kinematics and motion planner, and the Rerun robot, for a :class:`RobotModel`."""

import copy
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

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

from cutamp.robots.model import HEADING_JOINT, RobotModel, trunk_pose_from_q
from cutamp.utils.common import file_version
from cutamp.utils.rerun_utils import clean_rerun_path, log_scene

_log = logging.getLogger(__name__)

@lru_cache(maxsize=None)
def curobo_cfg(model: RobotModel) -> dict:
    """Return ``model``'s shared cuRobo robot config with absolute asset paths and no ``cutamp`` block."""
    cfg = load_yaml(str(model.cfg_path))
    cfg.pop("cutamp")
    kinematics = cfg["robot_cfg"]["kinematics"]
    kinematics["urdf_path"] = str(model.asset_root / kinematics["urdf_path"])
    kinematics["collision_spheres"] = str(model.asset_root / kinematics["collision_spheres"])
    kinematics["asset_root_path"] = str(model.asset_root)
    return cfg


def source_urdf(model: RobotModel) -> Path:
    """Return the URDF the model's cuRobo config names."""
    return Path(curobo_cfg(model)["robot_cfg"]["kinematics"]["urdf_path"])


def _check_joint_order(model: RobotModel, joint_names, heading: bool = False) -> None:
    """Raise RuntimeError unless a build's joints are ``model.joint_names``, after the heading if ``heading``."""
    want = ((HEADING_JOINT,) if heading else ()) + model.joint_names
    if tuple(joint_names) != want:
        raise RuntimeError(f"cuRobo built the {model.name} model's joints as {list(joint_names)}, not {list(want)}")


def heading_index(kin) -> Optional[int]:
    """Return the heading joint's column in ``kin``'s joint order, or None where it is locked, cached on ``kin``."""
    if not hasattr(kin, "_heading_index"):
        names = list(kin.joint_names)
        kin._heading_index = names.index(HEADING_JOINT) if HEADING_JOINT in names else None
        kin._joint_name_list = names
    return kin._heading_index


def joint_state(kin, q: torch.Tensor, heading, *, locked: Optional[float], velocity=None, acceleration=None):
    """Return ``kin``'s JointState of postures ``q`` at ``heading``, checked against a ``locked`` heading if given."""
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
    """Return ``x`` ``[..., kin's joints]`` without the free heading joint's column, if ``kin`` has one."""
    i = heading_index(kin)
    if i is None:
        return x
    return x[..., 1:] if i == 0 else torch.cat((x[..., :i], x[..., i + 1:]), -1)


def hand_tracking(device_cfg: DeviceCfg):
    """Return a hand's tool-pose criteria for the motion planner, tracked at the plan's end only."""
    from curobo.types import ToolPoseCriteria

    return ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=0.0, device_cfg=device_cfg)


def joint_columns(js, names) -> list:
    """Return the columns of the joints ``names`` in the JointState ``js``."""
    return [js.joint_names.index(name) for name in names]


def model_frames(model: RobotModel, js):
    """Return ``js``'s ``[T, n]`` frames in ``model.joint_names`` order, dropping the joints the planner locks."""
    from curobo.types import JointState

    names = list(model.joint_names)
    dof = js.position.shape[-1]
    cols = joint_columns(js, names)
    q, v, a = (None if x is None else x.reshape(-1, dof)[:, cols]
               for x in (js.position, js.velocity, js.acceleration))
    return JointState(position=q, velocity=v, acceleration=a, joint_names=names)


def _unlock_heading(cfg: dict) -> dict:
    """Return a copy of the robot config ``cfg`` with the heading joint freed and first in the cspace."""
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
    """Return a copy of the robot config ``cfg`` with the heading joint locked at ``heading``, rad."""
    cfg = copy.deepcopy(cfg)
    cfg["robot_cfg"]["kinematics"]["lock_joints"][HEADING_JOINT] = float(heading)
    return cfg


# Holds the free-heading config and those locked at recent start headings.
@lru_cache(maxsize=8)
def _nominal_kinematics_cfg(config_json, device_cfg, _asset_versions):
    """Return the parsed robot tensors of ``config_json``, which callers copy before changing."""
    cfg = KinematicsCfg.from_robot_yaml_file(json.loads(config_json), device_cfg=device_cfg)
    if device_cfg.device.type == "cuda":
        torch.cuda.current_stream(device_cfg.device).synchronize()  # so other workers see a complete template
    return cfg


def get_kinematics(model: RobotModel, device_cfg: DeviceCfg = None, *, robot_cfg=None,
                   unlock_heading: bool = False, heading: float = 0.0) -> Kinematics:
    """Return ``model``'s Kinematics with the CoM on and the heading joint free if ``unlock_heading``, else locked."""
    if device_cfg is None:
        device_cfg = DeviceCfg()
    # cuRobo's loader rewrites the extra links in place, so it always gets a copy of the shared config.
    if robot_cfg is None and device_cfg.device != torch.device("cuda"):
        cfg = _unlock_heading(curobo_cfg(model)) if unlock_heading else _at_heading(curobo_cfg(model), heading)
        parameters = cfg["robot_cfg"]["kinematics"]
        versions = tuple(file_version(Path(parameters[key])) for key in ("urdf_path", "collision_spheres"))
        kin_cfg = copy.deepcopy(_nominal_kinematics_cfg(json.dumps(cfg), device_cfg, versions))
    else:
        cfg = robot_cfg if robot_cfg is not None else curobo_cfg(model)
        cfg = _unlock_heading(cfg) if unlock_heading else _at_heading(cfg, heading)
        kin_cfg = KinematicsCfg.from_robot_yaml_file(cfg, device_cfg=device_cfg)
    kin = Kinematics(kin_cfg, compute_com=True)
    _check_joint_order(model, kin.joint_names, heading=unlock_heading)
    return kin


def self_collision_cost(kin: Kinematics):
    """Return cuRobo's self-collision cost of ``kin``'s spheres at weight 1."""
    from curobo._src.cost.cost_self_collision import SelfCollisionCost
    from curobo._src.cost.cost_self_collision_cfg import SelfCollisionCostCfg

    return SelfCollisionCost(SelfCollisionCostCfg(weight=kin.device_cfg.to_device([1.0]), device_cfg=kin.device_cfg,
                                                  self_collision_kin_config=kin.get_self_collision_config()))


TRAJOPT_POSITION_BOUND_WEIGHT = 1e6
"""Trajopt's joint-position bound cost weight, cuRobo's 1e4 times 100."""

TRAJOPT_INITIAL_ITERS = 100
"""L-BFGS iterations in trajopt's first solve, cuRobo v0.8's budget."""


TRAJOPT_ZMP_WEIGHT = 5.0e5
"""Weight of trajopt's ZMP cost, the CoM cost's own."""

MOTION_INTERPOLATION_DT = 0.025
"""Seconds per supported motion frame, shared by the direct path and cuRobo trajectory interpolation."""


def _trajopt_optimizer_dict() -> dict:
    """Return cuRobo's trajopt optimizer config with its position bound weighted ``TRAJOPT_POSITION_BOUND_WEIGHT``."""
    from curobo.config_io import join_path, resolve_config
    from curobo.content import get_task_configs_path

    d = resolve_config(join_path(get_task_configs_path(), "trajopt/lbfgs_bspline_trajopt.yml"))
    d["rollout"]["cost_cfg"]["cspace_cfg"]["weight"][0] = TRAJOPT_POSITION_BOUND_WEIGHT  # the position weight
    return d


def _trajopt_metrics_dict() -> dict:
    """Return cuRobo's metrics config for trajopt's success test, without its torque bound."""
    from curobo.config_io import join_path, resolve_config
    from curobo.content import get_task_configs_path

    d = resolve_config(join_path(get_task_configs_path(), "metrics_base.yml"))
    d["rollout"]["constraint_cfg"]["cspace_cfg"]["weight"][4] = 0.0  # the torque weight, where 0 skips the bound
    return d


def get_motion_planner(
    model: RobotModel,
    scene: Scene,
    *,
    use_cuda_graph: bool = True,
    device_cfg: DeviceCfg,
    initial_soles: torch.Tensor,
    heading: float,
    robot_cfg=None,
) -> MotionPlanner:
    """Return ``model``'s MotionPlanner at ``heading``, keeping the CoM and ZMP in ``initial_soles``' region."""
    cfg_dict = _at_heading(curobo_cfg(model) if robot_cfg is None else robot_cfg, heading)
    cfg_dict["robot_cfg"]["load_dynamics"] = True
    cfg = MotionPlannerCfg.create(
        robot=cfg_dict,
        scene_model=scene,
        interpolation_dt=MOTION_INTERPOLATION_DT,
        use_cuda_graph=use_cuda_graph,
        # The optimizers' collision margin, from cuRobo's lbfgs_bspline_trajopt.yml.
        optimizer_collision_activation_distance=0.0025,
        device_cfg=device_cfg,
        trajopt_optimizer_configs=[_trajopt_optimizer_dict()],
        trajopt_metrics_rollout=_trajopt_metrics_dict(),
        # Keeps trajopt's own timing, since cuRobo's timeopt retimes without the floor's push.
        enable_timeopt=False,
        # cuRobo's GPU bidirectional RRT seeds the graph-seeded attempts.
        graph_planner_algorithm="rrt",
    )
    planner = MotionPlanner(cfg)
    # The first solve's L-BFGS iterations, set on the solver since MotionPlannerCfg.create does not take them.
    planner.trajopt_solver.config.initial_max_iters = TRAJOPT_INITIAL_ITERS
    planner.trajopt_solver.config.initial_check_interval = TRAJOPT_INITIAL_ITERS
    _check_joint_order(model, planner.kinematics.joint_names)
    from curobo.types import ToolPoseCriteria
    from cutamp.motion.floor_wrench import install_floor_wrench

    install_floor_wrench(planner, model.joint_names[model.base], model.sole_frames, heading=heading)
    # Every tool frame is held only at the path's end until the fallback planner sets the soles' rows on a stance.
    criteria = {frame: hand_tracking(planner.device_cfg) for frame in planner.kinematics.tool_frames}
    criteria[model.support_link] = ToolPoseCriteria.disabled()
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

    # A barrier keeping the trajectory's CoM inside the stance's functional stability region.
    rollout_device_cfg = planner.trajopt_solver.optimizer_rollouts[0].device_cfg
    cost = ComOverAchievedStanceCost(ComOverStanceCostCfg(weight=[5.0e5], device_cfg=rollout_device_cfg),
                                     initial_soles, model, heading=heading)
    planner.set_support_stance = cost.set_stance
    add_extra_cost(planner, "com_polygon", cost)
    # The same barrier on the ZMP, on the CoM cost's stance so that set_support_stance moves both.
    support = list(planner.trajopt_solver.tool_frames).index(model.support_link)
    zmp = ZmpOverAchievedStanceCost(ComOverStanceCostCfg(weight=[TRAJOPT_ZMP_WEIGHT], device_cfg=rollout_device_cfg),
                                    initial_soles, model, support, planner.trajopt_solver.joint_names,
                                    heading=heading, sides=cost.sides)
    add_extra_cost(planner, "zmp_polygon", zmp)
    # Every cspace plan first gives the ZMP cost its two end postures.
    plan_cspace, curve = planner.plan_cspace, []

    def plan_between(goal, start, *args, around, **kwargs):
        zmp.set_ends(planner.kinematics, torch.cat([model_frames(model, js).position[:1] for js in (start, goal)]))
        # the path this call's RRT draws around
        curve[:] = [model_frames(model, around).position]
        return plan_cspace(goal, start, *args, **kwargs)

    planner.plan_cspace, planner.zmp_ends_depth = plan_between, zmp.ends_depth
    # The success test holds every interpolated frame inside the region.
    add_success_constraint(planner, "functional_balance", zmp.violation)
    match_self_collision_weight(planner)
    time_moving_starts(planner)
    from cutamp.motion.near_line import near_line_samples, sole_shares

    rrt = planner.graph_planner
    lows, highs = rrt.resources.action_bound_lows, rrt.resources.action_bound_highs
    shares = sole_shares(rrt.resources.kinematics, model, lows, highs)
    set_rrt_draw(planner, lambda samples, starts, goals, step: near_line_samples(
        samples, step, shares, lows, highs, rrt.config.max_iterations, *curve))
    skip_pathless_rrt(planner)
    return planner


def _get_scene_transforms(scene: trimesh.Scene, root_node: str, root_path: str) -> Dict[str, np.ndarray]:
    """Return each link's transform in ``scene``, keyed by its Rerun path."""
    stack = [(root_node, root_path)]
    path_to_transform = {}

    while stack:
        node, path = stack.pop()
        rerun_path = clean_rerun_path(f"{path}/{node}")

        parent = scene.graph.transforms.parents.get(node)
        children = scene.graph.transforms.children.get(node)
        node_data = scene.graph.get(frame_to=node, frame_from=parent)

        if node_data and parent:
            assert rerun_path not in path_to_transform
            path_to_transform[rerun_path] = node_data[0]

        if children:
            for child in children:
                stack.append((child, rerun_path))

    return path_to_transform


class RerunRobot:
    """The robot's URDF in Rerun under the entity ``"t2"``, posed from the model's confs."""

    def __init__(self, urdf: URDF, model: RobotModel, load_mesh: bool = True):
        self.name = "t2"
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
        """Set each hand's finger joint values, or ``"open"`` or ``"closed"`` for the model's own shapes."""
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
        """Return ``joint_positions``, checked to have one value per model joint."""
        n = len(self.model.joint_names)
        if len(joint_positions) != n:
            raise ValueError(f"Expected the {self.model.name} model's {n} joints, got {len(joint_positions)} values")
        return joint_positions

    def _urdf_cfg(self, q: list) -> list:
        """Return the URDF's actuated joint values at the conf ``q``."""
        value = {**self._locked, **dict(zip(self.model.joint_names, q))}
        for side, state in self._grippers.items():
            value.update(zip(self.model.finger_joints[side], state))
        return [value[n] for n in self.urdf.actuated_joint_names]

    def set_joint_positions(self, joint_positions) -> None:
        """Log the robot at the conf ``joint_positions``."""
        if hasattr(joint_positions, "tolist"):
            joint_positions = joint_positions.tolist()
        elif hasattr(joint_positions, "__iter__"):
            joint_positions = list(joint_positions)

        q = self._model_conf(joint_positions)
        self._log_base_transform(q)
        self.urdf.update_cfg(self._urdf_cfg(q))
        log_scene(scene=self.urdf.scene, node=self.urdf.base_link, path=self.name, add_mesh=False)

    def get_rr_columns(self, joint_positions: torch.Tensor, *, head=None) -> Dict[str, rr.Transform3D.columns]:
        """Return the Rerun transform columns, per entity path, of the confs ``joint_positions`` ``[n, d]``."""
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
        path_to_tforms = {}

        for q in joint_positions:
            self.urdf.update_cfg(q.numpy())
            for path, tform in _get_scene_transforms(self.urdf.scene, self.urdf.base_link, self.name).items():
                if path not in path_to_tforms:
                    path_to_tforms[path] = []
                path_to_tforms[path].append(tform)
        path_to_tforms = {k: np.stack(v) for k, v in path_to_tforms.items()}

        path_to_components = {}
        for path, tforms in path_to_tforms.items():
            components = rr.Transform3D.columns(mat3x3=tforms[:, :3, :3], translation=tforms[:, :3, 3])
            path_to_components[path] = components
        path_to_components[self.name] = base_columns
        return path_to_components


def load_rerun(model: RobotModel, load_mesh: bool = True) -> RerunRobot:
    """Return ``model``'s URDF as a :class:`RerunRobot`, with meshes from ``model.mesh_root`` if it exists."""
    urdf_path = source_urdf(model)
    if not urdf_path.exists():
        raise FileNotFoundError(f"The T2's URDF is not at {urdf_path}")
    has_meshes = model.mesh_root.is_dir()
    if not has_meshes:
        _log.warning(f"The T2's meshes are not at {model.mesh_root}: the viewer shows its frames only")

    def _locate_mesh(fname: str) -> str:
        full_path = model.mesh_root / fname
        return str(full_path) if full_path.exists() else fname

    urdf = URDF.load(str(urdf_path), filename_handler=_locate_mesh, load_meshes=has_meshes)
    return RerunRobot(urdf, model, load_mesh=load_mesh)
