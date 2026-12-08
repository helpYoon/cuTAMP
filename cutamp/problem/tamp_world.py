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

"""TAMPWorld for cuTAMP (cuRobo single-MotionPlanner architecture).

The world wraps a TAMPEnvironment with: collision Scene and the robot's Kinematics, on the planning model
``world.model``; ``motion_solver.build_motion_planner`` builds the MotionPlanner from it. The IK projection is GN's
(``projection.gn_project_balanced``), on these kinematics. The robot has two tool frames, one per arm
(``model.tool_frames``).
"""

import logging
from typing import Dict, List, Tuple, Union

import torch

from curobo.kinematics import Kinematics
from curobo.scene import Obstacle
from curobo.types import DeviceCfg, JointState

from cutamp.problem import TAMPEnvironment
from cutamp.motion.floor_wrench import SegmentTorques
from cutamp.sampling.grasps import GRASP_GATE, GraspSet, drop_grasps, pads_touch
from cutamp.robots import RobotContainer
from cutamp.robots.curobo import joint_state, strip_heading
from cutamp.robots.model import RobotModel
from cutamp.stepping.chart import ROOM
from cutamp.domain.domain import get_initial_state
from cutamp.task_planning import State
from cutamp.utils.collision import WorldCollisionCost
from cutamp.utils.common import (
    approximate_goal_aabb,
    get_world_cfg,
    grasp_7dof_to_mat4x4,
    pose_list_to_mat4x4,
    sole_matrices,
    transform_spheres,
)
from cutamp.utils.shapes import sample_greedy_surface_spheres

_log = logging.getLogger(__name__)

#: The Adam loop's FK sites, each on its own Kinematics (TAMPWorld.site_kinematics). "retract_motion" is the
#: retract confs' (cost_function._retract_values); "stepped_scene" is cost_function.stepped_scene_costs in the loop.
FK_SITES = ("rollout", "com", "retract_motion", "stepped_scene")

#: A key of ``TAMPWorld.grasps``: (object, arm), each hand's grasps of an object.
GraspKey = Tuple[str, str]


class TAMPWorld:
    """A TAMPEnvironment plus the robot's kinematics and a Scene.

    The robot exposes a tool frame per arm (``model.tool_frames``) via the ``RobotContainer``. ``q_init`` is a single
    full-cspace vector of the container's model (``world.model``). ``grasps``: GraspGenX's grasps under
    ``(object, arm)`` keys.
    """

    def __init__(
        self,
        env: TAMPEnvironment,
        device_cfg: DeviceCfg,
        robot: RobotContainer,
        q_init: torch.Tensor,
        grasps: Dict[GraspKey, GraspSet],
        cuda_graphs: bool = False,
    ):
        self.env = env
        self.device_cfg = device_cfg
        # The planner's CUDA graphs are on (config.cuda_graphs): the IK replays its balanced step from a recording
        # (optimization.ik.projection._replayed_step).
        self.cuda_graphs = cuda_graphs
        self._grasps = grasps

        self._name_to_obj = {obj.name: obj for obj in env.movables + env.statics}

        # The statics' collision Scene: the costs and GN treat the movables as sphere overlaps (their spheres below).
        # The cost activates at 0.
        self.collision_fn = WorldCollisionCost(get_world_cfg(env, include_movables=False), device_cfg)

        # Robot container (kinematics, joint_limits, tool frames, gripper spheres).
        self.robot_container = robot
        self._q_init = q_init

        self._kinematics_jac = None
        self._segment_torques = None
        # The heading the kinematics are locked at, where the motion stage has swapped in a locked one for the stance
        # it plans arm motions on (motion.step_preview.PredictedSteppedMotion); the planner's own kinematics have the
        # heading joint free.
        self.locked_heading = 0.0
        self._site_kinematics: Dict[str, Kinematics] = {}

        # Each movable's surface spheres in its own frame, for the rollout, the costs, particle init and the
        # visualizer (the motion planner's attach fits its own).
        self._obj_to_spheres: Dict[str, torch.Tensor] = {
            obj.name: sample_greedy_surface_spheres(obj, n_spheres=50, sphere_radius=0.005).to(device_cfg.device)
            for obj in self.movables
        }

        self._obj_to_aabb: Dict[str, torch.Tensor] = {}

        # Arm-home end-effector positions in world frame: each tool frame's (model.tool_frames) home position, which
        # the plan search (task_planning/step_task.py) reads.
        home_js = self.joint_state(self._q_init.to(self.kinematics.device_cfg.device).unsqueeze(0), heading=ROOM)
        home_ks = self.kinematics.compute_kinematics(home_js)
        self.arm_home_ee_world: Dict[str, torch.Tensor] = {
            arm: home_ks.tool_poses.get_link_pose(
                self.tool_frame_for_arm(arm), make_contiguous=True,
            ).position.flatten().detach().cpu()
            for arm in ("left", "right")
        }

        # The standing stance: both soles' poses at the initial configuration (stance_soles).
        stance_ks = home_ks
        self._stance_soles: torch.Tensor = sole_matrices(stance_ks.tool_poses, self.model.sole_frames).detach()

        kp = self.kinematics.kinematics_config
        self._hand_spheres: Dict[str, torch.Tensor] = {}
        for arm in ("left", "right"):
            tool = self.tool_frame_for_arm(arm)
            idx = torch.cat([kp.get_sphere_index_from_link_name(link) for link in self.model.hand_sphere_links[arm]])
            world_from_tool = stance_ks.tool_poses.get_link_pose(tool, make_contiguous=True).get_matrix().reshape(4, 4)
            # In float64: a float32 CUDA matmul runs in TF32 here, 0.2 mm off at these world coordinates.
            hand = transform_spheres(stance_ks.robot_spheres.reshape(-1, 4)[idx].double(),
                                     torch.linalg.inv(world_from_tool.double()))
            self._hand_spheres[arm] = torch.cat([self.gripper_spheres[tool], hand.float()])
        # Each (object, arm)'s grasp candidates and their counts, made at first use (grasp_candidates).
        self._grasp_candidates: Dict[Tuple[str, str], GraspSet] = {}
        self._grasp_counts: Dict[Tuple[str, str], Tuple[int, int, int, int]] = {}
        # Each standing pick's grasp costs, by sampling.grasp_choice.cost_key (object, arm, the stance's bytes, the
        # tolerances and the model's posture weights), made at first use (sampling.grasp_choice.standing_costs).
        self._grasp_costs: dict = {}

    # ---- Container delegates ------------------------------------------------

    @property
    def model(self) -> RobotModel:
        """The planning model: joint names, slices, home and support region."""
        return self.robot_container.model

    @property
    def kinematics(self) -> Kinematics:
        """Single Kinematics for the robot (covers all tool frames)."""
        return self.robot_container.kinematics

    def joint_state(self, q: torch.Tensor, *, heading, kin: Kinematics | None = None, velocity=None,
                    acceleration=None) -> JointState:
        """The JointState of the postures ``q`` ``[..., dof]``, each in the chart of ``heading`` (``[...]`` or a
        number), for ``kin`` (default ``kinematics``): :func:`cutamp.robots.curobo.joint_state`, the one door between
        a posture and the world's kinematics."""
        kin = self.kinematics if kin is None else kin
        locked = self.locked_heading if self.model.heading_joint is not None else None
        return joint_state(kin, q, heading, locked=locked, velocity=velocity, acceleration=acceleration)

    def strip_heading(self, x: torch.Tensor, kin: Kinematics | None = None) -> torch.Tensor:
        """``x`` ``[..., kin's joints]`` (a Jacobian, torques, a gradient of ``kin``, default ``kinematics``) on the
        model's joints: without the heading's column (:func:`cutamp.robots.curobo.strip_heading`)."""
        return strip_heading(self.kinematics if kin is None else kin, x)

    def tool_frame_for_arm(self, arm: str) -> str:
        """The tool-frame name of an arm, "left" or "right" (``model.tool_frames``)."""
        return self.model.tool_frames[arm]

    @property
    def tool_from_ee(self) -> Dict[str, torch.Tensor]:
        """``{tool frame: G_from_tool [4, 4]}``, one per arm (``robots.model.tool_from_ee``)."""
        return self.robot_container.tool_from_ee

    @property
    def gripper_spheres(self) -> Dict[str, torch.Tensor]:
        return self.robot_container.gripper_spheres

    @property
    def joint_limits(self) -> torch.Tensor:
        return self.robot_container.joint_limits

    @property
    def device(self) -> torch.device:
        return self.device_cfg.device

    @property
    def q_init(self) -> torch.Tensor:
        return self._q_init

    @property
    def stance_soles(self) -> torch.Tensor:
        """``[2, 4, 4]`` world poses of ``model.sole_frames`` at ``world.q_init`` (made once, at construction)."""
        return self._stance_soles

    # ---- Movables and indexing ---------------------------------------------

    @property
    def movables(self) -> List[Obstacle]:
        return self.env.movables

    @property
    def statics(self) -> List[Obstacle]:
        return self.env.statics

    def get_object(self, name: str) -> Obstacle:
        if name not in self._name_to_obj:
            raise ValueError(f"Object '{name}' not found in environment")
        return self._name_to_obj[name]

    def get_object_pose(self, obj: Union[Obstacle, str]) -> torch.Tensor:
        obj = obj if isinstance(obj, Obstacle) else self.get_object(obj)
        return pose_list_to_mat4x4(obj.pose).to(self.device)

    def get_collision_spheres(self, obj: Union[Obstacle, str]) -> torch.Tensor:
        obj_name = obj.name if isinstance(obj, Obstacle) else obj
        return self._obj_to_spheres[obj_name]

    @property
    def grasps(self) -> Dict[GraspKey, GraspSet]:
        """GraspGenX's grasps (``grasps.grasp_sets``) under ``(object, arm)`` keys, for the movables a skeleton has
        picked so far (``algorithm.run_cutamp`` adds them); same-shaped movables share one set per hand description."""
        return self._grasps

    def hand_spheres(self, arm: str) -> torch.Tensor:
        """``[n, 4]``: ``arm``'s hand spheres in its tool frame (``model.tool_frames``), for the grasp drops: the tool
        link's own (``gripper_spheres``), then those of ``model.hand_sphere_links[arm]``, placed by FK at ``q_init``.
        Those links are taken as rigid in the tool frame: on the T1, the ``*_hand_link`` and the wrist (AL6 / AR6),
        which Hand_Roll moves less than 2 mm there across its range; on the T2, the hand's links, the fingers locked
        open."""
        return self._hand_spheres[arm]

    def grasp_candidates(self, obj_name: str, arm: str) -> GraspSet:
        """``obj_name``'s grasps (``grasps``) that ``arm``'s hand can take: those that score at least ``GRASP_GATE``,
        that ``grasps.drop_grasps`` keeps (no sphere of ``hand_spheres(arm)`` in the arm's tool transform below
        the object's bottom face or touching the object's spheres), and whose hand, with the object at its world
        pose, touches nothing of the static scene (``collision_fn``, which holds no movable, so not the object, is 0
        on ``hand_spheres(arm)`` there: the hand is rigid, so a grasp in contact is in contact on every stance, and
        the IK's collision row would push the hand off its target); then, where the model has pad sweeps
        (``model.pad_sweeps``), those whose closing brings the thumb's pad and a finger's onto the object
        (``grasps.pads_touch``). Made at first use and kept, with its counts (``grasp_counts``). Same-shaped objects
        get equal sets where the scene is clear of both."""
        key = (obj_name, arm)
        if key not in self._grasp_candidates:
            grasps = self.grasps[key]
            hand, spheres = self.hand_spheres(arm), self.get_collision_spheres(obj_name)
            mesh = self.get_object(obj_name).get_trimesh_mesh()  # unit pose: the object frame
            G_from_tool = self.tool_from_ee[self.tool_frame_for_arm(arm)]
            obj_from_G = grasp_7dof_to_mat4x4(grasps.grasps)
            confident = grasps.scores >= GRASP_GATE
            keep = drop_grasps(obj_from_G, hand, spheres, float(mesh.bounds[0, 2]), G_from_tool=G_from_tool) & confident
            # The hand against the static scene, with the object where the world has it: one row per grasp. Placed in
            # float64 as drop_grasps places it (TF32 moves a float32 product by about 0.1 mm), asked in float32.
            if len(keep):  # cuRobo's query refuses a batch of none
                world_from_tool = self.get_object_pose(obj_name).double() @ obj_from_G.double() @ G_from_tool.double()
                at_grasp = transform_spheres(hand.double(), world_from_tool).float()  # [K, S, 4]
                keep &= self.collision_fn(at_grasp.unsqueeze(1).contiguous())[:, 0] <= 0
            by_spheres = int(keep.sum())
            if self.model.pad_sweeps is not None:
                idx = keep.nonzero().flatten()
                sweeps = torch.tensor(self.model.pad_sweeps[arm], dtype=torch.float64)
                keep[idx] = pads_touch(obj_from_G[idx], sweeps, mesh, G_from_tool)
            self._grasp_candidates[key] = GraspSet(grasps.grasps[keep], grasps.scores[keep])
            self._grasp_counts[key] = (len(keep), int(confident.sum()), by_spheres, int(keep.sum()))
            _log.debug(f"{obj_name}, {arm} hand: {self._grasp_counts[key][3]} of {len(keep)} grasps kept "
                       f"({self._grasp_counts[key][1]} over {GRASP_GATE}, {by_spheres} by the spheres)")
        return self._grasp_candidates[key]

    @property
    def grasp_counts(self) -> Dict[Tuple[str, str], Tuple[int, int, int, int]]:
        """Per (object, arm) that ``grasp_candidates`` has made: the grasps given, those scoring at least ``GRASP_GATE``,
        those ``drop_grasps`` and the scene also kept, and those kept in the end (after ``pads_touch``, where the model
        has pad sweeps)."""
        return self._grasp_counts

    def get_aabb(self, obj: Union[Obstacle, str]) -> torch.Tensor:
        obj_name = obj.name if isinstance(obj, Obstacle) else obj
        if obj_name not in self._obj_to_aabb:
            obj = self.get_object(obj_name)
            self._obj_to_aabb[obj_name] = approximate_goal_aabb(obj).to(self.device)
        return self._obj_to_aabb[obj_name]

    # ---- Initial / goal state ----------------------------------------------

    @property
    def initial_state(self) -> State:
        return get_initial_state(
            movables=[obj.name for obj in self.env.type_to_objects.get("Movable", [])],
            surfaces=[obj.name for obj in self.env.type_to_objects.get("Surface", [])],
        )

    @property
    def goal_state(self) -> State:
        return self.env.goal_state

    # ---- Solvers ------------------------------------------------------------

    @property
    def kinematics_jac(self) -> Kinematics:
        """Jacobian-enabled twin of ``kinematics`` (lazily built).

        Same config, but ``compute_jacobian=True`` so every FK call
        also fills ``tool_jacobians`` ``[b, h, num_tool_frames, 6, dof]``
        (rows 0-2 linear / 3-5 angular, world frame; verified against finite
        differences). Separate instance because the flag is
        baked into the kernel buffers at construction. Used by the IK
        projection (``cutamp/optimization/ik/projection.py``) and the motion solver.
        """
        if self._kinematics_jac is None:
            self._kinematics_jac = Kinematics(self.kinematics.config, compute_com=True, compute_jacobian=True)
        return self._kinematics_jac

    @property
    def segment_torques(self) -> SegmentTorques:
        """cuRobo's two RNEA passes with the floor's push on a plan's frames
        (:class:`cutamp.motion.floor_wrench.SegmentTorques`, lazily built): the balance gate's torque, speed and ZMP
        (``floor``) checks, which each segment must pass; the ZMP also times a direct path
        (``balance.least_balanced_time_scale``)."""
        if self._segment_torques is None:
            locked = self.locked_heading if self.model.heading_joint is not None else None
            self._segment_torques = SegmentTorques(self.model, self.kinematics.config, locked)
        return self._segment_torques

    def site_kinematics(self, name: str) -> Kinematics:
        """The Adam loop's FK site ``name``: a dedicated, lazily built, CoM-enabled Kinematics
        (``kinematics`` stays for the eager callers). An instance reuses one buffer set per batch
        shape, so two same-shape calls on it before backward corrupt each other's gradients. Never
        reset a site: a CUDA graph bakes its buffers, and a reset (or a shared instance's other
        callers) would reallocate them under the graph. That is safe: cuRobo's FK backward
        (kinematics_backward_kernel.cuh) overwrites ``grad_out`` row by row, its only writable pointer,
        so no gradient reads what an earlier call left. The backward returns ``grad_out`` itself, so a
        ``.grad`` adopted from it holds only until the site's next backward: clear or clone it."""
        if name not in FK_SITES:
            raise ValueError(f"unknown FK site {name!r}: FK_SITES is {FK_SITES}")
        if name not in self._site_kinematics:
            self._site_kinematics[name] = Kinematics(self.kinematics.config, compute_com=True)
        return self._site_kinematics[name]


def check_tamp_world_not_in_collision(world: TAMPWorld):
    """Sanity check: no movable starts inside a collision (a cost over 1e-6)."""
    for obj in world.movables:
        spheres = transform_spheres(world.get_collision_spheres(obj), world.get_object_pose(obj))
        spheres = spheres[None, None].contiguous()
        coll_cost = world.collision_fn(spheres).sum()
        if coll_cost > 1e-6:
            raise ValueError(f"Initial state in collision for object '{obj.name}' with cost {coll_cost}")
