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

"""The planning world: a scene with the robot's kinematics, collision checks and grasp candidates."""

import logging
from typing import Dict, List, Tuple, Union

import torch

from curobo.kinematics import Kinematics
from curobo.scene import Obstacle
from curobo.types import DeviceCfg, JointState

from cutamp.problem import TAMPEnvironment
from cutamp.motion.floor_wrench import SegmentTorques
from cutamp.sampling.grasps import GRASP_GATE, GraspSet, drop_grasps, pads_touch
from cutamp.robots import RobotContainer, load_container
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

#: The Adam loop's FK sites, each on its own Kinematics (``TAMPWorld.site_kinematics``).
FK_SITES = ("rollout", "com", "retract_motion", "stepped_scene")

#: A key of ``TAMPWorld.grasps``: (object name, arm).
GraspKey = Tuple[str, str]


class TAMPWorld:
    """A TAMPEnvironment with the robot's kinematics, collision scene, starting posture and grasps."""

    def __init__(
        self,
        env: TAMPEnvironment,
        device_cfg: DeviceCfg,
        robot: RobotContainer,
        q_init: torch.Tensor,
        cuda_graphs: bool = False,
    ):
        self.env = env
        self.device_cfg = device_cfg
        # Whether the planner records and replays CUDA graphs.
        self.cuda_graphs = cuda_graphs
        self._grasps: Dict[GraspKey, GraspSet] = {}

        self._name_to_obj = {obj.name: obj for obj in env.movables + env.statics}

        # The static scene's collision cost, the movables being handled as sphere overlaps.
        self.collision_fn = WorldCollisionCost(get_world_cfg(env, include_movables=False), device_cfg)

        # The robot's kinematics, joint limits, tool frames and gripper spheres.
        self.robot_container = robot
        self._q_init = q_init

        self._kinematics_jac = None
        self._segment_torques = None
        # The heading of heading-locked kinematics the motion stage swaps in.
        self.locked_heading = 0.0
        self._site_kinematics: Dict[str, Kinematics] = {}

        # Each movable's surface spheres in its own frame.
        self._obj_to_spheres: Dict[str, torch.Tensor] = {
            obj.name: sample_greedy_surface_spheres(obj).to(device_cfg.device)
            for obj in self.movables
        }

        self._obj_to_aabb: Dict[str, torch.Tensor] = {}  # each object's AABB, made at first use

        home_js = self.joint_state(self._q_init.to(self.kinematics.device_cfg.device).unsqueeze(0), heading=ROOM)
        home_ks = self.kinematics.compute_kinematics(home_js)
        # Each arm's tool-frame position in the world at q_init.
        self.arm_home_ee_world: Dict[str, torch.Tensor] = {
            arm: home_ks.tool_poses.get_link_pose(
                self.tool_frame_for_arm(arm), make_contiguous=True,
            ).position.flatten().detach().cpu()
            for arm in ("left", "right")
        }

        # Both soles' world poses at q_init.
        self._stance_soles: torch.Tensor = sole_matrices(home_ks.tool_poses, self.model.sole_frames).detach()

        kp = self.kinematics.kinematics_config
        # Each arm's hand spheres in its tool frame.
        self._hand_spheres: Dict[str, torch.Tensor] = {}
        for arm in ("left", "right"):
            tool = self.tool_frame_for_arm(arm)
            idx = torch.cat([kp.get_sphere_index_from_link_name(link) for link in self.model.hand_links[arm]])
            world_from_tool = home_ks.tool_poses.get_link_pose(tool, make_contiguous=True).get_matrix().reshape(4, 4)
            # Placed in float64 because a TF32 float32 matmul would move the spheres.
            hand = transform_spheres(home_ks.robot_spheres.reshape(-1, 4)[idx].double(),
                                     torch.linalg.inv(world_from_tool.double()))
            self._hand_spheres[arm] = hand.float()
        # Each (object, arm)'s grasp candidates and their counts, made at first use.
        self._grasp_candidates: Dict[Tuple[str, str], GraspSet] = {}
        self._grasp_counts: Dict[Tuple[str, str], Tuple[int, int, int, int]] = {}
        # Each standing pick's grasp costs by ``grasp_choice.cost_key``, made at first use.
        self._grasp_costs: dict = {}

    @property
    def model(self) -> RobotModel:
        """The planning model: joint names, slices, home and support region."""
        return self.robot_container.model

    @property
    def kinematics(self) -> Kinematics:
        """The robot's kinematics, covering all tool frames."""
        return self.robot_container.kinematics

    def joint_state(self, q: torch.Tensor, *, heading, kin: Kinematics | None = None) -> JointState:
        """Return the JointState of postures ``q`` ``[..., dof]`` in the chart of ``heading``, for ``kin`` (default
        ``kinematics``)."""
        kin = self.kinematics if kin is None else kin
        return joint_state(kin, q, heading, locked=self.locked_heading)

    def strip_heading(self, x: torch.Tensor, kin: Kinematics | None = None) -> torch.Tensor:
        """Return ``x`` ``[..., kin's joints]`` without the heading joint's column."""
        return strip_heading(self.kinematics if kin is None else kin, x)

    def tool_frame_for_arm(self, arm: str) -> str:
        """Return the tool-frame name of ``arm``, "left" or "right"."""
        return self.model.tool_frames[arm]

    @property
    def tool_from_ee(self) -> Dict[str, torch.Tensor]:
        """Each tool frame's ``G_from_tool`` ``[4, 4]``, by tool-frame name."""
        return self.robot_container.tool_from_ee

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
        """``[2, 4, 4]`` world poses of the soles at ``q_init``."""
        return self._stance_soles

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
        """GraspGenX's grasps by ``(object, arm)``, for the movables picked so far."""
        return self._grasps

    def hand_spheres(self, arm: str) -> torch.Tensor:
        """Return the ``[n, 4]`` spheres of ``arm``'s hand links in its tool frame."""
        return self._hand_spheres[arm]

    def grasp_candidates(self, obj_name: str, arm: str) -> GraspSet:
        """Return ``obj_name``'s grasps that pass ``GRASP_GATE``, ``arm``'s hand checks and the static scene, made at
        first use."""
        key = (obj_name, arm)
        if key not in self._grasp_candidates:
            grasps = self.grasps[key]
            hand, spheres = self.hand_spheres(arm), self.get_collision_spheres(obj_name)
            mesh = self.get_object(obj_name).get_trimesh_mesh()  # at the unit pose, so in the object frame
            G_from_tool = self.tool_from_ee[self.tool_frame_for_arm(arm)]
            obj_from_G = grasp_7dof_to_mat4x4(grasps.grasps)
            confident = grasps.scores >= GRASP_GATE
            keep = drop_grasps(obj_from_G, hand, spheres, float(mesh.bounds[0, 2]), G_from_tool=G_from_tool) & confident
            # Drops grasps whose hand, placed in float64 at the object's world pose, hits the static scene.
            if len(keep):  # cuRobo's query refuses a batch of none
                world_from_tool = self.get_object_pose(obj_name).double() @ obj_from_G.double() @ G_from_tool.double()
                at_grasp = transform_spheres(hand.double(), world_from_tool).float()  # [K, S, 4]
                keep &= self.collision_fn(at_grasp.unsqueeze(1).contiguous())[:, 0] <= 0
            by_spheres = int(keep.sum())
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
        """Per (object, arm), the grasps given, over ``GRASP_GATE``, kept by the spheres and scene, and kept after
        ``pads_touch``."""
        return self._grasp_counts

    def get_aabb(self, obj: Union[Obstacle, str]) -> torch.Tensor:
        obj_name = obj.name if isinstance(obj, Obstacle) else obj
        if obj_name not in self._obj_to_aabb:
            obj = self.get_object(obj_name)
            self._obj_to_aabb[obj_name] = approximate_goal_aabb(obj).to(self.device)
        return self._obj_to_aabb[obj_name]

    @property
    def initial_state(self) -> State:
        return get_initial_state(
            movables=[obj.name for obj in self.env.type_to_objects.get("Movable", [])],
            surfaces=[obj.name for obj in self.env.type_to_objects.get("Surface", [])],
        )

    @property
    def goal_state(self) -> State:
        return self.env.goal_state

    @property
    def kinematics_jac(self) -> Kinematics:
        """The Jacobian-enabled twin of ``kinematics``, built at first use."""
        if self._kinematics_jac is None:
            self._kinematics_jac = Kinematics(self.kinematics.config, compute_com=True, compute_jacobian=True)
        return self._kinematics_jac

    @property
    def segment_torques(self) -> SegmentTorques:
        """The balance gate's RNEA torques and floor wrench for a plan's frames, built at first use."""
        if self._segment_torques is None:
            self._segment_torques = SegmentTorques(self.model, self.kinematics.config, self.locked_heading)
        return self._segment_torques

    def site_kinematics(self, name: str) -> Kinematics:
        """Return the Adam loop's own CoM-enabled Kinematics for FK site ``name``, built once and never reset."""
        if name not in FK_SITES:
            raise ValueError(f"unknown FK site {name!r}: FK_SITES is {FK_SITES}")
        if name not in self._site_kinematics:
            self._site_kinematics[name] = Kinematics(self.kinematics.config, compute_com=True)
        return self._site_kinematics[name]


def home_world(model: RobotModel, env: TAMPEnvironment) -> TAMPWorld:
    """Return a world with ``model`` at home in ``env`` and no grasps."""
    cfg = DeviceCfg()
    return TAMPWorld(env=env, device_cfg=cfg, robot=load_container(model, cfg),
                     q_init=torch.as_tensor(model.home, dtype=torch.float32, device=cfg.device))


def check_tamp_world_not_in_collision(world: TAMPWorld):
    """Raise ``ValueError`` if a movable starts in collision with the static scene."""
    for obj in world.movables:
        spheres = transform_spheres(world.get_collision_spheres(obj), world.get_object_pose(obj))
        spheres = spheres[None, None].contiguous()
        coll_cost = world.collision_fn(spheres).sum()
        if coll_cost > 1e-6:
            raise ValueError(f"Initial state in collision for object '{obj.name}' with cost {coll_cost}")
