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
from cutamp.sampling.grasps import GRASP_GATE, GraspSet, drop_grasps, pads_touch, push_depth
from cutamp.robots.curobo import get_kinematics, joint_state, strip_heading
from cutamp.robots.model import RobotModel, load_sweep_volume, tool_from_ee
from cutamp.stepping.chart import ROOM
from cutamp.stepping.stance import UNIT_M
from cutamp.domain.domain import get_initial_state
from cutamp.task_planning import State
from cutamp.utils.collision import WorldCollisionCost, trim_to_scene
from cutamp.utils.common import (
    approximate_goal_aabb,
    get_world_cfg,
    grasp_7dof_to_mat4x4,
    pose_list_to_mat4x4,
    sole_matrices,
    transform_spheres,
)
from cutamp.utils.shapes import sample_edge_spheres, sample_greedy_surface_spheres

_log = logging.getLogger(__name__)

#: The Adam loop's FK sites, each on its own Kinematics (``TAMPWorld.site_kinematics``).
FK_SITES = ("rollout", "stepped_scene")


class TAMPWorld:
    """A TAMPEnvironment with the robot's kinematics, collision scene, starting posture and grasps."""

    def __init__(self, env: TAMPEnvironment, model: RobotModel, q_init=None, cuda_graphs: bool = False):
        self.env = env
        self.device_cfg = DeviceCfg()
        self.device = self.device_cfg.device
        # The planning model, its kinematics over every tool frame with the heading joint free, the [2, dof] position
        # limits without the heading, and each tool frame's [4, 4] ``G_from_tool`` by name.
        self.model = model
        self.kinematics = get_kinematics(model, self.device_cfg, unlock_heading=True)
        self.joint_limits = strip_heading(self.kinematics, self.kinematics.get_joint_limits().position)
        self.tool_from_ee = tool_from_ee(model, self.device_cfg)
        # The starting posture, ``model.home`` unless given.
        self.q_init = self.device_cfg.to_device(model.home if q_init is None else q_init)
        # Whether the planner records and replays CUDA graphs.
        self.cuda_graphs = cuda_graphs
        # GraspGenX's grasps by (object, arm), for the movables picked so far.
        self.grasps: Dict[Tuple[str, str], GraspSet] = {}

        self._name_to_obj = {obj.name: obj for obj in env.movables + env.statics}

        # The static scene's collision cost, the movables being handled as sphere overlaps.
        self.collision_fn = WorldCollisionCost(get_world_cfg(env, include_movables=False), self.device_cfg)

        self._kinematics_jac = None
        self._segment_torques = None
        # The heading of heading-locked kinematics the motion stage swaps in.
        self.locked_heading = 0.0
        self._site_kinematics: Dict[str, Kinematics] = {}

        # Each movable's surface spheres in its own frame, and those with its edge spheres, ending at the surface it
        # rests on.
        self._obj_to_spheres: Dict[str, torch.Tensor] = {}
        self._obj_to_held_spheres: Dict[str, torch.Tensor] = {}
        for obj in self.movables:
            surface = sample_greedy_surface_spheres(obj)
            spheres = torch.cat([surface, sample_edge_spheres(obj)]).to(self.device)
            spheres[:, 3] = trim_to_scene(transform_spheres(spheres, self.get_object_pose(obj)), self.collision_fn)
            self._obj_to_spheres[obj.name] = spheres[:len(surface)]
            self._obj_to_held_spheres[obj.name] = spheres

        self._obj_to_aabb: Dict[str, torch.Tensor] = {}  # each object's AABB, made at first use

        home_js = self.joint_state(self.q_init.to(self.kinematics.device_cfg.device).unsqueeze(0), heading=ROOM)
        home_ks = self.kinematics.compute_kinematics(home_js)
        # Each arm's tool-frame position in the world at q_init.
        self.arm_home_ee_world: Dict[str, torch.Tensor] = {
            arm: home_ks.tool_poses.get_link_pose(
                self.tool_frame_for_arm(arm), make_contiguous=True,
            ).position.flatten().detach().cpu()
            for arm in ("left", "right")
        }

        # Both soles' [2, 4, 4] world poses at q_init.
        self.stance_soles: torch.Tensor = sole_matrices(home_ks.tool_poses, self.model.sole_frames).detach()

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
        # Each (object, arm)'s grasp candidates, made at first use.
        self._grasp_candidates: Dict[Tuple[str, str], GraspSet] = {}
        # Per (object, arm), the grasps given, over ``GRASP_GATE``, kept by the spheres and scene, and kept after
        # ``pads_touch``.
        self.grasp_counts: Dict[Tuple[str, str], Tuple[int, int, int, int]] = {}
        # Each standing pick's grasp costs by ``grasp_choice.cost_key``, made at first use.
        self._grasp_costs: dict = {}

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

    def get_held_spheres(self, obj_name: str) -> torch.Tensor:
        """Return ``obj_name``'s collision spheres and its edge spheres, which grasps leave out: a hand reaches past
        an object's edges closer than they allow."""
        return self._obj_to_held_spheres[obj_name]

    def hand_spheres(self, arm: str) -> torch.Tensor:
        """Return the ``[n, 4]`` spheres of ``arm``'s hand links in its tool frame."""
        return self._hand_spheres[arm]

    def grasp_candidates(self, obj_name: str, arm: str) -> GraspSet:
        """Return ``obj_name``'s grasps that pass ``GRASP_GATE``, ``arm``'s hand checks and the static scene, each
        pushed in along its approach until just before the hand would touch, made at first use."""
        key = (obj_name, arm)
        if key not in self._grasp_candidates:
            grasps = self.grasps[key]
            hand, spheres = self.hand_spheres(arm), self.get_collision_spheres(obj_name)
            mesh = self.get_object(obj_name).get_trimesh_mesh()  # at the unit pose, so in the object frame
            G_from_tool = self.tool_from_ee[self.tool_frame_for_arm(arm)]
            world_from_obj = self.get_object_pose(obj_name).double()

            def clear(obj_from_G):
                keep = drop_grasps(obj_from_G, hand, spheres, float(mesh.bounds[0, 2]), G_from_tool=G_from_tool)
                # Drops grasps whose hand, placed in float64 at the object's world pose, hits the static scene.
                if len(keep):  # cuRobo's query refuses a batch of none
                    world_from_tool = world_from_obj @ obj_from_G.double() @ G_from_tool.double()
                    at_grasp = transform_spheres(hand.double(), world_from_tool).float()  # [K, S, 4]
                    keep &= self.collision_fn(at_grasp.unsqueeze(1).contiguous())[:, 0] <= 0
                return keep

            obj_from_G = grasp_7dof_to_mat4x4(grasps.grasps)
            confident = grasps.scores >= GRASP_GATE
            keep = clear(obj_from_G) & confident
            by_spheres = int(keep.sum())
            idx = keep.nonzero().flatten()
            # The generator puts the open fingertips at the object's edge, and closing lifts them, so each goes deeper.
            reach = load_sweep_volume(self.model.sweep_volume[arm])["fingertip_depth"]
            push = push_depth(obj_from_G[idx], clear, reach)[:, None] * obj_from_G[idx, :3, 2]
            pushed, obj_from_pushed = grasps.grasps[idx], obj_from_G[idx]  # copies
            pushed[:, :3] += push
            obj_from_pushed[:, :3, 3] += push
            sweeps = torch.tensor(self.model.pad_sweeps[arm], dtype=torch.float64)
            touch = pads_touch(obj_from_pushed, sweeps, mesh, G_from_tool)
            self._grasp_candidates[key] = GraspSet(pushed[touch], grasps.scores[idx][touch])
            self.grasp_counts[key] = (len(keep), int(confident.sum()), by_spheres, int(touch.sum()))
            _log.debug(f"{obj_name}, {arm} hand: {self.grasp_counts[key][3]} of {len(keep)} grasps kept "
                       f"({self.grasp_counts[key][1]} over {GRASP_GATE}, {by_spheres} by the spheres)")
        return self._grasp_candidates[key]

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


def check_tamp_world_not_in_collision(world: TAMPWorld):
    """Raise ``ValueError`` if a movable's surface starts more than ``UNIT_M``, the position tolerance, inside the
    static scene."""
    for obj in world.movables:
        depth = -float(world.get_collision_spheres(obj)[:, 3].min())
        if depth > UNIT_M:
            raise ValueError(f"Initial state in collision for object '{obj.name}', {1000 * depth:.1f} mm in the scene")
