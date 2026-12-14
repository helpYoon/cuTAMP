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

import itertools
from collections import defaultdict
from functools import cached_property
from typing import Dict, Tuple

import torch

from cutamp.optimization.ik.projection import stance_sole_errors
from cutamp.optimization.objective.balance import functional_stability_penalties
from cutamp.utils.placement import PLACEMENT_SUPPORT_GAP_M
from cutamp.utils.collision import sphere_to_sphere_overlap
from cutamp.stepping.stance import stance_joint_limits
from cutamp.optimization.loop.rollout import Rollout, get_retract_parameters
from cutamp.problem.tamp_world import TAMPWorld
from cutamp.robots.curobo import self_collision_cost
from cutamp.stepping.chart import chart_key
from cutamp.task_planning import PlanSkeleton
from cutamp.utils.plan_structure import obj_from_tool
from cutamp.domain.constraints import (
    Collision,
    FunctionalStability,
    KinematicConstraint,
    Motion,
    StablePlacement,
)
from cutamp.utils.common import (
    action_4dof_to_mat4x4, curobo_pose_error, grasp_7dof_to_mat4x4, sole_matrices, transform_spheres,
)


@torch.jit.script
def dist_from_bounds_jit(vals, lower, upper):
    """The Euclidean distance of ``vals`` outside ``[lower, upper]``, 0 inside."""
    diff_lower = lower - vals
    diff_upper = vals - upper
    diff_max = torch.maximum(diff_lower, diff_upper)
    diff_max = diff_max.clamp(min=0.0)
    dists = diff_max.norm(p=2, dim=-1)
    return dists


def _per_object_sum(x: torch.Tensor, counts: Tuple[int, ...]) -> torch.Tensor:
    """``[B, len(counts)]``: sums of ``x`` over consecutive blocks of ``counts[i]`` columns, in a fixed order."""
    return torch.stack([block.sum(-1) for block in x.split(counts, dim=1)], dim=1)


class CostFunction:
    """The constraints and costs of a plan skeleton's rollout."""

    def __init__(self, plan_skeleton: PlanSkeleton, world: TAMPWorld):
        self.plan_skeleton = plan_skeleton
        self.world = world

        self.retract_info = get_retract_parameters(plan_skeleton)
        self._body_ids: dict[str, torch.Tensor] = {}  # per arm, the body sphere indices (_body_spheres)
        # The pick, place and retract actions in plan order.
        self._ops = [op for op in plan_skeleton if op.operator.metadata.action_type in ("pick", "place", "retract")]
        # The postures of the one FK per call: the start pair, then each action's posture.
        self._fk_names = ["left_q0", "right_q0", *(
            op.arg("q_retract" if op.operator.metadata.action_type == "retract" else "q") for op in self._ops)]
        # The retract postures' columns in that FK, on the device since a recorded Adam step cannot copy from the host.
        self._retract_columns = torch.tensor([self._fk_names.index(name) for name in self.retract_info],
                                             device=world.device, dtype=torch.long)

        # The whole robot's self-collision cost.
        self.self_collision_cost_fn = self_collision_cost(world.kinematics)
        # The retract confs' own self-collision cost, since an instance rewrites its buffers on every call.
        self.retract_self_collision_cost_fn = self_collision_cost(world.kinematics) if self.retract_info else None

        # Per surface the plan places on: its xy box, its target z and its (object, placement) pairs.
        self.surface_to_aabb = {}
        self.surface_to_target_z = {}
        self.surface_to_placements = defaultdict(list)
        for op in plan_skeleton:
            if op.operator.metadata.action_type != "place":
                continue
            obj, placement, surface = op.arg("obj"), op.arg("placement"), op.arg("surface")
            self.surface_to_placements[surface].append((obj, placement))
            if surface in self.surface_to_aabb:
                continue

            aabb = world.get_aabb(surface)  # includes xyz
            aabb_xy = aabb[:, :2]
            self.surface_to_aabb[surface] = aabb_xy

            # The surface's top plus a gap, since the world collision cost activates at 0.
            surface_z = aabb[1, 2]
            target_z = surface_z + PLACEMENT_SUPPORT_GAP_M
            self.surface_to_target_z[surface] = target_z

        # Per surface: each placed object's sphere count.
        self.surface_to_sphere_counts: Dict[str, Tuple[int, ...]] = {
            surface: tuple(world.get_collision_spheres(obj).shape[0] for obj, _ in placements)
            for surface, placements in self.surface_to_placements.items()
        }

    def kinematic_costs(self, rollout: Rollout, stance_xyyaw) -> dict:
        """The hand's pose errors against its targets and both soles' errors ``[N, 2H]`` against the stance at every
        conf."""
        pos_errs, rot_errs = curobo_pose_error(rollout["world_from_ee"], rollout["world_from_ee_desired"])
        values = {"pos_err": pos_errs, "rot_err": rot_errs}
        sole_pos, sole_rot = stance_sole_errors(rollout["world_from_soles"], stance_xyyaw)
        values["sole_pos_err"], values["sole_rot_err"] = sole_pos.flatten(1), sole_rot.flatten(1)
        return {"type": "constraint", "values": values}

    def motion_costs(self, rollout: Rollout, stance_xyyaw) -> dict:
        """The joint-limit violation and self-collision cost of the rollout's confs on the stances ``stance_xyyaw``."""
        confs = rollout["confs"]
        robot_spheres = rollout["robot_spheres"]

        joint_limits = stance_joint_limits(stance_xyyaw, *self.world.joint_limits, model=self.world.model,
                                           heading=rollout["conf_headings"])
        dist_from_joint_lims = dist_from_bounds_jit(confs, *joint_limits)

        b, h = robot_spheres.shape[0], robot_spheres.shape[1]
        self.self_collision_cost_fn.setup_batch_tensors(b, h)
        self_coll_vals = self.self_collision_cost_fn.forward(robot_spheres).squeeze(-1)

        return {"type": "constraint", "values": {"joint_limit": dist_from_joint_lims, "self_collision": self_coll_vals}}

    def _retract_values(self, q, charts, stances, fk) -> Tuple[dict, dict]:
        """The retract postures' motion rows and sole-error rows, from their columns of the shared FK ``fk`` of ``q``
        ``[N, K, dof]`` on ``stances`` ``[N, K, 2, 3]``."""
        cols = self._retract_columns
        n, k = q.shape[:2]
        q, charts, stances = q.index_select(1, cols), charts.index_select(1, cols), stances.index_select(1, cols)
        joint_limits = stance_joint_limits(stances, *self.world.joint_limits, model=self.world.model, heading=charts)
        self.retract_self_collision_cost_fn.setup_batch_tensors(n, len(cols))
        soles = sole_matrices(fk.tool_poses, self.world.model.sole_frames, n, k).index_select(1, cols)
        sole_pos, sole_rot = stance_sole_errors(soles, stances)
        return {
            "retract_joint_limit": dist_from_bounds_jit(q, joint_limits[0], joint_limits[1]),
            "retract_self_collision": self.retract_self_collision_cost_fn.forward(
                fk.robot_spheres.reshape(n, k, -1, 4).index_select(1, cols)
            ).squeeze(-1),
        }, {"retract_sole_pos_err": sole_pos.flatten(1), "retract_sole_rot_err": sole_rot.flatten(1)}

    def stable_placement_costs(
        self, rollout: Rollout, obj_to_spheres: Dict[str, torch.Tensor]  # each [b, t, n, 4]
    ) -> dict:
        """Per surface, each placed object's distance outside its xy box and its bottom's gap to the surface."""
        support_vals = {}
        for surface, placements in self.surface_to_placements.items():
            # Each object's spheres at its placement time step.
            surface_spheres = [
                obj_to_spheres[obj][:, rollout["action_to_pose_ts"][placement]]
                for obj, placement in placements
            ]
            counts = self.surface_to_sphere_counts[surface]

            spheres = torch.cat(surface_spheres, dim=1)
            spheres_xy = spheres[..., :2]

            # Each object's summed sphere distance outside the surface's xy box.
            in_goal_xy = dist_from_bounds_jit(spheres_xy, *self.surface_to_aabb[surface])
            support_vals[f"{surface}_in_xy"] = _per_object_sum(in_goal_xy, counts)

            # Each object's lowest sphere bottom against the surface's target z.
            spheres_bottom = spheres[..., 2] - spheres[..., 3]
            obj_bottom = torch.stack([block.amin(-1) for block in spheres_bottom.split(counts, dim=1)], dim=1)
            target_z = self.surface_to_target_z[surface]
            support_vals[f"{surface}_support"] = torch.abs(obj_bottom - target_z)

        return {"type": "constraint", "values": support_vals}

    @cached_property
    def _foot_half(self) -> torch.Tensor:
        """A foot's half extents ``[3]``, built once since a recorded Adam step cannot copy from the host."""
        from cutamp.stepping.step_validation import foot_half_extents

        return self.world.q_init.new_tensor(foot_half_extents(self.world.model))

    @cached_property
    def _movables(self) -> dict:
        """Per movable, its world pose ``[4, 4]`` and its box in its own frame, built once."""
        from cutamp.stepping.step_validation import _local_box

        poses = {obj.name: self.world.get_object_pose(obj) for obj in self.world.movables}
        return {obj.name: (poses[obj.name], _local_box(obj, poses[obj.name])) for obj in self.world.movables}

    def _body_spheres(self, kp, arm: str) -> torch.Tensor:
        """The indices of the robot's spheres outside ``arm``'s hand, found once per arm since finding them waits on
        the device."""
        if arm not in self._body_ids:
            from cutamp.stepping.step_validation import payload_body_ids

            self._body_ids[arm] = payload_body_ids(self.world, kp, arm)
        return self._body_ids[arm]

    def stepped_scene_costs(self, particles, fk):
        """The collision rows of every pick, place and retract posture, from their columns of the shared FK ``fk``,
        against the scene and the loose and carried objects."""
        from cutamp.stepping.step_validation import obb_gap, object_box

        b, k = len(particles["left_q0"]), len(self._fk_names)

        def poses(frame):  # [b, actions, 4, 4]
            return fk.tool_poses.get_link_pose(frame, make_contiguous=True).get_matrix().reshape(b, k, 4, 4)[:, 2:]

        robot = fk.robot_spheres.reshape(b, k, -1, 4)[:, 2:].contiguous()  # cuRobo's kernels need contiguous rows
        values = {"robot_to_world": self.world.collision_fn(robot)}
        kp = self.world.site_kinematics("stepped_scene").kinematics_config
        held = {}
        loose = {name: pose.expand(b, -1, -1) for name, (pose, _) in self._movables.items()}
        foot_half = self._foot_half
        feet = []
        for frame in self.world.model.sole_frames:
            foot = poses(frame).clone()
            foot[..., :3, 3] += foot[..., :3, 2] * foot_half[2]
            feet.append(foot)
        for t, op in enumerate(self._ops):
            kind = op.operator.metadata.action_type
            arm = op.operator.metadata.arm
            if kind == "place":
                held.pop(op.arg("obj"))
                loose[op.arg("obj")] = action_4dof_to_mat4x4(particles[op.arg("placement")])
            object_spheres = {}
            peaks = []
            for obj in self.world.movables:
                name = obj.name
                spheres = robot[:, t]
                if name in held:
                    owner, ee_from_obj = held[name]
                    pose = poses(self.world.tool_frame_for_arm(owner))[:, t] @ ee_from_obj
                    spheres = spheres.index_select(1, self._body_spheres(kp, owner))
                else:
                    pose = loose[name]
                obj_s = transform_spheres(self.world.get_collision_spheres(obj), pose)
                object_spheres[name] = obj_s
                peaks.append(sphere_to_sphere_overlap(spheres, obj_s))
                peaks.append(self.world.collision_fn(obj_s[:, None].contiguous()).reshape(b))
                box, half = object_box(obj, pose, self._movables[name][1])
                for foot in feet:
                    peaks.append((-obb_gap(foot[:, t], foot_half, box, half)).clamp_min(0))
            for a, c in itertools.combinations(object_spheres.values(), 2):
                peaks.append(sphere_to_sphere_overlap(a, c))
            if kind == "pick":
                g = grasp_7dof_to_mat4x4(particles[op.arg("grasp")])
                # inv_ex skips inv's error check, which waits on the device.
                held[op.arg("obj")] = arm, torch.linalg.inv_ex(obj_from_tool(self.world, arm, g))[0]
            values[f"{t}_movables"] = torch.stack(peaks, dim=1).amax(1, keepdim=True)
        return {"type": "constraint", "values": values}

    def __call__(self, rollout: Rollout, particles: Dict[str, torch.Tensor], *, achieved_stances) -> Dict[str, dict]:
        """The cost dict of ``particles``, each conf standing on its stance ``achieved_stances[name]`` ``[N, 2, 3]``."""
        names = self._fk_names
        q = torch.stack([particles[name] for name in names], dim=1)  # [N, K, dof]
        charts = torch.stack([particles[chart_key(name)] for name in names], dim=1)
        n, k = q.shape[:2]
        kin = self.world.site_kinematics("stepped_scene")
        fk = kin.compute_kinematics(self.world.joint_state(q.flatten(0, 1), heading=charts.flatten(), kin=kin))
        fk_stances = torch.stack([achieved_stances[name] for name in names], dim=1)

        # Each movable's collision spheres along the rollout.
        obj_to_spheres = {}
        for obj in self.world.movables:
            if obj.name in obj_to_spheres:
                raise RuntimeError(f"Object {obj.name} already in obj_to_spheres")
            obj_pose = rollout["obj_to_pose"][obj.name]
            obj_spheres = transform_spheres(self.world.get_collision_spheres(obj), obj_pose)
            obj_to_spheres[obj.name] = obj_spheres

        cost_dict = {Collision.type: self.stepped_scene_costs(particles, fk)}
        if self.surface_to_placements:
            cost_dict[StablePlacement.type] = self.stable_placement_costs(rollout, obj_to_spheres)

        stances = torch.stack([achieved_stances[name] for name in rollout["conf_params"]], dim=1)
        cost_dict[Motion.type] = self.motion_costs(rollout, stances)
        cost_dict[KinematicConstraint.type] = self.kinematic_costs(rollout, stances)
        if self.retract_info:
            motion, kinematic = self._retract_values(q, charts, fk_stances, fk)
            cost_dict[Motion.type]["values"].update(motion)
            cost_dict[KinematicConstraint.type]["values"].update(kinematic)

        # Each posture's CoM barrier penalty against its stance's functional stability region, one row per name.
        com = fk.robot_com[..., :3].reshape(-1, 3)
        balance = functional_stability_penalties(self.world.model, q.flatten(0, 1), com, fk_stances.flatten(0, 1))
        cost_dict[FunctionalStability.type] = {"type": "constraint",
                                               "values": dict(zip(names, balance.view(n, k).T.contiguous()))}
        return cost_dict
