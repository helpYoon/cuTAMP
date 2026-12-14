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
from typing import Dict, Tuple, Union

import torch
from curobo._src.cost.cost_self_collision import SelfCollisionCost
from curobo._src.cost.cost_self_collision_cfg import SelfCollisionCostCfg

from cutamp.optimization.ik.projection import stance_sole_errors
from cutamp.optimization.objective.balance import functional_stability_penalties
from cutamp.utils.placement import PLACEMENT_SUPPORT_GAP_M
from cutamp.utils.collision import sphere_to_sphere_overlap
from cutamp.stepping.stance import stance_joint_limits
from cutamp.optimization.loop.rollout import Rollout, get_retract_parameters
from cutamp.problem.tamp_world import TAMPWorld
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

        # The whole robot's self-collision cost, with use_grad_input so that its weight applies.
        self_collision_config = SelfCollisionCostCfg(
            weight=self.world.device_cfg.to_device([1.0]),
            device_cfg=self.world.device_cfg,
            self_collision_kin_config=self.world.kinematics.get_self_collision_config(),
            use_grad_input=True,
        )
        self.self_collision_cost_fn = SelfCollisionCost(self_collision_config)
        # The retract confs' own self-collision cost, since an instance rewrites its buffers on every call.
        self.retract_self_collision_cost_fn = SelfCollisionCost(self_collision_config) if self.retract_info else None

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

        # Per surface: each placed object's sphere count and each sphere's object index.
        self.surface_to_sphere_idx_map = {}
        self.surface_to_sphere_counts: Dict[str, Tuple[int, ...]] = {}
        for surface, placements in self.surface_to_placements.items():
            counts = tuple(world.get_collision_spheres(obj).shape[0] for obj, _ in placements)
            self.surface_to_sphere_counts[surface] = counts
            self.surface_to_sphere_idx_map[surface] = torch.tensor(
                [o_idx for o_idx, n in enumerate(counts) for _ in range(n)], dtype=torch.int64, device=world.device
            )

    def kinematic_costs(self, rollout: Rollout, stance_xyyaw) -> Union[dict, None]:
        """The hand's pose errors against its targets and both soles' errors ``[N, 2H]`` against the stance at every
        conf."""
        pos_errs, rot_errs = curobo_pose_error(rollout["world_from_ee"], rollout["world_from_ee_desired"])
        values = {"pos_err": pos_errs, "rot_err": rot_errs}
        sole_pos, sole_rot = stance_sole_errors(rollout["world_from_soles"], stance_xyyaw)
        values["sole_pos_err"], values["sole_rot_err"] = sole_pos.flatten(1), sole_rot.flatten(1)
        return {"type": "constraint", "values": values}

    def motion_costs(self, rollout: Rollout, achieved_stances) -> Union[dict, None]:
        """The joint-limit violation and self-collision cost of the rollout's confs."""
        confs = rollout["confs"]
        robot_spheres = rollout["robot_spheres"]

        soles = torch.stack([achieved_stances[name] for name in rollout["conf_params"]], dim=1)
        joint_limits = stance_joint_limits(soles, *self.world.joint_limits, model=self.world.model,
                                           heading=rollout["conf_headings"])
        dist_from_joint_lims = dist_from_bounds_jit(confs, *joint_limits)

        b, h = robot_spheres.shape[0], robot_spheres.shape[1]
        self.self_collision_cost_fn.setup_batch_tensors(b, h)
        self_coll_vals = self.self_collision_cost_fn.forward(robot_spheres).squeeze(-1)

        return {"type": "constraint", "values": {"joint_limit": dist_from_joint_lims, "self_collision": self_coll_vals}}

    def _retract_values(self, achieved_stances) -> Tuple[dict, dict]:
        """The retract confs' motion rows and sole-error rows, from one FK of them on their own site."""
        names = self.retract_info
        q = torch.stack([self._particles[name] for name in names], dim=1)  # [N, R, dof]
        n, r = q.shape[0], q.shape[1]
        charts = torch.stack([self._particles[chart_key(name)] for name in names], dim=1)
        headings = charts.view(-1)
        kin = self.world.site_kinematics("retract_motion")
        kin_state = kin.compute_kinematics(self.world.joint_state(q.view(n * r, -1), heading=headings, kin=kin))
        stances = torch.stack([achieved_stances[name] for name in names], dim=1)
        joint_limits = stance_joint_limits(stances, *self.world.joint_limits, model=self.world.model, heading=charts)
        self.retract_self_collision_cost_fn.setup_batch_tensors(n, r)
        soles = sole_matrices(kin_state.tool_poses, self.world.model.sole_frames, n, r)
        sole_pos, sole_rot = stance_sole_errors(soles, stances)
        return {
            "retract_joint_limit": dist_from_bounds_jit(q, joint_limits[0], joint_limits[1]),
            "retract_self_collision": self.retract_self_collision_cost_fn.forward(
                kin_state.robot_spheres.view(n, r, -1, 4)
            ).squeeze(-1),
        }, {"retract_sole_pos_err": sole_pos.flatten(1), "retract_sole_rot_err": sole_rot.flatten(1)}

    def stable_placement_costs(
        self, rollout: Rollout, obj_to_spheres: Dict[str, torch.Tensor]  # each [b, t, n, 4]
    ) -> Union[dict, None]:
        """Per surface, each placed object's distance outside its xy box and its bottom's gap to the surface."""
        if not self.surface_to_placements:
            return None

        num_particles = rollout["num_particles"]
        support_vals = {}
        for surface, placements in self.surface_to_placements.items():
            # Each object's spheres at its placement time step.
            surface_spheres = [
                obj_to_spheres[obj][:, rollout["action_to_pose_ts"][placement]]
                for obj, placement in placements
            ]
            sphere_idx_map = self.surface_to_sphere_idx_map[surface]
            sphere_idx_map_expand = sphere_idx_map[None].expand(num_particles, -1)

            spheres = torch.cat(surface_spheres, dim=1)
            spheres_xy = spheres[..., :2]

            # Each object's summed sphere distance outside the surface's xy box.
            in_goal_xy = dist_from_bounds_jit(spheres_xy, *self.surface_to_aabb[surface])
            support_vals[f"{surface}_in_xy"] = _per_object_sum(in_goal_xy, self.surface_to_sphere_counts[surface])

            # Each object's lowest sphere bottom against the surface's target z.
            spheres_bottom = spheres[..., 2] - spheres[..., 3]
            obj_bottom = torch.full(
                (num_particles, len(placements)), float("inf"), dtype=spheres_bottom.dtype, device=spheres_bottom.device
            )
            obj_bottom.scatter_reduce_(1, sphere_idx_map_expand, spheres_bottom, reduce="amin")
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

    def stepped_scene_costs(self, particles):
        """The collision rows of every pick, place and retract posture against the scene and the loose and carried
        objects."""
        from cutamp.stepping.step_validation import obb_gap, object_box

        ops = [op for op in self.plan_skeleton if op.operator.metadata.action_type in ("pick", "place", "retract")]
        names = [op.arg("q_retract" if op.operator.metadata.action_type == "retract" else "q") for op in ops]
        q = torch.stack([particles[name] for name in names], dim=1)
        headings = torch.stack([particles[chart_key(name)] for name in names], dim=1)
        b, h = q.shape[:2]
        kin = self.world.site_kinematics("stepped_scene")
        fk = kin.compute_kinematics(self.world.joint_state(q.flatten(0, 1), heading=headings.flatten(), kin=kin))
        robot = fk.robot_spheres.reshape(b, h, -1, 4)
        values = {"robot_to_world": self.world.collision_fn(robot)}
        kp = kin.kinematics_config
        held = {}
        loose = {name: pose.expand(b, -1, -1) for name, (pose, _) in self._movables.items()}
        foot_half = self._foot_half
        feet = []
        for frame in self.world.model.sole_frames:
            foot = fk.tool_poses.get_link_pose(frame, make_contiguous=True).get_matrix().reshape(b, h, 4, 4).clone()
            foot[..., :3, 3] += foot[..., :3, 2] * foot_half[2]
            feet.append(foot)
        for t, op in enumerate(ops):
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
                    frame = self.world.tool_frame_for_arm(owner)
                    ee = fk.tool_poses.get_link_pose(frame, make_contiguous=True).get_matrix().reshape(b, h, 4, 4)
                    pose = ee[:, t] @ ee_from_obj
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

    def functional_stability_constraint(self, stances) -> dict:
        """The balance constraint per conf: its CoM's barrier penalty against the functional stability region of its
        stance."""
        return {"type": "constraint", "values": functional_stability_penalties(self.world, self._particles, stances)}

    def __call__(self, rollout: Rollout, particles: Dict[str, torch.Tensor], *, achieved_stances) -> Dict[str, dict]:
        """The cost dict of ``particles``, each conf standing on its stance ``achieved_stances[name]`` ``[N, 2, 3]``."""
        cost_dict = {}
        self._particles = particles

        def add_cost(k_, v_):
            if v_ is not None:
                cost_dict[k_] = v_

        # Each movable's collision spheres along the rollout.
        obj_to_spheres = {}
        for obj in self.world.movables:
            if obj.name in obj_to_spheres:
                raise RuntimeError(f"Object {obj.name} already in obj_to_spheres")
            obj_pose = rollout["obj_to_pose"][obj.name]
            obj_spheres = transform_spheres(self.world.get_collision_spheres(obj), obj_pose)
            obj_to_spheres[obj.name] = obj_spheres

        collision_cost = self.stepped_scene_costs(particles)
        add_cost(Collision.type, collision_cost)

        stable_placement_cost = self.stable_placement_costs(rollout, obj_to_spheres)
        add_cost(StablePlacement.type, stable_placement_cost)

        motion_cost = self.motion_costs(rollout, achieved_stances)
        add_cost(Motion.type, motion_cost)

        stances = torch.stack([achieved_stances[name] for name in rollout["conf_params"]], dim=1)
        kinematic_cost = self.kinematic_costs(rollout, stances)
        add_cost(KinematicConstraint.type, kinematic_cost)
        if self.retract_info:
            motion, kinematic = self._retract_values(achieved_stances)
            motion_cost["values"].update(motion)
            kinematic_cost["values"].update(kinematic)

        add_cost(FunctionalStability.type, self.functional_stability_constraint(achieved_stances))

        return cost_dict
