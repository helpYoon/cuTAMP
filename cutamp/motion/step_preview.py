"""The motion stage of a stepped plan: the step model's predicted steps joined with checked arm motions."""

import gc
from copy import copy, deepcopy
from dataclasses import replace
from threading import local
from time import monotonic

import torch
from curobo._src.collision.attachment_manager import AttachmentManager
from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
from curobo.kinematics import Kinematics
from curobo.types import JointState, Pose, ToolPoseCriteria

from cutamp._curobo_internals import reset_planner
from cutamp.motion import motion_solver as ms
from cutamp.robots.curobo import get_kinematics, curobo_cfg
from cutamp.utils.common import check_deadline
from cutamp.stepping.landing_predictor import prediction_precision
from cutamp.optimization.loop.plan_optimization import landing_constraint_rows
from cutamp.optimization.loop.plan_result import _take
from cutamp.optimization.objective.balance import fk_state, hand_poses
from cutamp.optimization.objective.judging import IKTol
from cutamp.stepping.step_validation import (
    CONTROL_DT,
    StepStateAdapter,
    boundary_joins,
    validate_step_geometry,
)
from cutamp.stepping.chart import ROOM, chart_heading, chart_key, charted, from_room, to_room
from cutamp.stepping.stance import stance_joint_limits
from cutamp.utils.common import get_world_cfg
from cutamp.utils.plan_structure import held_object_pose


_PLANNERS = local()  # each worker thread's fallback planner cache

#: The obstacle kinds of a cuRobo scene, each stored separately in a planner.
_OBSTACLE_KINDS = ("cuboid", "capsule", "cylinder", "mesh", "voxel")


def run_planners() -> dict:
    """Return this worker thread's fallback planner cache, marked as not yet holding this plan's scene."""
    if not hasattr(_PLANNERS, "cache"):
        _PLANNERS.cache = {}
    _PLANNERS.cache.pop("env", None)
    return _PLANNERS.cache


def _obstacle_counts(scene) -> dict:
    return {kind: len(getattr(scene, kind, None) or ()) for kind in _OBSTACLE_KINDS}


def _holds(planners, world, scene) -> bool:
    """Whether the kept fallback of ``planners`` matches ``world``'s device and heading and has room for ``scene``."""
    same = planners["device"] == world.device_cfg.device and abs(planners["heading"] - world.locked_heading) <= 1e-6
    return same and (scene is None or all(n <= planners["holds"][kind] for kind, n in _obstacle_counts(scene).items()))


def _drop(planners):
    """Drop the kept fallback of ``planners`` so the next try builds a fresh one."""
    del planners["start"]
    planners["dropped"] = True


def _drop_on_curobo_error(planner, planners):
    """Wrap ``planner.plan_cspace`` so an error raised inside it drops ``planner`` from the cache ``planners``."""
    plan_cspace = planner.plan_cspace

    def dropping(*args, **kwargs):
        try:
            return plan_cspace(*args, **kwargs)
        except Exception:
            if planners.get("start") is planner:
                _drop(planners)
            raise

    planner.plan_cspace = dropping


def set_stance_base_limits(cfg, soles, model, *, heading):
    """Write the virtual base's x, y range that both legs reach on stance ``soles`` into ``cfg``'s base limits, along
    ``heading``."""
    soles = torch.as_tensor(soles, dtype=torch.float64)
    if soles.shape != (2, 3) or not torch.isfinite(soles).all():
        raise ValueError("Expected two finite sole poses (x, y, yaw)")
    none = torch.zeros(2, dtype=torch.float64)
    lower, upper = stance_joint_limits(soles, none, none, model=model, heading=heading)
    if (lower >= upper).any():
        raise ValueError("The two leg workspaces have no shared virtual-base XY range")
    for k, axis in enumerate("xy"):
        cfg["extra_links"]["base_link_" + axis]["joint_limits"] = [float(lower[k]), float(upper[k])]


def _check_issued_landings(predictor, initial, order, commands, prediction, model):
    """Raise ``ValueError`` unless the issued commands meet the controller domain and the phase and landing limits."""
    before = predictor.model.feet(initial.tensors[:6])[0]
    rows, phase_ok = landing_constraint_rows(predictor, before, order, commands, prediction, model)
    if not phase_ok.all() or not (torch.cat([v.flatten() for v in rows.values()]) <= 0).all():
        raise ValueError("Reissued commands violate the controller domain, phase or landing limits")


#: The projection's iterations from a pick or place posture to its approach targets.
APPROACH_ITERS = 10


def sole_tracking_scale(held) -> float:
    """Return the non-terminal scale of the fallback planner's sole-holding cost on a stance entered holding
    ``held``."""
    return 24.0 if held else 8.0


class PredictedSteppedMotion:
    """One model-only step and arm motion attempt of a plan, on its own copy of ``world``."""

    def __init__(self, skeleton, particle, inputs, adapter, world, deadline, planners):
        self.inputs, self.adapter = inputs, StepStateAdapter(adapter.predictor, world.model)
        self.world = copy(world)
        self.world._site_kinematics = {}
        self.stance = self.adapter.predictor.model.feet(self.adapter.physical(world.q_init[None], heading=ROOM))[0][0]
        # The chart the current stance's arm motions are planned in: its heading.
        self.heading = self.world.locked_heading = float(chart_heading(self.stance[None])[0])
        # Kinematics with the heading locked at the start stance's, as the cuRobo planner's are.
        self.world.robot_container = replace(
            world.robot_container, kinematics=get_kinematics(world.model, world.device_cfg, heading=self.heading))
        self.neutral_world = world
        self.by_op = {}
        self.last_state = None
        block, offset = 0, 0
        for idx, op in enumerate(skeleton):
            typ = op.operator.metadata.action_type
            if typ == "step":
                self.by_op[idx] = (block, offset)
                offset += 1
            elif typ in ("pick", "place"):
                offset = 0
                block += 1
        self.skeleton = skeleton
        self.bindings = particle
        self.deadline = deadline
        self.charts = curobo_cfg(world.model)
        self.replayed = {}
        self.physical_cfg = None
        self._fallback = None
        # The run's fallback planner cache, shared by its tries.
        self.planners = planners
        # The first stance's sole hold, entered holding nothing.
        self.sole_tracking_scale = sole_tracking_scale({})

    def room_state(self, state):
        """Return ``state``, given in the current stance's heading, in room coordinates."""
        q, v = to_room(state.position, self.heading, state.velocity)
        return JointState(position=q, velocity=v, joint_names=state.joint_names)

    def arriving_state(self, plan):
        """Return the last frame of step segment ``plan`` in the current stance's heading."""
        q, v, a = from_room(plan.position[-1:], self.heading, plan.velocity[-1:], plan.acceleration[-1:])
        return JointState(position=q, velocity=v, acceleration=a, joint_names=plan.joint_names)

    def initial_velocity(self):
        initial, _, _, *preparations = self.inputs[0]
        source = preparations[0].initial if preparations and preparations[0] is not None else initial
        return self.adapter.planner(source.tensors[:6], heading=self.heading)[1]

    def approach(self, op, particle, ik_tol):
        """Return ``(q_pre, q_post, insert_direction, leave_direction)`` of pick or place ``op`` on the current stance,
        raising ``ValueError`` where a posture misses ``ik_tol`` or cannot be cleared of the scene."""
        from cutamp.motion.approach import (approach_targets, clear_shift, hand_meets_object, line_directions,
                                            near_vertical)
        from cutamp.optimization.ik import pose_constraints
        from cutamp.optimization.ik.projection import GN_COLL_MARGIN, collision_penetration, gn_project_balanced
        from cutamp.utils.common import grasp_7dof_to_mat4x4, transform_spheres

        self.check_supported_start()
        kind, arm = op.operator.metadata.action_type, op.operator.metadata.arm
        q = charted(particle, op.arg("q"), self.heading).reshape(1, -1)
        hand = hand_poses(self.world, q, arm, heading=self.heading)[0]
        default = torch.stack(approach_targets(hand, kind))
        world, stances = self.neutral_world, self.stance.reshape(1, 2, 3).expand(2, -1, -1).to(q)
        # The posture's mass centre (x, y), the goal the two postures keep.
        com = fk_state(world, q, world.kinematics_jac, heading=self.heading).robot_com.reshape(-1, 4)[:, :2].clone()
        com = com.expand(2, -1)

        def solve(targets):
            """Return the two postures solved to ``targets`` and whether each is in contact."""
            linked = gn_project_balanced(world, q.expand(2, -1), targets, arm, stances, iters=APPROACH_ITERS,
                                         com_goal=com, heading=self.heading).to(q)
            linked = pose_constraints.project(world, linked, stances, targets, arm, heading=self.heading)[0]
            # Per posture: the hand's, the left sole's and the right sole's position and rotation misses.
            miss = pose_constraints.residuals(world, linked, stances, targets, arm,
                                              heading=self.heading)[0].reshape(2, 3, 2, 3).norm(dim=-1)
            reached = ik_tol.met(miss[:, 0, 0], miss[:, 0, 1]) & ik_tol.soles_met(miss[:, 1:, 0], miss[:, 1:, 1]).all(1)
            if not reached.all():
                raise ValueError("Actual stance cannot reach manipulation pre/post keyframes")
            spheres = fk_state(world, linked.contiguous(), heading=self.heading).robot_spheres
            return linked, collision_penetration(world, spheres) > 0

        linked, hit = solve(default)
        directions = list(line_directions(hand, kind))
        if not hit.any():
            return linked[0].detach(), linked[1].detach(), directions[0], directions[1]

        # A keyframe still in contact fails here, as the motion stage accepts no frame in contact.
        blocked = ValueError("Manipulation pre/post keyframe is in collision")
        world_from_obj = held_object_pose(world, arm, hand,
                                          torch.inverse(grasp_7dof_to_mat4x4(particle[op.arg("grasp")]).to(hand)))
        obj = transform_spheres(world.get_collision_spheres(op.arg("obj")), world_from_obj)
        carries = (kind == "place", kind == "pick")  # which of pre, post holds the object
        targets = default.clone()
        for k in hit.nonzero().flatten().tolist():
            body = transform_spheres(world.hand_spheres(arm), default[k])
            if carries[k]:
                carried = obj.clone()
                carried[:, :3] += default[k, :3, 3] - hand[:3, 3]
                body = torch.cat([body, carried])
            shift = clear_shift(world.collision_fn, body, GN_COLL_MARGIN)
            if shift is None or not shift.any():  # boxed in, or the contact is not the hand's: no target clears it
                raise blocked
            targets[k, :3, 3] += shift.to(targets)
            if not (targets[k, :3, 3] - hand[:3, 3]).norm() > 1e-6:
                raise ValueError("A guided pre/post pose leaves no line to the grasp")
        again, still = solve(targets)
        if (still & hit).any():
            raise blocked
        linked = torch.where(hit[:, None], again, linked)
        palms = hand_poses(self.world, linked, arm, heading=self.heading)
        for k in hit.nonzero().flatten().tolist():
            start, end = (palms[0], hand) if k == 0 else (hand, palms[1])
            line = end[:3, 3] - start[:3, 3]
            length = line.norm()
            if carries[k]:
                away = (line if k == 1 else -line) / length  # from the grasp or place pose toward this pose
                if not near_vertical(-away):
                    raise ValueError("A guided line would drag the carried object along its support")
            elif hand_meets_object(world.hand_spheres(arm), start, end, obj):
                raise ValueError("The open hand meets the object on its straight line")
            directions[k] = (line / length).detach().float().cpu()
        return linked[0].detach(), linked[1].detach(), directions[0], directions[1]

    def build_collision_checker(self):
        world = self.world
        self.scene_collision_checker = SceneCollision.from_config(
            SceneCollisionCfg(device_cfg=world.device_cfg, scene_model=get_world_cfg(world.env, include_movables=True))
        )
        self._install_collision_kinematics()

    def _install_collision_kinematics(self):
        # Collision FK with its own workspace and writable attachment sphere slots.
        cfg = self.world.kinematics.config
        params = copy(cfg.kinematics_config)
        params.link_spheres = params.link_spheres.clone()
        self.kinematics = Kinematics(replace(cfg, kinematics_config=params), compute_com=True)
        self.attachment_manager = AttachmentManager(self.kinematics, self.scene_collision_checker, self.world.device_cfg)

    def set_support_stance(self, stance):
        self.stance = stance
        if self._fallback is not None:
            self._fallback.set_support_stance(stance)

    def fallback_planner(self, object_poses, held):
        """Return the cuRobo fallback planner for the current stance with ``object_poses`` and ``held`` set in its
        scene, the start stance's kept and reset across tries."""
        dropped = self.physical_cfg is None and self.planners.get("start") is not self._fallback
        if self._fallback is not None and dropped:
            self._fallback = None
        if self._fallback is None:
            shared = self.planners.get("start") if self.physical_cfg is None else None
            scene = None
            if shared is not None:
                if self.planners.get("env") is not self.world.env:  # this plan's first try on it loads its scene
                    scene = get_world_cfg(self.world.env, include_movables=True)
                if not _holds(self.planners, self.world, scene):
                    shared = None
                    _drop(self.planners)
            if shared is None:
                if self.physical_cfg is None and self.planners.pop("dropped", False):
                    # A dropped planner sits in reference cycles, so collect it to free its GPU memory first.
                    gc.collect()
                    torch.cuda.empty_cache()
                shared = ms.build_motion_planner(self.world, initial_soles=self.stance, robot_cfg=self.physical_cfg)
                if self.physical_cfg is None:
                    built_on = get_world_cfg(self.world.env, include_movables=True)
                    self.planners.update(start=shared, env=self.world.env, device=self.world.device_cfg.device,
                                         holds=_obstacle_counts(built_on), heading=self.heading)
                    _drop_on_curobo_error(shared, self.planners)
            else:
                reset_planner(shared)
                shared.set_support_stance(self.stance)
                if scene is not None:
                    try:
                        shared.update_world(scene)
                    except Exception:  # the storage may be half loaded: the next try builds a fresh planner
                        _drop(self.planners)
                        raise
                    self.planners["env"] = self.world.env
            self._fallback = shared
            self._fallback.update_tool_pose_criteria({
                f: ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=self.sole_tracking_scale,
                                                                   device_cfg=self.world.device_cfg)
                for f in self.world.model.sole_frames
            })
        planner = self._fallback
        for name, pose in object_poses.items():
            planner.scene_collision_checker.update_obstacle_pose(
                name=name, w_obj_pose=Pose.from_matrix(pose.reshape(1, 4, 4))
            )
            planner.scene_collision_checker.enable_obstacle(name=name, enable=True)
        for name, _ in held.values():
            planner.scene_collision_checker.enable_obstacle(name=name, enable=False)
        # Copy the attachment spheres fit at grasp time into trajopt's FK buffers.
        planner.attachment_manager.kinematics_params.link_spheres.copy_(self.attachment_manager.kinematics_params.link_spheres)
        return planner

    def configure_stance(self, held):
        """Make the last step's stance the one the arm motions are planned on, rebuilding ``world``'s kinematics for
        it."""
        world = self.world
        angles = self.last_state.tensors[4][0, self.adapter.columns]
        self.heading = world.locked_heading = float(chart_heading(self.stance[None])[0])
        physical_cfg = deepcopy(self.charts)
        kin_cfg = physical_cfg["robot_cfg"]["kinematics"]
        kin_cfg["lock_joints"].update(dict(zip(world.model.head_joints, angles.tolist())))
        set_stance_base_limits(kin_cfg, self.stance.tolist(), model=world.model, heading=self.heading)

        # The joined trajectory starts at the controller's terminal state, so it is bounded by the URDF's own ranges.
        kin_cfg["cspace"]["position_limit_clip"] = [0.0] * len(kin_cfg["cspace"]["joint_names"])
        kin = get_kinematics(world.model, world.device_cfg, robot_cfg=physical_cfg, heading=self.heading)
        world.robot_container = replace(
            world.robot_container, kinematics=kin, joint_limits=kin.get_joint_limits().position
        )
        world._kinematics_jac = world._segment_torques = None
        world._site_kinematics.clear()
        self.physical_cfg = physical_cfg
        self.sole_tracking_scale = sole_tracking_scale(held)
        self._fallback = None
        old = self.attachment_manager.kinematics_params
        self._install_collision_kinematics()
        new = self.attachment_manager.kinematics_params
        for arm in held:
            link = ms._ATTACH_LINK_FOR_ARM[arm]
            new_ids = new.get_sphere_index_from_link_name(link)
            new.link_spheres[:, new_ids] = old.link_spheres[:, old.get_sphere_index_from_link_name(link)]
        self.adapter.head = angles

    def check_supported_start(self):
        check_deadline(self.deadline, "step refinement exceeded the planner deadline")

    def _segment(self, trace, arrival, phase, **details):
        """Return the step model's ``trace`` as a room-coordinate segment and its record, once checked to join
        ``arrival``."""
        q, v = self.adapter.planner(trace, heading=ROOM)
        q, v = q[0].contiguous(), v[0].contiguous()
        if not boundary_joins(q[:1], v[:1], arrival.position, arrival.velocity):
            raise ValueError(f"{phase} cannot join incoming position and velocity")
        plan = JointState(
            position=q,
            velocity=v,
            acceleration=torch.gradient(v, spacing=CONTROL_DT, dim=0)[0].contiguous(),
            joint_names=list(self.world.model.joint_names),
        )
        return plan, dict(
            phase=phase,
            dt=CONTROL_DT,
            source="frozen_policy_world_model",
            head=trace[4][0, :, self.adapter.columns].detach(),
            head_velocity=trace[5][0, :, self.adapter.columns].detach(),
            **details,
        )

    def step_segments(self, idx, last, object_poses, held):
        """Return step ``idx``'s segments from the loop's last refresh, checked to join ``last``, the arm motion's
        arriving state."""
        self.check_supported_start()
        block, j = self.by_op[idx]
        last = self.room_state(last)
        segments = []
        if j == 0:
            start, commands, prediction, prep = self.inputs[block]
            first = tuple(x[:, 0] for x in prep.steps[0].trajectory) if prep is not None else start.tensors[:6]
            q, v = self.adapter.planner(first, heading=ROOM)
            if not boundary_joins(q, v, last.position, last.velocity):
                raise ValueError("Stored step does not start where the arm motion ended")
            bound = {
                arm: (name, torch.linalg.inv(self.world.tool_from_ee[self.world.tool_frame_for_arm(arm)]) @ tf)
                for arm, (name, tf) in held.items()
            }
            if prep is not None:
                segments.append(self._segment(prep.steps[0].trajectory, last, "model_preparation"))
                q, v = self.adapter.planner(start.tensors[:6], heading=ROOM)
                last = JointState(position=q, velocity=v, joint_names=list(self.world.model.joint_names))
            order = "".join(s.side for s in prediction.steps)
            _check_issued_landings(self.adapter.predictor, start, order, commands, prediction, self.world.model)
            geometry = validate_step_geometry(
                self.neutral_world, self.adapter, prediction, object_poses=object_poses, held=bound
            )
            if not geometry["valid"].all():
                raise ValueError("Predicted step trajectory violates collision or support constraints")
            self.replayed[block] = self.inputs[block]
        start, commands, prediction, _ = self.replayed[block]
        state = self.last_state if j else start
        step = prediction.steps[j]
        ticks = int(step.valid_ticks.sum())
        trace = tuple(torch.cat((x[:, None], y[:, :ticks]), dim=1) for x, y in zip(state.tensors, step.trajectory))
        plan, summary = self._segment(
            trace,
            last,
            "model_step_" + step.side,
            foot=step.side,
            command=commands[0, j].tolist(),
            xy_error_m=step.xy_error[0].tolist(),
            yaw_error_rad=step.yaw_error[0].tolist(),
            hold_ticks=ticks - int(step.clock[0]),
        )
        segments.append((plan, summary))
        self.last_state, self.stance = step.terminal, step.achieved[0]
        op = self.skeleton[idx]
        self.bindings[op.arg("q_land")] = plan.position[-1]  # room coordinates, as the step model landed
        self.bindings[chart_key(op.arg("q_land"))] = plan.position.new_zeros(())
        self.bindings[op.arg("sole_to")] = self.stance["LR".index(step.side)]
        if j + 1 == len(prediction.steps):
            self.configure_stance(held)
        return segments



@torch.no_grad()
def head_stop(angle, rate, acceleration, count, dt, *, max_acceleration, max_jerk):
    """Return the head's two angles ``[count, 2]`` over an arm segment, brought from ``rate`` to rest at ``angle`` by
    the shortest minimum-jerk stop within the limits."""
    if not (rate.any() or acceleration.any()):
        return angle.expand(count, -1)
    rest = torch.zeros_like(rate)
    for frames in range(2, count + 1):
        stop, _, acc, jerk = ms._quintic_segment(angle, angle, rate, rest, acceleration, rest, frames, dt)
        if acc.abs().max() <= max_acceleration and jerk.abs().max() <= max_jerk:
            return torch.cat((stop, angle.expand(count - frames, -1)))
    raise ValueError("Predicted head velocity cannot come to rest within the arm motion")


def head_series(plan, world):
    """Set each entry of ``plan``'s ``head`` to its frames' head angles ``[T, 2]``, a step's as predicted and an arm
    segment's brought to rest by :func:`head_stop`."""
    # ponytail: the stop is not clamped to the head joints' range, which matters only if a step ends at that limit.
    limits = world.robot_container.kinematics.get_joint_limits()
    head = rate = acceleration = world.q_init.new_zeros(2)
    for entry in plan:
        if "step" in entry:
            series, rates = entry["step"].pop("head"), entry["step"].pop("head_velocity")
            head, rate, acceleration = series[-1], rates[-1], (rates[-1] - rates[-2]) / CONTROL_DT
        else:
            count = entry["plan"].position.reshape(-1, entry["plan"].position.shape[-1]).shape[0]
            series = head_stop(head, rate, acceleration, count, entry["dt"],
                               max_acceleration=float(limits.acceleration[1].min()),
                               max_jerk=float(limits.jerk[1].min()))
            rate = acceleration = torch.zeros_like(head)
        entry["head"] = series


def plan_predicted_step_motion(skeleton, row, predictions, adapter, world, *, timer, ik_tol, deadline, planners):
    """Return a stepped plan's checked motion and its metrics, or None and the rejection reason."""
    from cutamp.optimization.loop.plan_result import _evidence

    bindings = dict(row.particle)  # each posture in its stance's chart, with its heading entry
    motion = PredictedSteppedMotion(skeleton, bindings, predictions, adapter, world, deadline, planners)
    try:
        plan, metrics = ms.solve_curobo(skeleton, bindings, motion.world, timer, step_motion=motion, ik_tol=ik_tol)
        head_series(plan, world)
    except (ValueError, RuntimeError, TimeoutError) as exc:
        return None, {"motion_validation": "rejected", "reason": str(exc)}
    # The postures are the loop's, so their balance is the one its last refresh measured.
    centers, margins = row.metrics["com_center_distances_m"], row.metrics["com_margins_m"]
    places = [idx for idx, op in enumerate(skeleton) if op.operator.metadata.action_type in ("pick", "place")]
    connected = []
    for i, (idx, record) in enumerate(zip(places, row.metrics["gaps"], strict=True)):
        block = dict(record, op_idx=idx, center_distance_m=centers[i], margin_m=margins[i], steps=[])
        if i in motion.replayed:
            _, commands, pred, _ = motion.replayed[i]
            block.update(
                commands=commands[0].tolist(),
                final_xy_error_m=pred.final_xy_error[0].tolist(),
                final_yaw_error_deg=pred.final_yaw_error[0].rad2deg().tolist(),
            )
            block["steps"] = [
                dict(foot=s.side, xy_error_m=s.xy_error[0].tolist(), yaw_error_deg=s.yaw_error[0].rad2deg().tolist())
                for s in pred.steps
            ]
        connected.append(block)
    row.particle.update(bindings)
    row.evidence = _evidence(motion.adapter, motion.replayed)
    return plan, {
        **metrics,
        "motion_validation": "model_predicted",
        "connected_motion_gaps": connected,
        # None: a plan without steps predicts no landing.
        "max_predicted_landing_xy_m": max(
            (max(pred.final_xy_error.max().item(), *(s.xy_error.max().item() for s in pred.steps))
             for _, _, pred, _ in motion.replayed.values()),
            default=None,
        ),
        "max_predicted_landing_yaw_deg": max(
            (max(pred.final_yaw_error.rad2deg().max().item(), *(s.yaw_error.rad2deg().max().item() for s in pred.steps))
             for _, _, pred, _ in motion.replayed.values()),
            default=None,
        ),
    }


#: The most rows the arm-motion check tries per plan, in ``PlanRow.order``.
MOTION_PLAN_TRIES = 10


def _validate_motion_rows(rows, attempt, *, deadline):
    """Try ``attempt`` on ``rows`` in ``row.order`` until one passes, ``MOTION_PLAN_TRIES`` or the deadline, and
    return the attempt count and failures."""
    diagnostics = {"motion_plan_attempts": 0, "motion_plan_failures": []}
    if not rows or (deadline is not None and monotonic() >= deadline):
        return diagnostics
    for rank, row in enumerate(sorted(rows, key=lambda row: row.order)):
        if diagnostics["motion_plan_attempts"] >= MOTION_PLAN_TRIES:
            break
        if deadline is not None and monotonic() >= deadline:
            break
        row.motion_plan, info = attempt(row)
        row.metrics.update(info)
        diagnostics["motion_plan_attempts"] += 1
        if row.motion_plan is not None:
            row.metrics["motion_plan_rank"] = rank
            break
        diagnostics["motion_plan_failures"].append(info.get("reason", info["motion_validation"]))
    return diagnostics


def check_arm_motion(rows, skeleton, world, checker, *, timer, deadline) -> dict:
    """Run the arm-motion check on a plan's valid ``rows``, storing each tried row's motion in ``row.motion_plan``,
    and return the attempt count and failures."""
    ik_tol = IKTol.from_checker(checker)
    planners = run_planners()  # the fallback planner cache every try shares

    def attempt(row):
        adapter, saved = row.motion_inputs
        traces = {block: _take(trace, 0, world.q_init.device) for block, trace in saved.items()}
        return plan_predicted_step_motion(skeleton, row, traces, adapter, world, timer=timer, ik_tol=ik_tol,
                                          deadline=deadline, planners=planners)

    with prediction_precision():  # the step model's FP32 matmuls, as in the loop's refreshes
        return _validate_motion_rows(rows, attempt, deadline=deadline)
