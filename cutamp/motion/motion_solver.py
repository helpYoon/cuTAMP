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

"""Arm motions between a plan's postures, a direct path first and cuRobo's planner second, checked by the balance
gate."""

import contextlib
import logging
import math
from typing import List, Optional

import torch

from curobo.motion_planner import MotionPlanner
from curobo.scene import Mesh, Obstacle
from curobo.sphere_fit import SphereFitType
from curobo.types import JointState, Pose

from cutamp.optimization.objective.balance import hand_poses, soles_planted
from cutamp.motion.approach import LINE_BACKTRACK, LINE_END_TOL, LINE_TOL
from cutamp.optimization.objective.judging import IKTol
from cutamp.robots import get_motion_planner
from cutamp.robots.curobo import (MOTION_INTERPOLATION_DT, hand_tracking, joint_columns, joint_state, model_frames,
                                  self_collision_cost, strip_heading)
from cutamp.stepping.chart import ROOM, charted, from_room, to_room
from cutamp.problem.tamp_world import TAMPWorld
from cutamp.utils.common import (
    action_4dof_to_mat4x4,
    get_world_cfg,
    grasp_7dof_to_mat4x4,
    sole_matrices,
    transform_spheres,
)
from cutamp.utils.plan_structure import held_object_pose
from cutamp.utils.timer import TorchTimer
from cutamp.utils.visualizer import Visualizer

_log = logging.getLogger(__name__)


def _plan_arm_to_conf(
    planner,
    conf: torch.Tensor,
    last_js: JointState,
    *,
    disable_obstacle: Optional[str],
    ground_op,
    around: JointState,
):
    """Return cuRobo's plan from ``last_js`` to posture ``conf`` with ``disable_obstacle`` off and samples drawn
    around ``around``, raising ``RuntimeError`` if it fails."""
    target_js = JointState.from_position(conf.reshape(1, -1), joint_names=list(planner.kinematics.joint_names))
    # Trajopt needs autograd, which the caller may have turned off.
    with _disabled_world_obstacle(planner, disable_obstacle), torch.enable_grad():
        result = planner.plan_cspace(target_js, last_js, max_attempts=20, around=around)
    if result is None or not result.success.any():
        raise RuntimeError(f"cspace-anchored plan failed for {ground_op}")
    return result


@contextlib.contextmanager
def _disabled_world_obstacle(planner, name):
    """Disable the planner's obstacle ``name``, if given, inside the block."""
    if name is None:
        yield
        return
    sc = planner.scene_collision_checker
    sc.enable_obstacle(name=name, enable=False)
    try:
        yield
    finally:
        sc.enable_obstacle(name=name, enable=True)


@contextlib.contextmanager
def _line_motion(planner, arm: str, world_direction: Optional[torch.Tensor] = None, *, frame: str):
    """Hold the hand of tool frame ``frame`` on a straight line along the goal hand's +x, or ``world_direction``, in
    the planner's calls inside the block."""
    from curobo.types import ToolPoseCriteria

    device_cfg = planner.device_cfg
    line = (ToolPoseCriteria.linear_motion(axis="x", device_cfg=device_cfg) if world_direction is None
            else ToolPoseCriteria.linear_motion(direction=world_direction, device_cfg=device_cfg))
    planner.update_tool_pose_criteria({frame: line})
    try:
        yield
    finally:
        planner.update_tool_pose_criteria({frame: hand_tracking(device_cfg)})


def check_line(palm: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> None:
    """Raise a ``line`` gate error unless the palm positions ``palm`` ``[T, 3]`` follow the line from ``start`` to
    ``end`` within ``LINE_TOL``, ``LINE_BACKTRACK`` and ``LINE_END_TOL``."""
    n = palm.shape[0]
    axis = end - start
    u = axis / axis.norm().clamp_min(1e-9)
    rel = palm - start
    along = rel @ u
    lateral = (rel - along.unsqueeze(-1) * u).norm(dim=-1)
    k = int(lateral.nan_to_num(nan=math.inf).argmax())
    if not float(lateral[k]) <= LINE_TOL:
        raise _gate_error("line", f"palm strays {1000 * float(lateral[k]):.1f} mm from its line at frame {k} of {n}")
    drop = along.cummax(0).values - along
    k = int(drop.nan_to_num(nan=math.inf).argmax())
    if not float(drop[k]) <= LINE_BACKTRACK:
        raise _gate_error("line", f"palm backs up {1000 * float(drop[k]):.1f} mm along its line at frame {k} of {n}")
    miss = float((palm[-1] - end).norm())
    if not miss <= LINE_END_TOL:
        raise _gate_error("line", f"palm ends {1000 * miss:.1f} mm from its line's end at frame {n - 1} of {n}")


# Each arm's attach link in the robot's YAML, whose sphere slots ``_attach_object`` fills.
_ATTACH_LINK_FOR_ARM = {
    "left": "attached_object_left",
    "right": "attached_object_right",
}


def held_fit_obstacle(obstacle: Obstacle) -> Obstacle:
    """Return the obstacle a held object's spheres are fit to: a Mesh's world-frame convex hull, else the obstacle."""
    if not isinstance(obstacle, Mesh):
        return obstacle
    hull = obstacle.get_trimesh_mesh(transform_with_pose=True).convex_hull
    return Mesh(name=obstacle.name, vertices=hull.vertices, faces=hull.faces, pose=[0, 0, 0, 1, 0, 0, 0])


def _attach_object(planner, obj_name: str, last_js: JointState, arm: str, *, frame: str):
    """Attach scene obstacle ``obj_name`` to ``arm``'s attach link, its fitted spheres moved into the frame of tool
    frame ``frame``."""
    am = planner.attachment_manager
    link_name = _ATTACH_LINK_FOR_ARM[arm]
    kp = am.kinematics_params
    idx = kp.get_sphere_index_from_link_name(link_name)
    scene = planner.scene_collision_checker.scene_model  # the scene the attach disables the object in
    obstacle = (scene[0] if isinstance(scene, list) else scene).get_obstacle(obj_name)
    if obstacle is None:
        raise ValueError(f"{obj_name} is not in the motion planner's scene")
    am.attach(last_js, [held_fit_obstacle(obstacle)], link_name=link_name, num_spheres=len(idx),
              sphere_fit_type=SphereFitType.VOXEL, disable_obstacle_names=[obj_name])
    # The attach link is a fixed identity child of the tool frame, so this is the link's pose.
    world_from_link = planner.kinematics.compute_kinematics(last_js).tool_poses.get_link_pose(frame)
    idx = idx[kp.link_spheres[0, idx, 3] > 0]  # fitted spheres, not the radius -100 padding
    kp.link_spheres[0, idx, :3] = world_from_link.inverse().transform_points(kp.link_spheres[0, idx, :3]).view(-1, 3)


def _detach_object(planner, obj_name: str, arm: str):
    """Detach ``obj_name`` from ``arm``'s attach link and re-enable it as a world obstacle."""
    planner.attachment_manager.detach(link_name=_ATTACH_LINK_FOR_ARM[arm], enable_obstacle_names=[obj_name])
    planner.scene_collision_checker.enable_obstacle(name=obj_name, enable=True)


def _held_obj_poses(world: TAMPWorld, held: dict, plan: JointState) -> dict:
    """Return ``{arm: (obj_name, world_from_obj per frame)}`` along ``plan`` for every arm in ``held``."""
    out = {}
    for arm in ("left", "right"):
        if arm not in held:
            continue
        obj_name, grasp_tf = held[arm]
        hand = hand_poses(world, model_frames(world.model, plan).position, arm, heading=world.locked_heading)
        out[arm] = (obj_name, held_object_pose(world, arm, hand, grasp_tf))
    return out


def build_motion_planner(world: TAMPWorld, *, initial_soles, robot_cfg=None) -> MotionPlanner:
    """Build the trajopt planner on ``world.model`` and its scene with the movables, its balance cost starting on
    ``initial_soles``."""
    return get_motion_planner(
        world.model,
        get_world_cfg(world.env, include_movables=True),
        device_cfg=world.device_cfg,
        initial_soles=initial_soles,
        heading=world.locked_heading,
        robot_cfg=robot_cfg,
    )


def _quintic_segment(q0, q1, v0, v1, a0, a1, count, dt):
    """Return the minimum-jerk positions, velocities, accelerations and jerks on ``count`` frames between the given
    end states."""
    duration = (count - 1) * dt
    t = torch.linspace(0, 1, count, device=q0.device, dtype=torch.float64)[:, None]
    p0, p1 = q0.double(), q1.double()
    b = v0.double() * duration
    c = a0.double() * (0.5 * duration**2)
    dp = p1 - p0 - b - c
    dv = v1.double() * duration - b - 2 * c
    da = a1.double() * duration**2 - 2 * c
    d, e, f = 10 * dp - 4 * dv + 0.5 * da, -15 * dp + 7 * dv - da, 6 * dp - 3 * dv + 0.5 * da
    pos = p0 + t * (b + t * (c + t * (d + t * (e + t * f))))
    vel = (b + t * (2 * c + t * (3 * d + t * (4 * e + 5 * t * f)))) / duration
    acc = (2 * c + t * (6 * d + t * (12 * e + 20 * t * f))) / duration**2
    jerk = (6 * d + t * (24 * e + 60 * t * f)) / duration**3
    pos[0], pos[-1], vel[0], vel[-1], acc[0], acc[-1] = p0, p1, v0, v1, a0, a1
    return tuple(x.to(q0) for x in (pos, vel, acc, jerk))


def _smooth_arm_segment(plan, names, dt):
    """Return ``plan`` with its ``names`` joints replaced by a minimum-jerk curve between their end states."""
    cols = joint_columns(plan, names)
    q = plan.position.reshape(-1, len(plan.joint_names))[:, cols]
    v = plan.velocity.reshape(-1, len(plan.joint_names))[:, cols]
    a = plan.acceleration.reshape(-1, len(plan.joint_names))[:, cols]
    if len(q) < 2:
        return plan
    samples = _quintic_segment(q[0], q[-1], v[0], v[-1], a[0], a[-1], len(q), dt)
    result = plan.clone()
    for field, x in zip(("position", "velocity", "acceleration", "jerk"), samples):
        arr = getattr(result, field)
        if arr is not None:
            arr[..., cols] = x
    return result


def _select_idle_arm_route(path, names, dt, collides):
    """Return the idle arm's direct route, or the least blend toward cuRobo's detour that clears ``collides``, with
    its source."""
    direct = _smooth_arm_segment(path, names, dt)
    if not collides(direct):
        return direct, "curobo_nominal_arm"
    cols = joint_columns(path, names)
    for fraction in (0.25, 0.5, 0.75):
        candidate = path.clone()
        for field in ("position", "velocity", "acceleration", "jerk"):
            original = getattr(path, field)
            if original is not None:
                getattr(candidate, field)[..., cols] = torch.lerp(
                    getattr(direct, field)[..., cols], original[..., cols], fraction
                )
        if not collides(candidate):
            return candidate, "curobo_collision_avoidance"
    return path, "curobo_collision_avoidance"


def _direct_supported_path(start, target, kin, model, dt, *, heading, world, stance):
    """Return the direct path from ``start`` to ``target`` (:func:`_direct_curve`) over the least duration that keeps
    the speed and jerk limits and the ZMP inside the functional stability region."""
    from cutamp.optimization.objective.balance import least_balanced_time_scale

    q0 = start.position.reshape(-1)
    # The least duration at unit peak speed with each joint's jerk, 60 d / T^3 at the ends, inside its limit.
    move = (target - q0).abs()
    jerk_time = float((60 * move / strip_heading(kin, kin.get_joint_limits().jerk[1].reshape(-1)).to(move)).pow(1 / 3).max())
    count = 1 + math.ceil(max(0.5, 1.875 * float(move.max()), jerk_time) / dt)
    path = _direct_curve(start, target, kin, model, dt, count, heading)
    scale = least_balanced_time_scale(world, model_frames(world.model, path), stance, heading=heading)
    if not 1.0 < scale < math.inf:
        return path
    return _direct_curve(start, target, kin, model, dt, 1 + math.ceil(scale * (count - 1)), heading)


def _direct_curve(start, target, kin, model, dt, count, heading):
    """Return the minimum-jerk path from ``start`` to ``target`` on ``count`` frames, its leg and base joints
    corrected to keep both soles on their goals and the mass centre on the line between its ends."""
    from cutamp.optimization.ik.projection import _sole_residual_and_jacobian, between, com_and_jacobian, sole_indices

    q0 = start.position.reshape(-1)
    v0, a0 = start.velocity.reshape(-1), start.acceleration.reshape(-1)
    zero = torch.zeros_like(q0)
    q, v, a, jerk = _quintic_segment(q0, target, v0, zero, a0, zero, count, dt)
    sole_idx = sole_indices(kin, model)

    def fk(curve):
        return kin.compute_kinematics(joint_state(kin, curve.contiguous(), heading, locked=None))

    # Each sole's goal along the motion, from its start pose to its end pose.
    poses = fk(q).tool_poses
    sole = sole_matrices(poses, model.sole_frames, count)  # [count, 2, 4, 4]
    first, last = sole[:1], sole[-1:]
    t = torch.linspace(0, 1, count, device=q.device, dtype=q.dtype)[:, None]
    s = (t.pow(3) * (10 - 15 * t + 6 * t.square()))[:, :, None]
    goals = between(first, last, s)
    joints = range(len(model.joint_names))
    cols = torch.tensor(list(joints[model.legs]) + list(joints[model.base]), device=q.device)
    lower, upper = strip_heading(kin, kin.get_joint_limits().position)[:, cols].to(q)
    identity = torch.eye(len(cols), dtype=torch.float64, device=q.device)
    every = torch.ones_like(q)

    def soles_and_centre(curve):
        """Return the soles' residual and Jacobian and the mass centre (x, y) with its Jacobian, by autograd."""
        q_g = curve.detach().requires_grad_(True)
        with torch.enable_grad():
            state = fk(q_g)
            com, jcom = com_and_jacobian(state, q_g, count)
        with torch.no_grad():
            residual, jac = _sole_residual_and_jacobian(state, sole_idx, goals, every)
        return residual, jac[:, :, cols].double(), com.detach(), jcom[:, :, cols].double()

    curve = q.clone()
    line = None
    steps = 5
    for step in range(steps):
        residual, J, com, Jc = soles_and_centre(curve)
        if line is None:  # the mass centre's line, set while the curve's ends are the given states
            line = torch.lerp(com[:1], com[-1:], s[:, :, 0])
        off = (line - com).double().unsqueeze(-1)
        if residual.abs().max() < 0.0001 and off.abs().max() < 0.0001:
            break
        inv = torch.linalg.inv(J.mT @ J + 0.00005 * identity)
        delta = inv @ J.mT @ residual.double().unsqueeze(-1)
        # The mass centre's step, inside the soles' null space ``free``, on every step but the last.
        if step < steps - 1:
            free = identity - inv @ J.mT @ J
            A = Jc @ free
            delta = delta + free @ A.mT @ torch.linalg.solve(A @ A.mT + 1e-8 * identity[:2, :2], off - Jc @ delta)
        # Each step is capped in size and projected onto the joint limits.
        curve[:, cols] = (curve[:, cols] + delta.squeeze(-1).clamp(-0.18, 0.18).to(curve)).clamp(lower, upper)
    # Taper the correction at each boundary so the polynomial's measured incoming velocity is preserved.
    taper = (t / 0.08).clamp(max=1) * ((1 - t) / 0.08).clamp(max=1)
    taper = taper.square() * (3 - 2 * taper)
    delta = (curve - q) * taper
    dv = torch.gradient(delta, spacing=(dt,), dim=0, edge_order=2)[0]
    da = torch.gradient(dv, spacing=(dt,), dim=0, edge_order=2)[0]
    dj = torch.gradient(da, spacing=(dt,), dim=0, edge_order=2)[0]
    dv[[0, -1]] = 0
    da[[0, -1]] = 0
    return JointState(
        position=q + delta.to(q),
        velocity=v + dv.to(q),
        acceleration=a + da.to(q),
        jerk=jerk + dj.to(q),
        joint_names=list(model.joint_names),
    )


def _motion_collisions(planner, world, self_collision, q, dt):
    """Return per frame of ``q`` whether it collides with itself and whether its swept spheres meet the scene."""
    from curobo._src.geom.collision.buffer_collision import CollisionBuffer

    spheres = planner.kinematics.compute_kinematics(JointState.from_position(q.contiguous())).robot_spheres
    self_collision.setup_batch_tensors(*spheres.shape[:2])
    robot = ~(self_collision.forward(spheres).reshape(-1) <= 0)
    spheres = spheres.reshape(1, len(q), -1, 4).contiguous()
    collided = planner.scene_collision_checker.get_swept_sphere_distance_raw(
        spheres,
        CollisionBuffer.from_shape(spheres.shape, world.device_cfg),
        q.new_ones(1),
        q.new_zeros(1),
        q.new_tensor([dt]),
        return_loss=True,
    )
    return robot, ~(collided.reshape(len(q), -1) <= 0).all(1)


def _check_supported_path_geometry(planner, world, self_collision, plan, dt):
    """Raise a gate error where ``plan`` leaves the joint limits, collides with itself or sweeps into the scene."""
    q = model_frames(world.model, plan).position
    bounds = planner.kinematics.get_joint_limits().position
    if not ((q >= bounds[0] - 1e-6) & (q <= bounds[1] + 1e-6)).all():
        raise _gate_error("joint_limits", "Supported motion leaves the planner joint limits")
    robot, scene = _motion_collisions(planner, world, self_collision, q, dt)
    if robot.any():
        raise _gate_error(
            "self_collision", f"self-collision on the returned trajectory at frame {int(robot.nonzero()[0])}"
        )
    if scene.any():
        raise _gate_error(
            "scene_collision", f"Swept scene collision on the returned trajectory at frame {int(scene.nonzero()[0])}"
        )


def _check_path_rates(planner, plan):
    limits = planner.kinematics.get_joint_limits()
    cols = joint_columns(plan, limits.joint_names)
    for field in ("velocity", "acceleration", "jerk"):
        bound = getattr(limits, field)
        x = getattr(plan, field)
        if x is not None:
            x = x[..., cols]
            if not ((x >= bound[0] - 1e-5) & (x <= bound[1] + 1e-5)).all():
                raise _gate_error(field, f"Supported motion exceeds the planner's {field} limits")


def solve_curobo(
    plan_skeleton,
    best_particle: dict[str, torch.Tensor],
    world: TAMPWorld,
    timer: TorchTimer,
    *,
    ik_tol: IKTol,
    step_motion,
):
    """Return the checked segment entries of ``plan_skeleton`` on ``best_particle``'s postures and the plan's
    metrics."""

    with timer.time("curobo_motion_gen_warmup", log_callback=_log.debug):
        step_motion.build_collision_checker()

    self_collision = self_collision_cost(step_motion.kinematics)

    # Each pick's and place's (q_pre, q_post, insert_direction, leave_direction), from step_motion.approach.
    approach = {}

    # The initial state, in the planner's joint order.
    last_js = JointState.from_position(charted(best_particle, "left_q0", world.locked_heading).clone().reshape(1, -1),
                                       joint_names=list(step_motion.kinematics.joint_names))
    if 0 in step_motion.inputs:
        # The first gap may start from measured nonzero rates.
        last_js.velocity = step_motion.initial_velocity()
    held = {}  # {arm: (obj_name, grasp_from_obj)}

    accum_plans: List[dict] = []
    gate_stats: List[dict] = []

    def segment(ground_op, idx, arm, conf, phase, *, disable=None, gripper=None, line=False, direction=None):
        # Plans, checks and records one segment from last_js to conf, the direct path first and cuRobo second.
        nonlocal last_js
        what = f"{ground_op} {phase}"
        step_motion.check_supported_start()
        stance = step_motion.stance
        dt = MOTION_INTERPOLATION_DT
        chart = world.locked_heading  # the chart this stance's segments are planned in

        def checked(path):
            from cutamp.stepping.step_validation import boundary_joins

            stats = _supported_segment_gate(world, path, stance)
            frames = model_frames(world.model, path)
            if not boundary_joins(frames.position[0], frames.velocity[0], last_js.position.reshape(-1),
                                  last_js.velocity.reshape(-1)):
                raise _gate_error("handoff", "Supported trajectory cannot connect to the arriving state and velocity")
            _check_supported_path_geometry(step_motion, world, self_collision, path, dt)
            _check_path_rates(step_motion, path)
            if line:
                palm = hand_poses(world, frames.position, arm, heading=chart)[:, :3, 3]
                check_line(palm, palm[0], hand_poses(world, conf.reshape(1, -1), arm, heading=chart)[0, :3, 3])
            return path, stats

        try:
            solved = None
            source = "curobo"
            with _disabled_world_obstacle(step_motion, disable):
                path = _direct_supported_path(last_js, conf, world.kinematics_jac, world.model, dt, heading=chart,
                                              world=world, stance=stance)
                try:
                    solved = checked(path)
                    source = "direct_supported"
                except RuntimeError as exc:
                    if not hasattr(exc, "check"):
                        raise
                    _log.debug("Direct path for %s rejected: %s", what, exc)
                if solved is None:
                    fallback = step_motion.fallback_planner(obj_to_current_pose, held)
                    with (_line_motion(fallback, arm, direction, frame=world.tool_frame_for_arm(arm)) if line
                          else contextlib.nullcontext()):
                        with timer.time("curobo_planning"):
                            result = _plan_arm_to_conf(
                                fallback, conf, last_js, disable_obstacle=disable, ground_op=what, around=path,
                            )
                    # get_interpolated_plan trims the padding that repeats the last pose to the fixed horizon.
                    path = result.get_interpolated_plan()
                    opposite = "right" if arm == "left" else "left"
                    if opposite not in held:
                        idle = world.model.other_arm(arm)
                        def collides(candidate):
                            q = model_frames(world.model, candidate).position
                            robot, scene = _motion_collisions(step_motion, world, self_collision, q, dt)
                            return (robot | scene).any()

                        swapped, swap = _select_idle_arm_route(path, world.model.joint_names[idle], dt, collides)
                        # cuRobo's own path stays where the idle-arm swap fails a check.
                        try:
                            solved = checked(swapped)
                            source = swap
                        except RuntimeError as exc:
                            if not hasattr(exc, "check"):
                                raise
                            _log.debug("Idle-arm swap for %s rejected: %s", what, exc)
                    if solved is None:
                        solved = checked(path)
            plan, stats = solved
            gate_stats.append(stats)
            accum_plans.append({"dt": dt, "arm": arm, "op_idx": idx, "phase": phase, "gripper": gripper,
                                "motion_source": source, "plan": plan, "heading": chart,
                                "held_objs": _held_obj_poses(world, held, plan)})
        except RuntimeError as e:
            e.args = (f"{what}: {e}",)  # the same error object, so a gate error keeps its `check`
            raise
        frames = model_frames(world.model, plan)
        last_js = JointState.from_position(frames.position[-1:], joint_names=frames.joint_names)
        last_js.velocity = frames.velocity[-1:]

    obj_to_current_pose = {obj.name: world.get_object_pose(obj) for obj in world.movables}

    for idx, ground_op in enumerate(plan_skeleton):
        metadata = ground_op.operator.metadata
        arm = metadata.arm

        if metadata.action_type in ("pick", "place"):
            approach[idx] = step_motion.approach(ground_op, best_particle, ik_tol)
        if metadata.action_type == "step":
            for plan, record in step_motion.step_segments(idx, last_js, obj_to_current_pose, held):
                # The step's frames turned from room coordinates into the heading the planner's FK reads.
                standing = JointState.from_position(from_room(plan.position, step_motion.heading),
                                                    joint_names=plan.joint_names)
                accum_plans.append({"arm": None, "dt": record["dt"], "op_idx": idx, "phase": record["phase"],
                                    "gripper": None, "plan": plan, "heading": ROOM, "step": record,
                                    "held_objs": _held_obj_poses(world, held, standing)})
            step_motion.set_support_stance(step_motion.stance)
            last_js = step_motion.arriving_state(plan)
        elif metadata.is_motion and metadata.action_type is None:
            # A move has no trajectory of its own.
            pass

        elif metadata.action_type == "retract":
            segment(ground_op, idx, arm, charted(best_particle, ground_op.values[-1], world.locked_heading).clone(),
                    "retract")

        elif metadata.action_type == "pick":
            obj_name, grasp_name, q_name = ground_op.values
            obj_from_grasp = grasp_7dof_to_mat4x4(best_particle[grasp_name].clone())
            q_grasp = charted(best_particle, q_name, world.locked_heading).clone()
            q_pre, q_post, insert_direction, leave_direction = approach[idx]

            segment(ground_op, idx, arm, q_pre, "approach")
            segment(ground_op, idx, arm, q_grasp, "insert", disable=obj_name, gripper="close", line=True,
                    direction=insert_direction)
            _attach_object(step_motion, obj_name, last_js, arm, frame=world.tool_frame_for_arm(arm))
            held[arm] = (obj_name, torch.inverse(obj_from_grasp).clone())
            segment(ground_op, idx, arm, q_post, "lift", line=True, direction=leave_direction)

        elif metadata.action_type == "place":
            obj_name, grasp_name, place_name, surface_name, q_name = ground_op.values
            world_from_obj_target = action_4dof_to_mat4x4(best_particle[place_name].clone())
            q_place = charted(best_particle, q_name, world.locked_heading).clone()
            q_pre, q_post, insert_direction, leave_direction = approach[idx]

            # The IK ignores a held object, so its spheres at the pre posture are checked against the static scene here.
            world_from_obj = held_object_pose(
                world, arm, hand_poses(world, q_pre.reshape(1, -1), arm, heading=world.locked_heading)[0], held[arm][1])
            spheres = transform_spheres(world.get_collision_spheres(obj_name), world_from_obj)
            penetration = float(world.collision_fn(spheres[None, None].contiguous()).sum())
            if not penetration <= 0:
                raise RuntimeError(f"{ground_op} approach: the held {obj_name} collides with the statics at the "
                                   f"pre conf ({penetration:.4g})")

            # After the insert the object is detached and moved to its placement before the back-out.
            segment(ground_op, idx, arm, q_pre, "approach")
            segment(ground_op, idx, arm, q_place, "insert", disable=surface_name, gripper="open", line=True,
                    direction=insert_direction)
            obj_to_current_pose[obj_name] = world_from_obj_target
            del held[arm]
            _detach_object(step_motion, obj_name, arm)
            step_motion.scene_collision_checker.update_obstacle_pose(
                name=obj_name, w_obj_pose=Pose.from_matrix(world_from_obj_target),
            )
            segment(ground_op, idx, arm, q_post, "back_out", disable=obj_name, line=True, direction=leave_direction)

        else:
            raise NotImplementedError(f"Unsupported operator {ground_op.operator.name}")

        _log.info(f"{idx + 1}. {ground_op.name}")

    metrics = {"plan_duration_s": sum((e["plan"].position.shape[-2] - 1) * e["dt"] for e in accum_plans)}
    if gate_stats:
        metrics["traj_com_min_margin"] = min(g["com_min_margin"] for g in gate_stats)
        metrics["traj_zmp_min_margin"] = min(g["zmp_min_margin"] for g in gate_stats)
    return accum_plans, metrics


def play_curobo_motion(world: TAMPWorld, accum_plans: list, visualizer: Visualizer) -> None:
    """Publish the selected trajectory and its original scene on the curobo timeline."""
    if type(visualizer) is Visualizer or not accum_plans:
        return
    visualizer.set_time_seconds("curobo", 0.0)
    rr_robot = visualizer.robot
    grippers = {"left": "open", "right": "open"}  # the viewer's robot's own hand shapes
    rr_robot.set_grippers(**grippers)
    visualizer.set_joint_positions(to_room(model_frames(world.model, accum_plans[0]["plan"]).position[0],
                                           accum_plans[0]["heading"]))
    for obj in world.movables:
        visualizer.log_mat4x4(f"world/{obj.name}", world.get_object_pose(obj))

    def _set_gripper(arm_name, closed):
        grippers[arm_name] = "closed" if closed else "open"
        rr_robot.set_grippers(left=grippers["left"], right=grippers["right"])

    cur_t = 0.0
    for entry in accum_plans:
        plan = entry["plan"]
        dt, traj_arm, held_objs = entry["dt"], entry["arm"], entry["held_objs"]
        # The viewer's robot has no heading joint, so each frame is shown in room coordinates.
        pos = to_room(model_frames(world.model, plan).position, entry["heading"])

        if traj_arm in ("left", "right"):
            _set_gripper(traj_arm, traj_arm in held_objs)

        mat4x4s = {f"world/{obj_name}": poses for obj_name, poses in held_objs.values()}
        visualizer.log_joint_trajectory_with_mat4x4s(
            traj=pos, mat4x4s=mat4x4s, timeline="curobo", start_time=cur_t, dt=dt, head=entry["head"],
        )
        cur_t += (pos.shape[0] - 1) * dt


def _gate_error(check: str, message: str) -> RuntimeError:
    """Return a trajectory rejection ``RuntimeError`` whose ``check`` names the failed check."""
    error = RuntimeError(message)
    error.check = check
    return error


def _check_torques(world: TAMPWorld, plan_js: JointState) -> None:
    """Raise a gate error naming the joint unless every frame of ``plan_js`` keeps every joint's torque, with the
    floor's push, within its effort."""
    torques = world.segment_torques
    tau = torques(plan_js, heading=world.locked_heading).abs()
    if bool((tau <= torques.effort).all()):
        return
    excess = (tau - torques.effort).nan_to_num(nan=math.inf).amax(0)  # [dof]
    j = int(excess.argmax())
    raise _gate_error(f"torque {world.model.joint_names[j]}",
                      f"trajectory torque passes {world.model.joint_names[j]}'s "
                      f"{torques.effort[j].item():.1f} N m effort by {excess[j].item():.2f} N m")


def _check_velocity(world: TAMPWorld, js: JointState) -> None:
    """Raise a gate error naming the joint unless every actuated joint of ``js`` keeps its speed within cuRobo's
    limit."""
    torques, names = world.segment_torques, list(world.model.joint_names)
    act = torques.limbs
    peak = (js.velocity[:, act].abs() / torques.velocity[act]).amax(0).nan_to_num(nan=math.inf)
    k = int(peak.argmax())
    s_v, j = float(peak[k]), int(act[k])
    if not s_v <= 1.0:
        raise _gate_error(f"velocity {names[j]}", f"trajectory velocity passes {names[j]}'s "
                          f"{float(torques.velocity[j]):.2f} rad/s limit by {100 * (s_v - 1):.1f}%")


def _soles_on_stance(world, frames, stance) -> bool:
    """Whether both soles stay on ``stance`` within the planted-soles tolerance at every frame of ``frames``."""
    from cutamp.optimization.ik.projection import stance_sole_errors
    from cutamp.optimization.objective.balance import fk_state

    soles = sole_matrices(fk_state(world, frames.position, heading=world.locked_heading).tool_poses,
                          world.model.sole_frames, -1)
    return bool(soles_planted(*stance_sole_errors(soles, stance.reshape(2, 3))).all())


def _supported_segment_gate(world, plan, stance):
    """Return a segment's least CoM and ZMP margins (m) if it passes the balance gate, else raise a gate error naming
    the check."""
    from cutamp.optimization.objective.balance import functional_margins

    frames = model_frames(world.model, plan)
    if not _soles_on_stance(world, frames, stance):
        raise _gate_error("soles", "Supported motion leaves the achieved stance")
    com, zmp = (float(m.min()) for m in functional_margins(world, frames, stance, heading=world.locked_heading))
    if not com >= 0:
        raise _gate_error("com", "Supported motion's CoM leaves the functional stability region")
    if not zmp >= 0:
        raise _gate_error("zmp", "Supported motion's ZMP leaves the functional stability region")
    _check_torques(world, plan)
    _check_velocity(world, frames)
    return {"com_min_margin": com, "zmp_min_margin": zmp}
