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

"""Motion-plan solver for cuTAMP under cuRobo's single MotionPlanner: the stability-aware trajectory optimization of
the paper's §III-E b.

Supported motions, on either robot, connect full-body endpoint configurations. The balance gate checks each segment:
  - Each arm segment first tries a direct, planted motion between the approved configurations. Where that fails a
    check, cuRobo plans it, routing around obstacles with both arms in collision checking.
  - Pick and place: three segments. An approach, everything enabled, to the
    pre conf; a straight insert to the gate-approved particle conf with the grasp object or the placement surface
    disabled; and a straight leave, a pick's lift or a place's back-out (the released object disabled), to the post
    conf. The pre and post confs and each straight segment's direction come from
    ``PredictedSteppedMotion.approach``; the straight segments hold the hand on their line (``_line_motion``) and FK
    checks it (``check_line``). By default the lines run along the grasp's axis, and a non-vertical approach
    (``approach.is_vertical``) lifts straight up after a pick and comes in from above to a place; a pre or post pose
    the scene blocks is moved clear, and its segment runs along the line that gives.
  - Retract plans to the particle's retract conf, with no obstacle disabled.

Each plan entry carries its op index, its phase and its gripper event (``solve_curobo``'s ``segment``).

Particles and the planner share one joint order, ``world.model.joint_names``
(``cutamp.robots.curobo._check_joint_order``); every planner trajectory also carries the joints the planner locks (the
head, the fingers).
"""

import contextlib
import logging
import math
from typing import List, Optional

import roma
import torch

from curobo._src.cost.cost_self_collision import SelfCollisionCost
from curobo._src.cost.cost_self_collision_cfg import SelfCollisionCostCfg
from curobo.motion_planner import MotionPlanner
from curobo.scene import Mesh, Obstacle
from curobo.sphere_fit import SphereFitType
from curobo.types import JointState, Pose

from cutamp.optimization.objective.balance import hand_poses, soles_planted
from cutamp.motion.approach import LINE_BACKTRACK, LINE_END_TOL, LINE_TOL
from cutamp.optimization.objective.judging import IKTol
from cutamp.robots import get_motion_planner
from cutamp.robots.curobo import joint_state, strip_heading
from cutamp.robots.model import HEADING_JOINT
from cutamp.stepping.chart import ROOM, charted, from_room, to_room
from cutamp.problem.tamp_world import TAMPWorld
from cutamp.utils.common import (
    action_4dof_to_mat4x4,
    get_world_cfg,
    grasp_7dof_to_mat4x4,
    sole_matrices,
    transform_spheres,
)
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
):
    """Plan a collision-free trajectory whose TERMINAL is the COM-safe particle
    conf ``conf`` (``[n]``, in the planner's joint order), via ``plan_cspace`` — so the executed
    arrival equals the hard-COM-checked conf instead of a free Cartesian
    redundancy solution. Pick, place and retract all plan here. ``disable_obstacle`` (if
    given, else None) is temporarily removed from the world during planning, so terminal
    gripper-block / held-block-surface contact isn't rejected. Returns the
    cuRobo result; raises ``RuntimeError`` if it fails.

    One call: plan_cspace makes up to 20 attempts (cuRobo's default; all but the first graph-seeded, each with one
    finetune pass; an attempt whose RRT finds no path is the last: ``_curobo_internals.skip_pathless_rrt``). Calling
    it again with the same start and goal returns the same trajectory (measured on a cuRobo fork that made 5 attempts a
    call: on blocks, 54 of 54 repeats bit-identical, none succeeded).
    """
    target_js = JointState.from_position(conf.reshape(1, -1), joint_names=list(planner.kinematics.joint_names))
    # _disabled_world_obstacle no-ops on name=None. cuRobo's trajopt differentiates its cost with autograd and never
    # turns grad on itself; the stepped preview calls this under no_grad (step_preview.plan_predicted_step_motion).
    with _disabled_world_obstacle(planner, disable_obstacle), torch.enable_grad():
        result = planner.plan_cspace(target_js, last_js, max_attempts=20)
    # cuRobo's success: converged and feasible over the optimized and the interpolated trajectory (timeopt off, as
    # get_motion_planner sets it); torque is left to the balance gate. Trust it alone: ``cspace_error`` is never set,
    # and the last waypoint is pinned to the goal, so neither shows a mid-path violation.
    if result is None or not result.success.any():
        raise RuntimeError(f"cspace-anchored plan failed for {ground_op}")
    return result


@contextlib.contextmanager
def _disabled_world_obstacle(planner, name):
    """Temporarily disable a named obstacle in the planner's scene collision.

    Used for pick (disable the block being grasped so gripper-block contact at
    the grasp pose isn't rejected) and place (disable the surface being placed
    on so the held block can sit on it). Re-enables on exit even if the body
    raises.
    """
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
    """Hold ``arm``'s hand on a straight line in the ``plan_cspace`` calls inside the block.

    The hand's ``ToolPoseCriteria`` row, that of its tool frame ``frame``, becomes ``linear_motion(axis="x")``: at every waypoint, the palm's offset
    from the line through the goal conf's palm along the goal palm's +x (the approach; cuRobo's GOAL error frame),
    and the hand's rotation from the goal's. Given ``world_direction`` ``[3]``, the line runs along that world
    direction instead (``linear_motion(direction=...)``, the WORLD error frame), and only its axis matters. The line
    is a soft cost; the soles keep their rows. On exit, even if the block raises, the row is
    ``get_motion_planner``'s terminal-only hand tracking again, ``track_position_and_orientation`` at non-terminal
    scale 0. cuRobo copies the rows in place, so the captured CUDA graphs see both changes."""
    from curobo.types import ToolPoseCriteria

    device_cfg = planner.device_cfg
    line = (ToolPoseCriteria.linear_motion(axis="x", device_cfg=device_cfg) if world_direction is None
            else ToolPoseCriteria.linear_motion(direction=world_direction, device_cfg=device_cfg))
    planner.update_tool_pose_criteria({frame: line})
    try:
        yield
    finally:
        planner.update_tool_pose_criteria({
            frame: ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=0.0, device_cfg=device_cfg)})


def check_line(palm: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> None:
    """Raise a gate error (``check`` "line") naming the worst frame unless the palm positions ``palm`` ``[T, 3]`` of a straight
    segment follow the line from ``start`` to ``end`` (``[3]`` each): every frame within ``LINE_TOL`` of the line,
    its progress along the line never dropping by more than ``LINE_BACKTRACK`` (so the palm neither backs up nor
    overshoots the end and comes back), and the last frame within ``LINE_END_TOL`` of ``end``. A NaN fails."""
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


# attached_object_{left,right} extra_link names from the robot's YAML (t1_29dof.yml, t2_31dof.yml). Each has its
# robot model builder's HELD_OBJECT_SPHERES sphere slots (builders/robot_model), which _attach_object fills.
_ATTACH_LINK_FOR_ARM = {
    "left": "attached_object_left",
    "right": "attached_object_right",
}


def _last_timestep_js(plan: JointState, planner) -> JointState:
    """The next segment's ``current_state``: a ``[1, n]`` JointState at rest at ``plan``'s last frame, in the planner's
    joint order (the locked joints every planner trajectory carries dropped)."""
    pos = plan.position.reshape(-1, plan.position.shape[-1])  # one trajectory: any leading dims are 1
    js = JointState.from_position(pos[-1:], joint_names=list(plan.joint_names))
    return js.reorder(list(planner.kinematics.joint_names))


def held_fit_obstacle(obstacle: Obstacle) -> Obstacle:
    """The obstacle whose posed trimesh ``_attach_object`` fits a held object's spheres to: a Mesh's convex hull, as a
    Mesh with the world-frame vertices of its posed trimesh and the identity pose, so the fit's centres stay in the
    world frame; any other obstacle as it is (the scene's)."""
    if not isinstance(obstacle, Mesh):
        return obstacle
    hull = obstacle.get_trimesh_mesh(transform_with_pose=True).convex_hull
    return Mesh(name=obstacle.name, vertices=hull.vertices, faces=hull.faces, pose=[0, 0, 0, 1, 0, 0, 0])


def _attach_object(planner, obj_name: str, last_js: JointState, arm: str, *, frame: str):
    """Attach a scene obstacle to ``arm``'s attach link via cuRobo's attach. ``frame``: the arm's tool frame, the
    attach link's parent.

    ``attach`` fits spheres for the obstacle, mounts them on the
    attach link (which has reserved sphere slots in the robot's YAML), and
    disables the obstacle by name in the world collision checker so it isn't
    double-counted; ``_detach_object`` undoes both. The held block then
    travels with the robot in subsequent plans and keeps collision against the
    rest of the world (table, other blocks).

    cuRobo fits the spheres to the mesh posed in WORLD frame but writes those
    centers unchanged as link-local offsets, so FK would put the held block
    ~0.5 m off the hand. We rewrite them as ``inv(world_from_link) @ p`` at
    the attach conf. (cuRobo's ``world_objects_pose_offset`` doesn't fix it:
    it resolves the link as ``tool_frames[0]``, the left hand, for both arms.)

    ``VOXEL`` (interior-voxel grid with inscribed radii) gives a tight,
    cube-shaped sphere set for the small block geometry — much less prone
    to over-extending into the wrist links than ``MORPHIT``'s optimization
    output. It fits as many spheres as the link has slots: the robot model builder's
    ``HELD_OBJECT_SPHERES``, 6, enough coverage for a 5 cm cube.

    A held Mesh is fit on its convex hull (``held_fit_obstacle``), the conservative shape for a held object. VOXEL's
    spheres are inscribed in the mesh, and a thin wall holds none of use: cup's 4 mm wall holds none over 2 mm, so
    without the hull its fit falls back to 2 mm surface spheres. cuRobo takes the hull itself only when the mesh fills
    under 0.1 of its bbox (the cup: 0.257).
    """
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
    # The attach link is a FIXED identity child of the arm's tool frame
    # (t1_29dof.yml, t2_31dof.yml), so the tool-frame pose is the link pose.
    world_from_link = planner.kinematics.compute_kinematics(last_js).tool_poses.get_link_pose(frame)
    idx = idx[kp.link_spheres[0, idx, 3] > 0]  # fitted spheres, not the radius -100 padding
    kp.link_spheres[0, idx, :3] = world_from_link.inverse().transform_points(kp.link_spheres[0, idx, :3]).view(-1, 3)


def _detach_object(planner, obj_name: str, arm: str):
    """Detach ``obj_name`` from ``arm``'s attach link and re-enable it as a
    world obstacle.

    cuRobo's own re-enable breaks with two held blocks: it re-enables the most
    recent attach's obstacles, which can be the other arm's block, and after
    one detach its env count is 0, so a named re-enable then does nothing.
    Naming ``obj_name`` stops the stale re-enable; we enable it ourselves.
    """
    planner.attachment_manager.detach(link_name=_ATTACH_LINK_FOR_ARM[arm], enable_obstacle_names=[obj_name])
    planner.scene_collision_checker.enable_obstacle(name=obj_name, enable=True)


def _held_obj_poses(world: TAMPWorld, planner, held: dict, plan: JointState) -> dict:
    """``{arm: (obj_name, world_from_obj per timestep)}`` along ``plan`` for every arm in ``held``.

    ``held`` maps an arm to ``(obj_name, grasp_from_obj)``. The body joints (the legs and the Waist) are free during
    single-arm planning, so an inactive arm's held block still moves through the world with the body; visualization
    needs poses for both arms. ``plan`` is a planner trajectory, put in the model's joint order (``_model_frames``)
    for FK through ``planner.kinematics``.
    """
    out = {}
    for arm in ("left", "right"):
        if arm not in held:
            continue
        obj_name, grasp_tf = held[arm]
        js = JointState.from_position(_model_frames(world, plan).position.to(grasp_tf.device))
        kin_state = planner.kinematics.compute_kinematics(js)
        tool_frame = world.tool_frame_for_arm(arm)
        world_from_ee = kin_state.tool_poses.get_link_pose(tool_frame, make_contiguous=True).get_matrix()
        out[arm] = (obj_name, world_from_ee @ torch.inverse(world.tool_from_ee[tool_frame]) @ grasp_tf)
    return out


def build_motion_planner(world: TAMPWorld, *, initial_soles, robot_cfg=None) -> MotionPlanner:
    """Build the trajopt planner on ``world.model``, colliding with the world's Scene with the movables included
    (so attached objects are part of the collision world during planning).

    No ``planner.warmup()``: the first ``plan_cspace`` captures its CUDA graphs
    instead (~1 s); every later segment has the same shape and replays. The RRT
    captures its own on its first
    graph-seeded attempts: ~0.9 s, plus ~20 s the first time a machine compiles
    its kernels, which Warp caches on disk. ``initial_soles`` (``[2, 3]``) is the stance its balance cost starts on.
    """
    return get_motion_planner(
        world.model,
        get_world_cfg(world.env, include_movables=True),
        device_cfg=world.device_cfg,
        initial_soles=initial_soles,
        heading=world.locked_heading,
        robot_cfg=robot_cfg,
    )


def _arm_columns(plan, names):
    return [plan.joint_names.index(name) for name in names]


def _quintic_segment(q0, q1, v0, v1, a0, a1, count, dt):
    """Minimum integrated squared jerk with the given endpoint positions, velocities and accelerations."""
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
    """Return a candidate preserving every other joint of the cuRobo path and both arm boundary states."""
    cols = _arm_columns(plan, names)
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
    """Prefer the direct arm return. In an obstruction, retain only the needed part of cuRobo's detour."""
    direct = _smooth_arm_segment(path, names, dt)
    if not collides(direct):
        return direct, "curobo_nominal_arm"
    cols = _arm_columns(path, names)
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


def _room_plan(world: TAMPWorld, plan: JointState, heading: float, first) -> JointState:
    """``plan`` (an arm segment, its frames in the chart of ``heading``) in room coordinates, as the joined trajectory
    leaves the planner: the base's six joints converted, positions, velocities and accelerations
    (:func:`cutamp.stepping.chart.to_room`). ``first`` is the room frame the segment before ended on (``[n]``, the
    model's order) where this one starts exactly there, else None: a frame two segments share is converted once, so
    they still join to the bit. At heading 0 the plan is returned as it is. The converted plan has no jerk (the gate
    has read it, in the chart; nothing after does), and the heading joint, where the plan carries it among the joints
    its planner locked, is 0.

    Room coordinates have a blind spot where the trunk's roll nears 90 degrees (a deep bow on a stance that faces
    sideways in the world): each frame is still the right pose, but its pitch and yaw can jump by up to a full turn
    from one frame to the next and their rates are large there (``plan_processor.raw_motion_plan`` says so to the
    plan's readers)."""
    if heading == ROOM:
        return plan
    dof = plan.position.shape[-1]
    cols = [list(plan.joint_names).index(j) for j in world.model.joint_names]
    q, v, a = (x.reshape(-1, dof).clone() for x in (plan.position, plan.velocity, plan.acceleration))
    q[:, cols], v[:, cols], a[:, cols] = to_room(q[:, cols], heading, v[:, cols], a[:, cols])
    if first is not None:
        q[0, cols] = first
    if HEADING_JOINT in plan.joint_names:
        q[:, list(plan.joint_names).index(HEADING_JOINT)] = ROOM
    shape = plan.position.shape  # cuRobo's trajectories have a leading 1
    return JointState(position=q.reshape(shape), velocity=v.reshape(shape), acceleration=a.reshape(shape),
                      joint_names=list(plan.joint_names))


def _direct_supported_path(start, target, kin, model, dt, *, heading, world=None, stance=None):
    """Try a direct joint-space motion between the exact endpoint states: a minimum-jerk curve whose legs and trunk
    are corrected, by a few damped Gauss-Newton steps, to keep both soles on their goals and the mass centre on the
    straight line between its places at the two ends (:func:`_direct_curve`). The two states are in the chart of
    ``heading`` (a number), and so is the path.

    Its duration is the speed-limit one: unit peak joint speed and, from rest, every joint inside ``kin``'s jerk
    limit, at least 0.5 s, rounded up to the frame grid. Given
    ``world`` and the segment's ``stance``, it is the larger of that and the least duration at which every frame's ZMP
    is inside the functional stability region at its hip height, in closed form from the speed-limit path's frames
    (``balance.least_balanced_time_scale``), rounded up to the frame grid: the same curve, corrected the same way,
    sampled on more frames. A path already inside comes out unchanged; one whose mass centre leaves the region is not
    stretched, since no duration helps. The balance gate still checks the path, and a path it fails goes to cuRobo."""
    from cutamp.optimization.objective.balance import least_balanced_time_scale

    q0 = start.position.reshape(-1)
    # Unit peak joint speed for the proposal, and each joint's jerk limit: a rest-to-rest minimum-jerk curve over d rad
    # in T s peaks at 60 d / T^3 at its two ends. Without it a joint moving 0.21 to 0.29 rad in the 0.5 s is 2 to
    # 13 % over, on 8 of the short moves of four T2 floor plans. The trajectory gate uses the actual
    # per-joint limits and dynamics.
    move = (target - q0).abs()
    jerk_time = float((60 * move / strip_heading(kin, kin.get_joint_limits().jerk[1].reshape(-1)).to(move)).pow(1 / 3).max())
    count = 1 + math.ceil(max(0.5, 1.875 * float(move.max()), jerk_time) / dt)
    path = _direct_curve(start, target, kin, model, dt, count, heading)
    if world is None:
        return path
    scale = least_balanced_time_scale(world, _model_frames(world, path), stance, heading=heading)
    if not 1.0 < scale < math.inf:
        return path
    return _direct_curve(start, target, kin, model, dt, 1 + math.ceil(scale * (count - 1)), heading)


def _direct_curve(start, target, kin, model, dt, count, heading):
    """The direct path from ``start`` to ``target`` on ``count`` frames ``dt`` apart: a minimum-jerk joint curve whose
    leg joints and the trunk's six base joints are corrected, by a few damped Gauss-Newton steps, to keep both soles
    on their goals and, in the freedom the soles leave, the mass centre (x, y) on the straight line between its places
    at the two ends, at the rest-to-rest minimum-jerk share of the way that the soles' goals use. Both hands' joints
    stay on the curve (the hands move with the trunk). The mass centre gives way where a joint limit stops it and
    inside the taper at each end.

    The joint curve alone carries the mass centre between two balanced postures on a curved route, which left the
    functional stability region or brought the ZMP outside it on 9 of the 93 direct paths of the T2's floor sweep; on
    the line all 9 passed and none of the others was lost. The region is convex, so a line between two
    points inside it stays inside, no nearer a side than the nearer end; and where the mass centre moves along a line
    its acceleration, and so the cart-table ZMP (Kajita et al., ICRA 2003), lies on that line too. The planted soles
    use up the legs' twelve joints, so the mass centre needs the trunk's: the legs alone also left the soles 4 to
    256 mm off the stance on the bows to the floor, where no leg posture inside the joint limits follows the trunk's
    joint-space line.

    This is not the planner's IK projection: the soles come first here and the mass centre has a place to be, not a
    region to stay in. The steps keep the corrected joints inside ``kin``'s joint limits, so a leg joint on its limit
    at an endpoint stays on it rather than being pushed past. ``kin`` is a kinematics that also gives Jacobians and
    the mass centre (``world.kinematics_jac``), with the planner's joint limits."""
    from cutamp.optimization.ik.projection import _sole_residual_and_jacobian

    q0 = start.position.reshape(-1)
    v0 = torch.zeros_like(q0) if start.velocity is None else start.velocity.reshape(-1)
    a0 = torch.zeros_like(q0) if start.acceleration is None else start.acceleration.reshape(-1)
    zero = torch.zeros_like(q0)
    q, v, a, jerk = _quintic_segment(q0, target, v0, zero, a0, zero, count, dt)
    sole_idx = tuple(list(kin.tool_frames).index(frame) for frame in model.sole_frames)

    def fk(curve):
        return kin.compute_kinematics(joint_state(kin, curve.contiguous(), heading, locked=None))

    # Each sole's goal along the motion: from its pose at the start to its pose at the end.
    poses = fk(q).tool_poses
    sole = sole_matrices(poses, model.sole_frames, count)  # [count, 2, 4, 4]
    first, last = sole[:1], sole[-1:]
    t = torch.linspace(0, 1, count, device=q.device, dtype=q.dtype)[:, None]
    s = (t.pow(3) * (10 - 15 * t + 6 * t.square()))[:, :, None]
    goals = first.repeat(count, 1, 1, 1)
    goals[..., :3, 3] = torch.lerp(first[..., :3, 3], last[..., :3, 3], s)
    turn = roma.rotmat_to_rotvec(first[..., :3, :3].mT @ last[..., :3, :3])
    goals[..., :3, :3] = first[..., :3, :3] @ roma.rotvec_to_rotmat(turn * s)
    joints = range(len(model.joint_names))
    cols = torch.tensor(list(joints[model.legs]) + list(joints[model.base]), device=q.device)
    lower, upper = strip_heading(kin, kin.get_joint_limits().position)[:, cols].to(q)
    identity = torch.eye(len(cols), dtype=torch.float64, device=q.device)
    every = torch.ones_like(q)

    def soles_and_centre(curve):
        """The soles' residual (goal minus current) and Jacobian, and the mass centre (x, y) with its Jacobian, read
        as the posture IK reads it: by autograd through the kinematics (``projection.gn_project_balanced``)."""
        q_g = curve.detach().requires_grad_(True)
        with torch.enable_grad():
            state = fk(q_g)
            com = state.robot_com[..., :2].reshape(count, 2)
            # Clone: cuRobo's backward writes into a reused buffer.
            jx = torch.autograd.grad(com[:, 0].sum(), q_g, retain_graph=True)[0].clone()
            jy = torch.autograd.grad(com[:, 1].sum(), q_g)[0].clone()
        with torch.no_grad():
            residual, jac = _sole_residual_and_jacobian(state, sole_idx, goals, every)
        return residual, jac[:, :, cols].double(), com.detach(), torch.stack([jx, jy], dim=1)[:, :, cols].double()

    curve = q.clone()
    line = None
    steps = 5  # three sufficed on the T2's floor reaches, bows 284 mm off their soles among them
    for step in range(steps):
        residual, J, com, Jc = soles_and_centre(curve)
        if line is None:  # the curve's ends are the given states
            line = torch.lerp(com[:1], com[-1:], s[:, :, 0])
        off = (line - com).double().unsqueeze(-1)
        if residual.abs().max() < 0.0001 and off.abs().max() < 0.0001:
            break
        inv = torch.linalg.inv(J.mT @ J + 0.00005 * identity)
        delta = inv @ J.mT @ residual.double().unsqueeze(-1)
        # Then the mass centre, inside the soles' null space ``free``, on every step but the last. The mass centre's
        # step may ask a joint past its limit; the clamp below cuts that joint's share of a step whose other shares
        # assumed it, and the soles pay (the T1's ankle pitch is on its limit at home: an arm reach left its soles
        # 0.13 mm off). The last step is the soles' alone, so they have the last word. Keeping a joint on its limit
        # out of the mass centre's step instead holds the soles too, but a joint that reaches its limit on the way
        # then drops out from one frame to the next: on two bows of the T2's floor sweep that kink took the knee to
        # 1.7 and 1.9 times its jerk limit.
        if step < steps - 1:
            free = identity - inv @ J.mT @ J
            A = Jc @ free
            delta = delta + free @ A.mT @ torch.linalg.solve(A @ A.mT + 1e-8 * identity[:2, :2], off - Jc @ delta)
        # Each step is projected onto the limits; the next one re-linearizes there. Holding a joint on its limit out of
        # the soles' solve instead lets the leg's other joints take up the whole sole error, but near a straight knee
        # they do it fast: on the T2's floor inserts that broke the acceleration or jerk limit on 10 of the 11 that
        # keep them without the limits.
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
    """Self-collision of each configuration of ``q`` and swept scene collision of the trajectory at step ``dt``, with
    its actual attachments."""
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
    """Check the limits and collisions again on the emitted path."""
    q = _model_frames(world, plan).position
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
    cols = _arm_columns(plan, limits.joint_names)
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
    """Run trajopt across the plan skeleton, producing a list of trajectories.

    ``step_motion`` (a ``PredictedSteppedMotion``) gives the planner (``get_planner``). ``ik_tol``: the tolerances the
    run's checker holds every IK conf to, which the pre and post confs of the picks and places meet too
    (``step_motion.approach``).

    Each stance's arm segments are planned and checked in that stance's chart (``step_motion.heading``, which
    ``world``'s kinematics lock; the particle's postures are read into it, :func:`cutamp.stepping.chart.charted`,
    from the chart the loop left each in, the same to rounding); the steps between are the
    step model's, in room coordinates. The trajectories returned are all in room coordinates (:func:`_room_plan`).
    """

    with timer.time("curobo_motion_gen_warmup", log_callback=_log.debug):
        planner = step_motion.get_planner()

    self_collision = SelfCollisionCost(SelfCollisionCostCfg(
        weight=world.device_cfg.to_device([1.0]), device_cfg=world.device_cfg,
        self_collision_kin_config=planner.kinematics.get_self_collision_config(),
    ))

    # Each pick's and place's (q_pre, q_post, insert_direction, leave_direction), from step_motion.approach.
    approach = {}

    # The initial state: particles are in the planner's joint order (the module docstring).
    last_js = JointState.from_position(charted(world.model, best_particle, "left_q0", world.locked_heading).clone().reshape(1, -1),
                                       joint_names=list(planner.kinematics.joint_names))
    if 0 in step_motion.inputs:
        # The first gap may start from measured nonzero rates.
        last_js.velocity = step_motion.initial_velocity()
    held = {}  # {arm: (obj_name, grasp_from_obj)}

    accum_plans: List[dict] = []
    gate_stats: List[dict] = []
    room_last = None  # the last frame of the segment before, in room coordinates ([n], the model's order)

    def segment(ground_op, idx, arm, conf, phase, *, disable=None, gripper=None, line=False, direction=None):
        # One segment of ground_op (index idx) from last_js to conf (_plan_arm_to_conf, disabling the obstacle
        # `disable`), through the real robot's balance check (_supported_segment_gate): the soles on the stance, every
        # frame's CoM and ZMP inside the functional stability region, every torque and speed within its limit. A direct
        # path that fails a check goes to cuRobo; cuRobo's path failing one fails the candidate. The entry names its
        # op, its phase ("approach", "insert", "lift", "back_out" or "retract") and the gripper event at its
        # end ("close" after a pick's insert, "open" after a place's, else None). A straight segment (`line`) plans
        # under _line_motion, along the goal palm's +x or the world `direction`, and FK of its frames checks the palm's
        # line (check_line) from where it starts to the conf's palm. A failure names the op and the phase.
        nonlocal last_js, room_last
        what = f"{ground_op} {phase}"
        step_motion.check_supported_start()
        stance = step_motion.stance
        dt = step_motion.direct_dt
        chart = world.locked_heading  # the chart this stance's segments are planned in: its kinematics' locked heading

        def checked(path):
            from cutamp.stepping.step_validation import boundary_errors, compatible_boundary

            stats = _supported_segment_gate(world, path, stance)
            start = _model_frames(world, path)
            if not compatible_boundary(boundary_errors(start.position[0], start.velocity[0],
                        last_js.position.reshape(-1), last_js.velocity.reshape(-1))).all():
                raise _gate_error("handoff", "Supported trajectory cannot connect to the arriving state and velocity")
            _check_supported_path_geometry(planner, world, self_collision, path, dt)
            _check_path_rates(planner, path)
            if line:
                palm = hand_poses(world, _model_frames(world, path).position, arm, heading=chart)[:, :3, 3]
                check_line(palm, palm[0], hand_poses(world, conf.reshape(1, -1), arm, heading=chart)[0, :3, 3])
            return path, stats

        try:
            solved = None
            source = "curobo"
            with _disabled_world_obstacle(planner, disable):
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
                                fallback, conf, last_js, disable_obstacle=disable, ground_op=what,
                            )
                    # get_interpolated_plan trims the padding that repeats the last pose to the fixed horizon.
                    path = result.get_interpolated_plan()
                    opposite = "right" if arm == "left" else "left"
                    if opposite not in held:
                        idle = getattr(world.model, opposite + "_arm")
                        def collides(candidate):
                            q = _model_frames(world, candidate).position
                            robot, scene = _motion_collisions(planner, world, self_collision, q, dt)
                            return (robot | scene).any()

                        swapped, swap = _select_idle_arm_route(path, world.model.joint_names[idle], dt, collides)
                        # cuRobo's own arm motion stays where the swap fails any check (balance, torque, speed, a
                        # limit, a collision); it is then checked in full itself.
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
            entry = {"dt": dt, "arm": arm, "op_idx": idx, "phase": phase, "gripper": gripper,
                     "motion_source": source}
            gate_stats.append(stats)
            joins = room_last is not None and torch.equal(_model_frames(world, plan).position[0],
                                                          last_js.position.reshape(-1))
            entry.update(plan=_room_plan(world, plan, chart, room_last if joins else None),
                         held_objs=_held_obj_poses(world, planner, held, plan))
            accum_plans.append(entry)
            room_last = _model_frames(world, entry["plan"]).position[-1]
        except RuntimeError as e:
            e.args = (f"{what}: {e}",)  # the same error object, so a gate error keeps its `check`
            raise
        last_js = _last_timestep_js(plan, planner)
        last_js.velocity = _model_frames(world, plan).velocity[-1:].clone()

    obj_to_current_pose = {obj.name: world.get_object_pose(obj) for obj in world.movables}

    for idx, ground_op in enumerate(plan_skeleton):
        metadata = ground_op.operator.metadata
        arm = metadata.arm

        # Both arms stay in the collision checks, except against the obstacle a pick or place segment disables for
        # the whole robot (the grasped block, or the support surface; _plan_arm_to_conf).
        if metadata.action_type in ("pick", "place"):
            approach[idx] = step_motion.approach(ground_op, best_particle, ik_tol)
        if metadata.action_type == "step":
            for plan, record in step_motion.step_segments(idx, last_js, obj_to_current_pose, held):
                # The step's frames are in room coordinates; the planner's FK reads the heading it stands in now.
                standing = JointState.from_position(from_room(plan.position, step_motion.heading),
                                                    joint_names=plan.joint_names)
                accum_plans.append({"arm": None, "dt": record["dt"], "op_idx": idx, "phase": record["phase"],
                                    "gripper": None, "plan": plan, "step": record,
                                    "held_objs": _held_obj_poses(world, planner, held, standing)})
            planner.set_support_stance(step_motion.stance)
            last_js, room_last = step_motion.arriving_state(plan), plan.position[-1]
        elif metadata.is_motion and metadata.action_type is None:
            # MoveFree / MoveHolding — no trajectory; pick/place chain
            # from the previous trajectory's terminal state via last_js.
            pass

        elif metadata.action_type == "retract":
            segment(ground_op, idx, arm, charted(world.model, best_particle, ground_op.values[-1], world.locked_heading).clone(),
                    "retract")

        elif metadata.action_type == "pick":
            obj_name, grasp_name, q_name = ground_op.values
            obj_from_grasp = grasp_7dof_to_mat4x4(best_particle[grasp_name].clone())
            q_grasp = charted(world.model, best_particle, q_name, world.locked_heading).clone()
            q_pre, q_post, insert_direction, leave_direction = approach[idx]

            # The insert ends at the COM-safe particle conf, an exact IK solution for the grasp pose, with the
            # target block disabled so gripper-block contact at the grasp isn't rejected; gripper-table and
            # gripper-other-block collision stay enforced. The block attaches AT the grasp conf, tracked from
            # there by inverse(obj_from_grasp).
            segment(ground_op, idx, arm, q_pre, "approach")
            segment(ground_op, idx, arm, q_grasp, "insert", disable=obj_name, gripper="close", line=True,
                    direction=insert_direction)
            _attach_object(planner, obj_name, last_js, arm, frame=world.tool_frame_for_arm(arm))
            held[arm] = (obj_name, torch.inverse(obj_from_grasp).clone())
            segment(ground_op, idx, arm, q_post, "lift", line=True, direction=leave_direction)

        elif metadata.action_type == "place":
            obj_name, grasp_name, place_name, surface_name, q_name = ground_op.values
            world_from_obj_target = action_4dof_to_mat4x4(best_particle[place_name].clone())
            q_place = charted(world.model, best_particle, q_name, world.locked_heading).clone()
            q_pre, q_post, insert_direction, leave_direction = approach[idx]

            # GN cannot see a held object (projection.collision_penetration), so the held block's spheres at the
            # pre conf are checked against the statics here.
            frame = world.tool_frame_for_arm(arm)
            world_from_obj = (hand_poses(world, q_pre.reshape(1, -1), arm, heading=world.locked_heading)[0]
                              @ torch.inverse(world.tool_from_ee[frame]) @ held[arm][1])
            spheres = transform_spheres(world.get_collision_spheres(obj_name), world_from_obj)
            penetration = float(world.collision_fn(spheres[None, None].contiguous()).sum())
            if not penetration <= 0:
                raise RuntimeError(f"{ground_op} approach: the held {obj_name} collides with the statics at the "
                                   f"pre conf ({penetration:.4g})")

            # The insert ends at the COM-safe particle conf with the placement surface disabled, since the held
            # block sits ON it there; the gripper stays checked against everything else. Then the block is
            # detached, which re-enables it as a world obstacle at its original pickup pose, so it moves to its
            # placement before the back-out, which disables it.
            segment(ground_op, idx, arm, q_pre, "approach")
            segment(ground_op, idx, arm, q_place, "insert", disable=surface_name, gripper="open", line=True,
                    direction=insert_direction)
            obj_to_current_pose[obj_name] = world_from_obj_target
            held.pop(arm, None)
            _detach_object(planner, obj_name, arm)
            planner.scene_collision_checker.update_obstacle_pose(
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
    visualizer.set_joint_positions(_model_frames(world, accum_plans[0]["plan"]).position[0])
    for obj in world.movables:
        visualizer.log_mat4x4(f"world/{obj.name}", world.get_object_pose(obj))

    # Play back the accumulated trajectories on the visualizer's "curobo" axis, frame by frame, in the model's full
    # cspace (its joints, the form RerunRobot takes: _model_frames), so Rerun shows the legs and arms animating.
    def _set_gripper(arm_name, closed):
        grippers[arm_name] = "closed" if closed else "open"
        rr_robot.set_grippers(left=grippers["left"], right=grippers["right"])

    cur_t = 0.0
    for entry in accum_plans:
        plan = entry["plan"]
        dt, traj_arm, held_objs = entry["dt"], entry["arm"], entry["held_objs"]
        pos = _model_frames(world, plan).position

        if traj_arm in ("left", "right"):
            _set_gripper(traj_arm, traj_arm in held_objs)

        mat4x4s = {f"world/{obj_name}": poses for obj_name, poses in held_objs.values()}
        visualizer.log_joint_trajectory_with_mat4x4s(
            traj=pos, mat4x4s=mat4x4s, timeline="curobo", start_time=cur_t, dt=dt, head=entry["head"],
        )
        cur_t += (pos.shape[0] - 1) * dt


def _gate_error(check: str, message: str) -> RuntimeError:
    """Trajectory rejection with its cause in ``check``: soles, com, zmp, ``torque <joint>`` or ``velocity <joint>``
    (the gate's), handoff, joint_limits, self_collision, scene_collision, velocity, acceleration or jerk (the planner's
    rate limits), or line."""
    error = RuntimeError(message)
    error.check = check
    return error


def _check_torques(world: TAMPWorld, plan_js: JointState) -> None:
    """Raise a RuntimeError naming the torque unless every frame of ``plan_js`` (in the chart the world's kinematics
    are locked at, ``world.locked_heading``, as every check of the gate reads a segment) keeps every joint's |torque|, by
    cuRobo's two RNEA passes with the floor's push (``world.segment_torques``), within its effort. A NaN torque
    fails."""
    torques = world.segment_torques
    tau = torques(plan_js, heading=world.locked_heading).abs()
    if bool((tau <= torques.effort).all()):
        return
    excess = (tau - torques.effort).nan_to_num(nan=math.inf).amax(0)  # [dof]
    j = int(excess.argmax())
    raise _gate_error(f"torque {world.model.joint_names[j]}",
                      f"trajectory torque passes {world.model.joint_names[j]}'s "
                      f"{torques.effort[j].item():.1f} N m effort by {excess[j].item():.2f} N m")


def _model_frames(world: TAMPWorld, plan_js: JointState) -> JointState:
    """``plan_js``'s frames: ``[T, n]`` positions, velocities and accelerations (None where it has none) in
    ``world.model.joint_names`` order (``world.kinematics``' too), by its joint names. A planner trajectory also
    carries the joints the planner locks (the head, the fingers), which this drops."""
    names = list(world.model.joint_names)
    dof = plan_js.position.shape[-1]
    cols = [list(plan_js.joint_names).index(j) for j in names]
    q, v, a = (None if x is None else x.reshape(-1, dof)[:, cols]
               for x in (plan_js.position, plan_js.velocity, plan_js.acceleration))
    return JointState(position=q, velocity=v, acceleration=a, joint_names=names)


def _check_velocity(world: TAMPWorld, js: JointState) -> None:
    """Raise a RuntimeError naming the joint unless every actuated joint of ``js`` (``[T, n]``, the model's order) keeps
    |velocity| within cuRobo's limit (``world.segment_torques.velocity``). The base's six joints are virtual and go
    unchecked. A NaN velocity fails."""
    torques, names = world.segment_torques, list(world.model.joint_names)
    act = torques.limbs
    peak = (js.velocity[:, act].abs() / torques.velocity[act]).amax(0).nan_to_num(nan=math.inf)
    k = int(peak.argmax())
    s_v, j = float(peak[k]), int(act[k])
    if not s_v <= 1.0:
        raise _gate_error(f"velocity {names[j]}", f"trajectory velocity passes {names[j]}'s "
                          f"{float(torques.velocity[j]):.2f} rad/s limit by {100 * (s_v - 1):.1f}%")


def _soles_on_stance(world, frames, stance) -> bool:
    """Whether both soles are on ``stance`` (two sole poses x, y, yaw) at every frame of ``frames`` (the model's joint
    order, :func:`_model_frames`), within the planted-soles tolerance (``balance.soles_planted``)."""
    from cutamp.optimization.ik.projection import stance_sole_goals
    from cutamp.optimization.objective.balance import fk_state
    from cutamp.utils.common import curobo_pose_error

    soles = sole_matrices(fk_state(world, frames.position, heading=world.locked_heading).tool_poses,
                          world.model.sole_frames, -1)
    goal = stance_sole_goals(stance.reshape(2, 3))
    return bool(soles_planted(*curobo_pose_error(soles, goal.expand_as(soles))).all())


def _supported_segment_gate(world, plan, stance):
    """Check a segment at its own timing: both soles on the stance at every frame, every frame's mass centre and ZMP
    inside the functional stability region at its hip height (``balance.functional_margins``), every torque (with the
    floor's push) within its effort and every speed within its limit. Returns its least CoM and ZMP margins (m), else
    raises a ``_gate_error`` naming the check."""
    from cutamp.optimization.objective.balance import functional_margins

    frames = _model_frames(world, plan)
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
