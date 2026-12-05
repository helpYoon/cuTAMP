import math

import pytest
import torch

from curobo.types import JointState
from cutamp.robots.t1 import REAL_LEGS
from cutamp.robots.curobo import MOTION_INTERPOLATION_DT
from cutamp.tests.conftest import needs_cuda

#: The T1's direct back-out after its right hand placed block2 on the blocks scene's table at 0.5 m (RightPlace's
#: back_out), from the place conf to the retreat conf in the model's joint order, on the home stance, as a T1 table run
#: asked for it on 2026-12-01: at the speed-limit duration (21 frames of 25 ms) its ZMP left the functional stability
#: region by 0.64 cm with its mass centre 4.15 cm inside, so the motion stage asked cuRobo.
T1_TABLE_BACK_OUT_START = (
    -0.073495, -0.0486016, 0.640489, 0.0987519, -0.000217235, 0.728439, 0.2, -1.3, 0, -0.5, 0, 0, 0, -0.808444,
    1.10183, 0.447624, 0.205103, 0.608665, -0.24718, -0.463661, -0.357894, -0.729054, -0.236529, -0.286042, 0.860715,
    -0.634134, -0.234643, -0.290886, 0.991582, -0.2, -0.0201821, -0.419894, 0.00976775)
T1_TABLE_BACK_OUT_TARGET = (
    -0.105869, -0.0471321, 0.627939, 0.00174982, -0.00619565, 0.707777, 0.2, -1.3, 0, -0.5, 0, 0, 0, -0.751259,
    1.15893, 0.440152, 0.193191, 0.592169, -0.246601, -0.448352, -0.363156, -0.730332, -0.21536, -0.272342, 0.953669,
    -0.612063, -0.203378, -0.280177, 1.02548, -0.200012, -0.0199255, -0.386398, 0.00618297)


def _from_rest(on, start, target, **balance):
    """The direct path on the world ``on`` from ``start`` at rest to ``target`` (the model's joint order) at the
    planner's frame spacing, with ``balance`` (``world=``, ``stance=``) or without."""
    from cutamp.motion.motion_solver import _direct_supported_path

    start, target = (on.q_init.new_tensor(q) for q in (start, target))
    js = JointState.from_position(start[None], joint_names=list(REAL_LEGS.joint_names))
    return _direct_supported_path(js, target, on.kinematics_jac, REAL_LEGS, MOTION_INTERPOLATION_DT, **balance)


def _home_stance(world):
    from cutamp.stepping.stance import planar

    return planar(world.stance_soles)


@needs_cuda
def test_a_direct_path_takes_the_time_its_zmp_needs(real_world):
    # At its speed-limit duration the back-out's ZMP leaves the functional region; with the stance, the direct path
    # takes the least duration at which every frame's ZMP is inside (rounded up to the frame grid) and passes the gate.
    from cutamp.motion.motion_solver import _supported_segment_gate

    stance = _home_stance(real_world)
    fast = _from_rest(real_world, T1_TABLE_BACK_OUT_START, T1_TABLE_BACK_OUT_TARGET)
    with pytest.raises(RuntimeError) as rejected:
        _supported_segment_gate(real_world, fast, stance)
    assert rejected.value.check == "zmp"
    path = _from_rest(real_world, T1_TABLE_BACK_OUT_START, T1_TABLE_BACK_OUT_TARGET, world=real_world, stance=stance)
    assert len(path.position) > len(fast.position)
    stats = _supported_segment_gate(real_world, path, stance)  # or raises
    assert stats["com_min_margin"] >= 0 and stats["zmp_min_margin"] >= 0


@needs_cuda
def test_a_direct_path_inside_at_its_speed_limit_keeps_its_duration_and_frames(real_world):
    # The left arm 0.7 rad down from home, from rest: inside the region at the speed-limit duration, so the balance
    # rule leaves every frame as it was, bit for bit.
    from cutamp.motion.motion_solver import _supported_segment_gate

    stance = _home_stance(real_world)
    home = torch.tensor(REAL_LEGS.home)
    end = home.clone()
    end[REAL_LEGS.left_arm.start] -= 0.7
    plain = _from_rest(real_world, home, end)
    _supported_segment_gate(real_world, plain, stance)  # or raises
    kept = _from_rest(real_world, home, end, world=real_world, stance=stance)
    for field in ("position", "velocity", "acceleration", "jerk"):
        assert torch.equal(getattr(kept, field), getattr(plain, field)), field


@needs_cuda
def test_a_short_direct_path_takes_the_time_its_jerk_limit_needs(real_world):
    # The left arm 0.27 rad down from home, from rest: the speed-limit duration is 0.525 s, where the minimum-jerk
    # curve's end jerk (60 x move / duration^3) is 1.12 times the 100 rad/s^3 limit. The path takes the time the
    # limit needs instead.
    home = torch.tensor(REAL_LEGS.home)
    end = home.clone()
    end[REAL_LEGS.left_arm.start] -= 0.27
    path = _from_rest(real_world, home, end)
    limits = real_world.kinematics_jac.get_joint_limits()
    cols = [path.joint_names.index(name) for name in limits.joint_names]
    assert (path.jerk[:, cols].abs() <= limits.jerk[1] + 1e-5).all()
    assert len(path.position) <= 24  # 0.55 s on the frame grid, 0.575 with a frame for rounding: no longer than needed


@needs_cuda
def test_the_balanced_duration_agrees_with_a_scan_of_durations(real_world):
    # The closed form's least duration for the back-out, against the same curve built at every frame count from the
    # speed-limit one up and judged by the gate's measure (every frame's ZMP inside the functional region): the least
    # count that passes agrees to one frame.
    from cutamp.motion import motion_solver as ms
    from cutamp.optimization.objective.balance import functional_margins, least_balanced_time_scale

    stance = _home_stance(real_world)
    fast = _from_rest(real_world, T1_TABLE_BACK_OUT_START, T1_TABLE_BACK_OUT_TARGET)
    count = len(fast.position)
    scale = least_balanced_time_scale(real_world, ms._model_frames(real_world, fast), stance)
    closed = len(_from_rest(real_world, T1_TABLE_BACK_OUT_START, T1_TABLE_BACK_OUT_TARGET, world=real_world,
                            stance=stance).position)
    assert 1.0 < scale < math.inf and closed == 1 + math.ceil(scale * (count - 1))
    start, target = (real_world.q_init.new_tensor(q) for q in (T1_TABLE_BACK_OUT_START, T1_TABLE_BACK_OUT_TARGET))
    js = JointState.from_position(start[None], joint_names=list(REAL_LEGS.joint_names))

    def inside(n):
        path = ms._direct_curve(js, target, real_world.kinematics_jac, REAL_LEGS, MOTION_INTERPOLATION_DT, n)
        return bool(functional_margins(real_world, ms._model_frames(real_world, path), stance)[1].min() >= 0)

    least = next(n for n in range(count, 4 * count) if inside(n))
    assert abs(closed - least) <= 1, (closed, least)


def _soles(world, q):
    """``[N, 2, 4, 4]``: both soles' poses at each row of ``q``."""
    from cutamp.optimization.objective.balance import _fk_state

    state = _fk_state(world, q.to(world.q_init))
    return torch.stack([state.tool_poses.get_link_pose(frame, make_contiguous=True).get_matrix().reshape(-1, 4, 4)
                        for frame in world.model.sole_frames], 1)


@needs_cuda
def test_direct_supported_path_keeps_planted_legs_and_joins_a_moving_arm(real_world):
    from cutamp.motion.motion_solver import _direct_supported_path

    home = real_world.q_init.new_tensor(REAL_LEGS.home)
    start = home.clone()
    start[REAL_LEGS.right_arm.start] -= 0.24
    velocity = torch.zeros_like(start)
    velocity[REAL_LEGS.right_arm.start] = 0.07
    end = home.clone()
    end[REAL_LEGS.left_arm.start] -= 0.7
    names = list(REAL_LEGS.joint_names)
    js = JointState(start[None], velocity[None], torch.zeros_like(start)[None], joint_names=names)
    plan = _direct_supported_path(js, end, real_world.kinematics_jac, REAL_LEGS, 0.025)
    torch.testing.assert_close(plan.position[0], start)
    torch.testing.assert_close(plan.velocity[0], velocity)
    torch.testing.assert_close(plan.position[-1], end)
    torch.testing.assert_close(plan.velocity[-1], torch.zeros_like(start))
    return_to_home = plan.position[:, REAL_LEGS.right_arm.start]
    assert torch.all(return_to_home.diff() >= -1e-6)
    feet = _soles(real_world, plan.position)
    torch.testing.assert_close(feet, feet[:1].expand_as(feet), atol=1e-4, rtol=0)


def test_idle_arm_reference_removes_an_unnecessary_between_endpoint_detour():
    from cutamp.motion.motion_solver import _smooth_arm_segment

    names = list(REAL_LEGS.joint_names)
    q = torch.tensor(REAL_LEGS.home).repeat(81, 1)
    q[40, REAL_LEGS.right_arm.start] += 0.7
    q[40, REAL_LEGS.left_arm.start] -= 0.3
    path = JointState.from_position(q, joint_names=names)
    preferred = _smooth_arm_segment(path, names[REAL_LEGS.right_arm], 0.025)
    torch.testing.assert_close(
        preferred.position[:, REAL_LEGS.right_arm], q[:1, REAL_LEGS.right_arm].expand(len(q), 7)
    )
    torch.testing.assert_close(preferred.position[:, REAL_LEGS.left_arm], q[:, REAL_LEGS.left_arm])
    torch.testing.assert_close(path.position, q)


def test_idle_arm_moves_only_as_far_as_needed_to_clear_a_blocked_path():
    from cutamp.motion.motion_solver import _select_idle_arm_route

    names = list(REAL_LEGS.joint_names)
    q = torch.tensor(REAL_LEGS.home).repeat(61, 1)
    idle = names[REAL_LEGS.left_arm]
    shoulder = names.index(idle[0])
    q[:, shoulder] += torch.sin(torch.linspace(0, torch.pi, len(q))) * 0.8
    path = JointState.from_position(q, joint_names=names)

    def collides(candidate):
        return candidate.position[30, shoulder] < q[0, shoulder] + 0.30

    cleared, reason = _select_idle_arm_route(path, idle, 0.025, collides)
    assert not collides(cleared)
    assert cleared.position[30, shoulder] - q[0, shoulder] < 0.50
    assert reason == "curobo_collision_avoidance"
    nominal, reason = _select_idle_arm_route(path, idle, 0.025, lambda _: False)
    torch.testing.assert_close(nominal.position[:, shoulder], q[:1, shoulder].expand(len(q)), atol=1e-5, rtol=0)
    assert reason == "curobo_nominal_arm"


@needs_cuda
def test_direct_crouch_keeps_both_soles_planted_between_feasible_endpoints(real_world):
    from cutamp.motion.motion_solver import _direct_supported_path

    home = real_world.q_init.new_tensor(REAL_LEGS.home)
    target = home.clone()
    names = list(REAL_LEGS.joint_names)
    for side in ("Left", "Right"):
        for joint, delta in [("Hip_Pitch", -0.35), ("Knee_Pitch", 0.7), ("Ankle_Pitch", -0.35)]:
            target[names.index(f"{side}_{joint}")] += delta
    start_feet = _soles(real_world, home[None])
    target[:3] += (start_feet - _soles(real_world, target[None]))[0, :, :3, 3].mean(0)
    torch.testing.assert_close(_soles(real_world, target[None]), start_feet, atol=1e-5, rtol=0)
    middle = _soles(real_world, ((home + target) * 0.5)[None])
    assert (middle - start_feet)[..., :3, 3].abs().max() > 0.005
    plan = _direct_supported_path(
        JointState.from_position(home[None], joint_names=names), target, real_world.kinematics_jac, REAL_LEGS, 0.025
    )
    feet = _soles(real_world, plan.position)
    torch.testing.assert_close(feet, start_feet.expand(len(plan.position), -1, -1, -1), atol=0.0001, rtol=0)
