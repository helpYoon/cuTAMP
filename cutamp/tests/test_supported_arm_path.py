"""The motion stage's direct path between two postures, its duration and balance, and the idle arm's route."""

import math

import pytest
import torch

from curobo.types import JointState
from cutamp.robots import load_t2
from cutamp.robots.curobo import MOTION_INTERPOLATION_DT, model_frames
from cutamp.stepping.stance import planar
from cutamp.tests.conftest import needs_cuda, stand_on_the_stance


def _lean(world):
    """Returns home and home leaned 0.03 rad on both ankles, with the base re-solved onto the stance."""
    names, home = list(world.model.joint_names), world.q_init.clone()
    leaned = home.clone()
    for side in ("left", "right"):
        leaned[names.index(f"{side}_ankle_pitch_joint")] -= 0.03
    return home, stand_on_the_stance(world, leaned[None], *world.joint_limits)[0]


def _from_rest(on, start, target, *, stretched=True):
    """Returns the direct path from ``start`` at rest to ``target`` at its balanced duration, or at its speed-limit
    one if not ``stretched``."""
    from cutamp.motion.motion_solver import _direct_supported_path
    from cutamp.optimization.objective import balance

    start, target = (torch.as_tensor(q, dtype=on.q_init.dtype, device=on.q_init.device) for q in (start, target))
    js = JointState.from_position(start[None], joint_names=list(on.model.joint_names))
    with pytest.MonkeyPatch.context() as patch:
        if not stretched:
            patch.setattr(balance, "least_balanced_time_scale", lambda *args, **kwargs: 1.0)
        return _direct_supported_path(js, target, on.kinematics_jac, on.model, MOTION_INTERPOLATION_DT,
                                      heading=0.0, world=on, stance=planar(on.stance_soles))


@needs_cuda
def test_a_direct_path_takes_the_time_its_zmp_needs(world):
    # The lean's ZMP leaves the region at its speed-limit duration, so the direct path takes longer and passes the gate.
    from cutamp.motion.motion_solver import _supported_segment_gate

    stance = planar(world.stance_soles)
    fast = _from_rest(world, *_lean(world), stretched=False)
    with pytest.raises(RuntimeError) as rejected:
        _supported_segment_gate(world, fast, stance)
    assert rejected.value.check == "zmp"
    path = _from_rest(world, *_lean(world))
    assert len(path.position) > len(fast.position)
    stats = _supported_segment_gate(world, path, stance)  # or raises
    assert stats["com_min_margin"] >= 0 and stats["zmp_min_margin"] >= 0


@needs_cuda
def test_a_direct_path_inside_at_its_speed_limit_keeps_its_duration_and_frames(world):
    # A small arm move whose ZMP stays near its ends' depth keeps every frame of its speed-limit path.
    from cutamp.motion.motion_solver import _supported_segment_gate

    stance = planar(world.stance_soles)
    home = world.q_init.clone()
    end = home.clone()
    end[world.model.left_arm.start] -= 0.1
    plain = _from_rest(world, home, end, stretched=False)
    _supported_segment_gate(world, plain, stance)  # or raises
    kept = _from_rest(world, home, end)
    for field in ("position", "velocity", "acceleration", "jerk"):
        assert torch.equal(getattr(kept, field), getattr(plain, field)), field


@needs_cuda
def test_a_direct_path_takes_the_time_that_keeps_its_zmp_near_its_ends_depth(world):
    # The lean's ZMP comes DIRECT_ZMP_SWING nearer the side than the shallower end's mass centre, and no further.
    from cutamp.optimization.objective.balance import DIRECT_ZMP_SWING, functional_margins

    stance = planar(world.stance_soles)
    path = _from_rest(world, *_lean(world))
    com, zmp = functional_margins(world, model_frames(world.model, path), stance, heading=0.0)
    swing = float(com[[0, -1]].min() - zmp.min())
    assert DIRECT_ZMP_SWING - 0.001 < swing <= DIRECT_ZMP_SWING + 0.0003


@needs_cuda
def test_a_short_direct_path_takes_the_time_its_jerk_limit_needs(world):
    home = world.q_init.clone()
    end = home.clone()
    end[world.model.left_arm.start] -= 0.27
    path = _from_rest(world, home, end, stretched=False)
    jerk = world.strip_heading(world.kinematics_jac.get_joint_limits().jerk[1], world.kinematics_jac)
    assert (path.jerk.abs() <= jerk + 1e-5).all()
    assert len(path.position) <= 24  # 0.55 s on the frame grid plus a frame for rounding


@needs_cuda
def test_the_balanced_duration_agrees_with_a_scan_of_durations(world):
    from cutamp.motion import motion_solver as ms
    from cutamp.optimization.objective.balance import (DIRECT_ZMP_SWING, functional_margins,
                                                       least_balanced_time_scale)

    stance = planar(world.stance_soles)
    start, target = _lean(world)
    fast = _from_rest(world, start, target, stretched=False)
    count = len(fast.position)
    scale = least_balanced_time_scale(world, model_frames(world.model, fast), stance, heading=0.0)
    closed = len(_from_rest(world, start, target).position)
    assert 1.0 < scale < math.inf and closed == 1 + math.ceil(scale * (count - 1))
    js = JointState.from_position(start[None], joint_names=list(world.model.joint_names))

    def inside(n):
        path = ms._direct_curve(js, target, world.kinematics_jac, world.model, MOTION_INTERPOLATION_DT, n, 0.0)
        com, zmp = functional_margins(world, model_frames(world.model, path), stance, heading=0.0)
        return bool(zmp.min() >= max(0.0, float(com[[0, -1]].min()) - DIRECT_ZMP_SWING))

    least = next(n for n in range(count, 4 * count) if inside(n))
    assert abs(closed - least) <= 1, (closed, least)


def test_idle_arm_reference_removes_an_unnecessary_between_endpoint_detour():
    from cutamp.motion.motion_solver import _smooth_arm_segment

    model = load_t2()
    names = list(model.joint_names)
    q = torch.tensor(model.home).repeat(81, 1)
    q[40, model.right_arm.start] += 0.7
    q[40, model.left_arm.start] -= 0.3
    path = JointState.from_position(q, joint_names=names)
    preferred = _smooth_arm_segment(path, names[model.right_arm], 0.025)
    torch.testing.assert_close(
        preferred.position[:, model.right_arm], q[:1, model.right_arm].expand(len(q), 7)
    )
    torch.testing.assert_close(preferred.position[:, model.left_arm], q[:, model.left_arm])
    torch.testing.assert_close(path.position, q)


def test_idle_arm_moves_only_as_far_as_needed_to_clear_a_blocked_path():
    from cutamp.motion.motion_solver import _select_idle_arm_route

    model = load_t2()
    names = list(model.joint_names)
    q = torch.tensor(model.home).repeat(61, 1)
    idle = names[model.left_arm]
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
