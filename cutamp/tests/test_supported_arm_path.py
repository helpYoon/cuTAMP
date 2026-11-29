import torch

from curobo.types import JointState
from cutamp.robots.t1 import REAL_LEGS
from cutamp.tests.conftest import needs_cuda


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
