"""Regressions for the stepped motion the learned model predicts."""

from types import SimpleNamespace

import pytest
import torch



def test_a_landing_far_from_its_command_is_still_issued(monkeypatch):
    from cutamp.motion import step_preview
    monkeypatch.setattr(step_preview, "landing_constraint_rows",
                        lambda *a: ({"row": torch.zeros(1)}, torch.ones(1, dtype=torch.bool)))
    predictor = SimpleNamespace(model=SimpleNamespace(feet=lambda tensors: (torch.zeros(1, 2, 3),)))
    start = SimpleNamespace(tensors=(None,) * 6)
    step_preview._check_issued_landings(predictor, start, "LR", None,
                                        SimpleNamespace(tracking_ok=torch.zeros(1, dtype=torch.bool)), None)


def test_a_stored_step_must_start_where_the_arm_motion_ended():
    from cutamp.motion import step_preview
    from cutamp.robots.t1 import T1
    from cutamp.stepping.step_validation import StepStateAdapter

    adapter = StepStateAdapter(SimpleNamespace(metadata={"joint_names": ["AAHead_yaw", "Head_pitch",
                                                                         *T1.joint_names[6:]]}), T1)
    q = torch.tensor(T1.home).double()[None]
    preview = object.__new__(step_preview.PredictedSteppedMotion)
    preview.adapter, preview.deadline, preview.by_op, preview.heading = adapter, None, {0: (0, 0)}, 0.0
    preview.inputs = {0: (SimpleNamespace(tensors=adapter.physical(q, heading=0.0)), None, None, None)}  # a stored start, no hold
    arrived = q.clone()
    arrived[0, 0] += 0.006  # 6 mm from the stored start, past the 5 mm join
    with pytest.raises(ValueError, match="Stored step does not start where the arm motion ended"):
        preview.step_segments(0, SimpleNamespace(position=arrived, velocity=None, joint_names=None), {}, {})


def test_fallback_uses_current_scene_and_attachments_at_each_solve(monkeypatch):
    from cutamp.motion import step_preview

    preview = object.__new__(step_preview.PredictedSteppedMotion)
    from curobo.types import DeviceCfg, ToolPoseCriteria
    cpu = DeviceCfg(device=torch.device("cpu"))
    preview.stance = object()
    preview.world = SimpleNamespace(model=SimpleNamespace(sole_frames=("left", "right")), device_cfg=cpu,
                                    env=SimpleNamespace(movables=[], statics=[]))
    preview.physical_cfg = preview._fallback = None
    preview.planners, preview.heading = {}, 0.0
    preview.sole_tracking_scale = 3.0
    source = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
    target = torch.zeros_like(source)
    manager = lambda data: SimpleNamespace(kinematics_params=SimpleNamespace(link_spheres=data))
    preview.attachment_manager = manager(source)
    enabled, positions, criteria = {}, {}, []
    scene = SimpleNamespace(
        enable_obstacle=lambda name, enable: enabled.update({name: enable}),
        update_obstacle_pose=lambda name, w_obj_pose: positions.update({name: w_obj_pose.position.clone()}),
    )
    full = SimpleNamespace(scene_collision_checker=scene, attachment_manager=manager(target),
                           update_tool_pose_criteria=criteria.append, plan_cspace=lambda *args, **kwargs: None)
    built = []

    def build(world, *, initial_soles, robot_cfg):
        built.append((world, initial_soles, robot_cfg))
        return full

    monkeypatch.setattr(step_preview.ms, "build_motion_planner", build)
    pose = torch.eye(4)
    assert preview.fallback_planner({"box": pose}, {"left": ("box", None)}) is full
    assert not enabled["box"] and torch.equal(target, source)
    source.fill_(-100)
    pose[0, 3] = 0.7
    assert preview.fallback_planner({"box": pose}, {}) is full
    assert enabled["box"] and torch.equal(target, source)
    torch.testing.assert_close(positions["box"].flatten(), pose[:3, 3])
    assert built == [(preview.world, preview.stance, None)]
    # Built once, before any step (no physical_cfg), with both soles held at the preview's scale.
    held = ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=3.0, device_cfg=cpu)
    (rows,) = criteria
    assert sorted(rows) == ["left", "right"]
    assert all(torch.equal(getattr(rows[f], n), getattr(held, n)) for f in rows for n in held.tensor_field_names())


def test_a_head_still_moving_as_a_step_ends_comes_to_rest_where_the_step_left_it():
    # 0.107 rad/s: the head's speed as a step ended in the held-out plan (families/C01, seed 3) whose most comfortable
    # row the former 0.05 rad/s limit refused. A minimum-jerk stop from speed v back to its start in T s peaks in
    # jerk at 36 v / T^2, at its start, so under 100 rad/s^3 the shortest one takes 6 sqrt(v / 100) s: 0.1963 s.
    from cutamp.motion.step_preview import head_stop

    angle, rate = torch.tensor([0.02, -0.01]).double(), torch.tensor([-0.107, -0.030]).double()
    dt = 0.001
    series = head_stop(angle, rate, torch.zeros(2).double(), 1001, dt, max_acceleration=15.0, max_jerk=100.0)
    assert series.shape == (1001, 2)
    velocity = series.diff(dim=0) / dt
    acceleration = velocity.diff(dim=0) / dt
    assert torch.equal(series[0], angle)
    torch.testing.assert_close(velocity[0], rate, atol=1e-4, rtol=0)  # it leaves at the step's speed
    assert (series[100] != angle).all() and torch.equal(series[197:], angle.expand(804, -1))  # at rest from 0.197 s
    assert acceleration.abs().max() <= 15.0 and (acceleration.diff(dim=0) / dt).abs().max() <= 100.0 * (1 + 1e-6)


def test_a_heads_stop_starts_at_the_acceleration_the_step_ended_with():
    from cutamp.motion.step_preview import head_stop

    angle, rate, accel = torch.zeros(2).double(), torch.tensor([-0.107, 0.0]).double(), torch.tensor([-1.0, 0.0]).double()
    series = head_stop(angle, rate, accel, 1001, 0.001, max_acceleration=15.0, max_jerk=100.0)
    start = series[:3].diff(dim=0).diff(dim=0)[0] / 0.001**2
    torch.testing.assert_close(start, accel, atol=0.3, rtol=0)  # 100 rad/s^3 over the three frames: 0.2 rad/s^2
    assert torch.equal(series[-1], angle)


def test_a_head_that_cannot_rest_within_the_arm_segment_refuses_the_row():
    from cutamp.motion.step_preview import head_stop

    rate, zero = torch.tensor([-0.107, -0.030]).double(), torch.zeros(2).double()
    with pytest.raises(ValueError, match="head"):  # 4 frames: 0.075 s of the 0.196 s the stop takes
        head_stop(zero, rate, zero, 4, 0.025, max_acceleration=15.0, max_jerk=100.0)
    assert torch.equal(head_stop(zero + 0.3, zero, zero, 1, 0.025, max_acceleration=15.0, max_jerk=100.0),
                       torch.full((1, 2), 0.3, dtype=torch.float64))  # a head at rest is held, over any segment


def test_a_moving_head_does_not_refuse_the_arm_motion():
    # The head's speed as a step ends is no test of the row: the arm segment that follows brings the head to rest
    # (head_series).
    from cutamp.motion import step_preview

    preview = object.__new__(step_preview.PredictedSteppedMotion)
    preview.deadline, preview.adapter = None, SimpleNamespace(columns=[0, 1])
    preview.last_state = SimpleNamespace(tensors=(None,) * 5 + (torch.tensor([[-0.107, -0.030, 0.0]]),))
    preview.check_supported_start()


def test_the_arm_segment_after_a_step_carries_the_heads_stop_and_the_others_hold_the_head():
    from cutamp.motion.step_preview import CONTROL_DT, head_series

    angles = torch.tensor([[0.022, -0.0094], [0.02, -0.01]]).double()
    rates = torch.tensor([[-0.087, -0.030], [-0.107, -0.030]]).double()  # the yaw joint ends at -1 rad/s^2
    limits = SimpleNamespace(acceleration=torch.tensor([[-15.0] * 3, [15.0, 20.0, 15.0]]),
                             jerk=torch.tensor([[-100.0] * 3, [100.0, 100.0, 300.0]]))
    world = SimpleNamespace(q_init=torch.zeros(3).double(), robot_container=SimpleNamespace(
        kinematics=SimpleNamespace(get_joint_limits=lambda: limits)))

    def arm(frames, dt):
        return {"plan": SimpleNamespace(position=torch.zeros(frames, 3)), "dt": dt}

    step = {"plan": None, "dt": CONTROL_DT, "step": {"head": angles, "head_velocity": rates, "foot": "L"}}
    plan = [arm(5, 0.025), step, arm(1001, 0.001), arm(6, 0.025)]
    head_series(plan, world)
    assert torch.equal(plan[0]["head"], torch.zeros(5, 2).double())  # before any step: held at zero
    assert plan[1]["head"] is angles and plan[1]["step"] == {"foot": "L"}  # the step's own, as predicted
    after = plan[2]["head"]
    assert after.shape == (1001, 2) and torch.equal(after[0], angles[-1]) and torch.equal(after[-1], angles[-1])
    torch.testing.assert_close(after[:2].diff(dim=0)[0] / 0.001, rates[-1], atol=1e-3, rtol=0)
    torch.testing.assert_close(after[:3, 0].diff().diff()[0] / 0.001**2, torch.tensor(-1.0).double(), atol=0.3, rtol=0)
    assert (after[100] != angles[-1]).all() and torch.equal(after[300:], angles[-1].expand(701, -1))  # the tightest jerk
    assert torch.equal(plan[3]["head"], angles[-1].expand(6, -1))  # at rest: held where the step left it
