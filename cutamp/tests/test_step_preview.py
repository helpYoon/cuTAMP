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
