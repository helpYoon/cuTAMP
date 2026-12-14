"""Tests for the motion stage's playback and demo report."""
from types import SimpleNamespace

import torch

import cutamp.motion.motion_solver as ms
from cutamp.config import TAMPConfiguration


def test_demo_reports_why_no_motion_can_be_displayed(tmp_path, caplog, monkeypatch):
    from cutamp.scripts import run_cutamp as cli

    metrics = {
        "time_limit_reached": True, "search_budget_s": 9.5,
        "motion_plan_failures": ["Controller history cannot be issued from the actual arriving configuration",
                                 "step refinement exceeded the planner deadline"],
    }
    monkeypatch.setattr(cli, "run_cutamp", lambda *args, **kwargs: (None, 0, metrics))
    config = TAMPConfiguration(curobo_plan=True, experiment_root=str(tmp_path))
    cli.cutamp_demo(None, config, experiment_id="floor-transfer")
    assert "No complete motion" in caplog.text
    assert "9.5 s" in caplog.text
    assert metrics["motion_plan_failures"][0] in caplog.text
    assert str(tmp_path / "floor-transfer" / "overall_metrics.json") in caplog.text


def test_demo_names_successful_rerun_recording_and_playback_timeline(caplog, monkeypatch):
    from cutamp.scripts import run_cutamp as cli

    monkeypatch.setattr(cli, "run_cutamp", lambda *args, **kwargs: ([object()] * 12, 1, {}))
    caplog.set_level("INFO", logger=cli.__name__)
    cli.cutamp_demo(SimpleNamespace(name="two_steps_floor_transfer"), TAMPConfiguration(),
                    experiment_id="floor-transfer")
    assert "12 segments" in caplog.text and "two_steps_floor_transfer" in caplog.text
    assert "floor-transfer" in caplog.text and "curobo" in caplog.text


def test_motion_playback_starts_at_original_scene_and_replays_held_object():
    class Recording:
        def __init__(self):
            self.events = []
            self.robot = SimpleNamespace(set_grippers=lambda **grippers: None)

        def set_time_seconds(self, timeline, val):
            self.events.append((timeline, val))

        def set_joint_positions(self, q):
            self.events.append(("start", q.tolist()))

        def log_mat4x4(self, name, pose):
            self.events.append((name, float(pose[0, 3])))

        def log_joint_trajectory_with_mat4x4s(self, traj, mat4x4s, timeline, start_time, dt, *, head):
            self.events.append((timeline, start_time, dt, traj.tolist(), mat4x4s["world/part"][:, 0, 3].tolist()))

    start_pose = torch.eye(4)
    start_pose[0, 3] = .5
    object_path = start_pose.repeat(2, 1, 1)
    object_path[-1, 0, 3] = .75
    world = SimpleNamespace(model=SimpleNamespace(joint_names=["b", "a"]),
                            movables=[SimpleNamespace(name="part")], get_object_pose=lambda part: start_pose)
    plan = SimpleNamespace(position=torch.tensor([[1., 2.], [3., 4.]]), velocity=None, acceleration=None,
                           joint_names=["a", "b"])
    entries = [{"plan": plan, "heading": 0.0, "dt": dt, "arm": None, "held_objs": {"left": ("part", object_path)},
                "head": None} for dt in (.02, .05)]
    viewer = Recording()
    ms.play_curobo_motion(world, entries, viewer)
    assert viewer.events == [("curobo", 0.), ("start", [2., 1.]), ("world/part", .5),
                             ("curobo", 0., .02, [[2., 1.], [4., 3.]], [.5, .75]),
                             ("curobo", .02, .05, [[2., 1.], [4., 3.]], [.5, .75])]  # starts where the first ends


def test_rerun_segment_logs_its_native_frame_times(monkeypatch):
    from cutamp.utils import visualizer as viz

    viewer = object.__new__(viz.RerunVisualizer)
    viewer.robot = SimpleNamespace(get_rr_columns=lambda trajectory, **kw: {})
    spans = []

    def receive(path, *, indexes, columns):
        assert path == "world/part" and indexes[0].timeline_name() == "curobo"
        spans.append(indexes[0].as_arrow_array().cast("int64").to_pylist())

    monkeypatch.setattr(viz.rr, "send_columns", receive)
    for start, count in ((1.0, 3), (1.25, 2), (1.375, 1)):
        transforms = torch.eye(4).repeat(count, 1, 1)
        viewer.log_joint_trajectory_with_mat4x4s(
            torch.zeros(count, 35), {"world/part": transforms}, "curobo", start, 0.125, head=torch.zeros(count, 2)
        )
    assert spans == [
        [1_000_000_000, 1_125_000_000, 1_250_000_000],
        [1_250_000_000, 1_375_000_000],
        [1_375_000_000],
    ]
