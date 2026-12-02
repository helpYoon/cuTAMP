"""``cuda_graphs``: the Adam step, captured as G_step and replayed, each replay against its eager counterpart
bitwise, on a plan without steps (:func:`~cutamp.tests.conftest.zero_step_plan`)."""

import sys

import pytest
import torch

from cutamp.tests.conftest import (
    SpyVis, install_step_replay_spy, needs_cuda, run_optimizer,
    zero_step_plan,
)


def test_cli_defaults_on(monkeypatch):
    # The graphs are on by default; --no_cuda_graphs turns them off.
    import cutamp.scripts.run_cutamp as rc
    seen = []
    monkeypatch.setattr(rc, "cutamp_demo", lambda env, config, **kw: seen.append(config))
    for argv, graphs in (([], True), (["--no_cuda_graphs"], False)):
        monkeypatch.setattr(sys, "argv", ["run_cutamp", *argv])
        rc.entrypoint()
        assert seen[-1].cuda_graphs == graphs, argv


def test_cli_reaches_cutamp_demo(monkeypatch):
    # The flags a motion-planning run passes: n, the motion plan, no visualizer, an experiment id and an automatically
    # named saved plan all reach cutamp_demo.
    import cutamp.scripts.run_cutamp as rc
    seen = []
    monkeypatch.setattr(rc, "cutamp_demo", lambda env, config, **kw: seen.append((config, kw)))
    monkeypatch.setattr(sys, "argv", ["run_cutamp", "-n", "64", "--disable_visualizer", "--motion_plan",
                                      "--save_plan", "auto", "--experiment_id", "cli_run"])
    rc.entrypoint()
    config, kw = seen[-1]
    assert (config.num_particles, config.curobo_plan, config.enable_visualizer) == (64, True, False)
    assert kw == {"experiment_id": "cli_run", "save_plan": "auto"}


@needs_cuda
def test_guard_trips_on_resize():
    from curobo.types import JointState
    from cutamp.optimization.loop.cuda_graphs import CapturedGraph, graph_ptrs
    from cutamp.robots.t1 import REAL_LEGS, get_t1_kinematics
    kin = get_t1_kinematics(REAL_LEGS)
    q = (0.1 * torch.randn(4, len(kin.joint_names), device="cuda")).requires_grad_()

    def body():  # square(): cuRobo's FK backward needs a contiguous grad, and sum()'s is expanded
        kin.compute_kinematics(JointState.from_position(q)).robot_spheres.square().sum().backward()

    def warmup():
        body()
        q.grad = None

    for breaker in ("resize", "drop grad"):
        q.grad = None
        g = CapturedGraph("toy", body, warmup, ptrs=lambda: graph_ptrs([q, q.grad], [kin]))
        g.replay()
        if breaker == "resize":
            kin.update_batch_size(8, 1)
        else:
            q.grad = None
        with pytest.raises(AssertionError, match="toy"):
            g.replay()
        g.release()


def _graph_plan(world, **kw):
    """blocks_t1's plan without steps on ``world``, at 64 particles, recorded, with no early stop."""
    return zero_step_plan(world, **{**dict(early_stop_patience=0, cuda_graphs=True, enable_visualizer=False), **kw})


@needs_cuda
def test_step_graph_lockstep(real_world, monkeypatch):
    plan = _graph_plan(real_world, num_opt_steps=25)
    config = plan.config
    replays, vis = install_step_replay_spy(monkeypatch), SpyVis(config)
    m, _ = run_optimizer(plan, config, visualizer=vis)
    assert m["capture_step"] == 0 and m["capture_s"] > 0
    assert replays == [list(range(25))]             # one graph; step 0 too: the capture itself runs nothing
    assert vis.opt_steps == [0, 10, 20, 24]
    assert vis.losses == [m["loss"][s] for s in vis.opt_steps]


@needs_cuda
def test_short_and_early_stopped_calls(real_world, monkeypatch):
    from cutamp.optimization.loop.cuda_graphs import CapturedGraph
    released, orig = [], CapturedGraph.release
    monkeypatch.setattr(CapturedGraph, "release", lambda self: released.append(self.name) or orig(self))

    def run(**kw):
        plan = _graph_plan(real_world, **kw)
        return (*run_optimizer(plan, plan.config), plan.particles)
    m, _, _ = run(num_opt_steps=3)                                     # ends before refresh #1
    assert m["capture_step"] == 0 and released == ["G_step"]
    m, timer, parts = run(num_opt_steps=50, early_stop_patience=1)     # early stop
    assert m.get("early_stopped_at") is not None and "optimization_step" not in timer._start_time
    assert timer.get_summaries()["optimization_step"]["count"] == len(m["elapsed"])  # the stopping step is timed too
    assert released == ["G_step"] * 2
    assert all(v.grad is None for v in parts.values())
