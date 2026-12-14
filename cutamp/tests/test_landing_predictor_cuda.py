from dataclasses import fields, is_dataclass

import pytest
import torch

from cutamp.robots.t2 import T2_STEP
from cutamp.stepping.landing_predictor import (
    LandingPredictor,
    LandingState,
    controller_facts,
    landing_errors,
    nominal_landing_dynamics,
    prediction_precision,
)
from cutamp.tests.conftest import landing_predictor, needs_cuda


def assert_same_prediction(a, b):
    if is_dataclass(a):
        for f in fields(a):
            assert_same_prediction(getattr(a, f.name), getattr(b, f.name))
    elif isinstance(a, tuple):
        for x, y in zip(a, b, strict=True):
            assert_same_prediction(x, y)
    elif torch.is_tensor(a):
        assert torch.equal(a, b)
    else:
        assert a == b


@pytest.fixture(scope="module")
def t2():
    return landing_predictor()


# The T2 planner's actuator delay in physics steps.
T2_LAG = T2_STEP.lag


@needs_cuda
def test_the_t2_file_loads_with_its_own_facts(t2):
    assert t2.metadata["format"] == 3
    assert t2.context_dim == 134 and t2.clock_range == (40, 70)
    assert len(t2.metadata["joint_names"]) == 31 == t2.model.home_joints.numel()
    assert all(not p.requires_grad for p in t2.model.parameters())


def test_the_action_scale_is_read_when_a_file_records_it():
    """A file's ``action_scale`` is read, and one of the wrong length or not finite and positive is refused."""
    record = {"format": 3, "joint_names": ["a", "b", "c"], "nominal_raw": [1.0], "clock_range": [40, 70],
              "context": {"center": [0.75], "scale": [0.45], "slices": {"friction": [0, 1]}},
              "standing": {"height": 0.984, "pitch": -0.05}, "control_dt": 0.02}
    assert controller_facts({**record, "action_scale": [0.3, 0.25, 0.2]})["action_scale"] == (0.3, 0.25, 0.2)
    with pytest.raises(ValueError, match=r"2 numbers for 3 joints"):
        controller_facts({**record, "action_scale": [0.3, 0.25]})
    for bad in (0.0, -0.3, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite and positive"):
            controller_facts({**record, "action_scale": [0.3, bad, 0.2]})


@needs_cuda
def test_a_hold_starts_with_the_action_that_holds_its_posture(t2, monkeypatch):
    """A hold's start holds ``(joints - home) / scale`` as both previous actions in its state and history."""
    J = t2.model.home_joints.numel()
    scale = torch.linspace(0.2, 0.35, J).tolist()  # the test's own numbers, one per joint
    monkeypatch.setattr(t2, "action_scale", tuple(scale))
    p, R, v, w, q, qd = t2.standing_pose(2)
    q = q.clone()
    q[1] += torch.linspace(-0.4, 0.4, J, device=q.device)  # row 0 at home, row 1 away from it
    state = t2.hold_start((p, R, v, w, q, qd))
    want = (q - t2.model.home_joints) / q.new_tensor(scale)
    assert not want[0].any() and want[1].abs().max() > 1.0
    assert torch.allclose(state[6], torch.cat((want, want), -1), atol=1e-6)
    history = state[7]
    assert history.shape[1] == t2.metadata["history_ticks"]
    assert torch.allclose(history[:, :, -J:], want[:, None].expand(-1, history.shape[1], -1), atol=1e-6)


@needs_cuda
@torch.no_grad()
def test_the_t2_stands_still_from_its_standing_start(t2):
    """The standing start's hold ticks leave both soles within the planner's landing pass line."""
    before = t2.model.feet(t2.standing_pose(1))[0]
    after = t2.model.feet(t2.standing_start(nominal_landing_dynamics(t2, 1, T2_LAG)).tensors[:6])[0]
    xy, yaw, still = landing_errors(after, before)
    assert still.item(), (xy.tolist(), yaw.tolist())


@needs_cuda
@torch.no_grad()
@pytest.mark.parametrize(("side", "command"), [("L", (0.20, 0.20, 0.0)), ("R", (0.20, -0.20, 0.0))])
def test_a_t2_step_passes_the_planners_landing_checks(t2, side, command):
    """A T2 step passes the planner's clock, phase and flat-landing checks."""
    context = nominal_landing_dynamics(t2, 1, T2_LAG)
    step = t2.rollout(t2.standing_start(context), side, context.new_tensor([[command]])).steps[0]
    p = step.phases
    report = {"clock": step.clock.tolist(), "xy_error": step.xy_error.tolist(), "yaw_error": step.yaw_error.tolist(),
              "deadline_height": p.deadline_height.tolist(), "support_xy": p.support_xy.tolist(),
              "support_yaw": p.support_yaw.tolist(), "hold_xy": p.hold_xy.tolist(), "hold_yaw": p.hold_yaw.tolist(),
              "landed_height": step.sole_height[:, -1].tolist(), "landed_tilt": step.sole_tilt[:, -1].tolist()}
    lo, hi = t2.clock_range
    assert lo <= step.clock.item() <= hi, report
    assert (p.deadline_ok & p.support_ok & p.hold_ok).item(), report
    assert (step.sole_height[:, -1].abs() <= 0.005).all() and (step.sole_tilt[:, -1] <= 0.05).all(), report


@needs_cuda
def test_a_context_of_the_wrong_size_is_refused(t2):
    too_short = torch.zeros(1, 38, device=t2.device)
    with pytest.raises(ValueError, match=r"134.*38"):
        t2.standing_start(too_short)
    start = t2.standing_start(nominal_landing_dynamics(t2, 1, T2_LAG))
    with pytest.raises(ValueError, match=r"134.*38"):
        t2.rollout(LandingState(start.tensors, too_short, start.history_source), "L",
                   too_short.new_tensor([[[0.20, 0.20, 0.0]]]))


@needs_cuda
@torch.no_grad()  # values only, as the planner runs the model
def test_captured_rollout_matches_eager_and_retains_prior_results():
    # A fresh eager model, since one profiled at another batch size rounds differently.
    predictor, fast = (LandingPredictor(T2_STEP.bundle, use_cuda_graph=graph) for graph in (False, True))
    ctx = nominal_landing_dynamics(predictor, 2, T2_LAG)
    commands = ctx.new_tensor([[[.12,.21,0], [.10,-.21,0]], [[.24,.21,0], [.06,-.21,0]]])
    # Warm both models past the fuser's first calls, which round differently.
    for warm in (predictor, fast):
        warm.rollout(warm.standing_start(ctx), "LR", commands)
    start = predictor.standing_start(ctx)
    assert_same_prediction(fast.standing_start(ctx), start)
    expected = predictor.rollout(start, "LR", commands)
    result = fast.rollout(start, "LR", commands)
    assert expected.steps[0].clock.unique().numel() == 2
    torch.cuda.empty_cache()  # any scratch tensor referenced by the graph must still be owned
    changed = commands.clone()
    changed[..., 0] += .01
    ctx[:, predictor.context_slices["friction"]] += .25
    other = predictor.standing_start(ctx)
    assert_same_prediction(fast.standing_start(ctx), other)
    assert_same_prediction(fast.rollout(other, "LR", changed), predictor.rollout(other, "LR", changed))
    assert_same_prediction(result, expected)


@needs_cuda
def test_chain_uses_terminal_histories_and_correct_row_clocks(t2):
    predictor, order = t2, "LR"
    context = nominal_landing_dynamics(t2, 2, T2_LAG)
    start = predictor.standing_start(context)
    sign = 1 if order == "LR" else -1
    cmd = torch.tensor(
        [[[0.12, 0.21 * sign, 0], [0.10, -0.21 * sign, 0]], [[0.24, 0.21 * sign, 0], [0.06, -0.21 * sign, 0]]],
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )
    planner_precision = torch.backends.cuda.matmul.allow_tf32
    pred = predictor.rollout(start, order, cmd)
    assert torch.backends.cuda.matmul.allow_tf32 == planner_precision
    a, b = pred.steps
    assert a.clock[0] != a.clock[1]
    torch.testing.assert_close(a.valid_ticks.sum(1), a.clock)
    torch.testing.assert_close(b.valid_ticks.sum(1), b.clock + predictor.hold_ticks)
    rows = torch.arange(len(a.clock), device=a.clock.device)
    torch.testing.assert_close(a.achieved, a.sole_trace[rows, a.clock - 1])
    assert (a.terminal.tensors[-1][:, 4] == 1).all()  # The very next issue reads the deadline's foot anchors.
    support = "LR".index(order[0])
    torch.testing.assert_close(b.reference[:, support], a.achieved[:, support])
    with prediction_precision():
        (terminal_grad,) = torch.autograd.grad(b.achieved[:, 1 - support, 0].sum(), cmd)
    assert torch.isfinite(terminal_grad).all() and (terminal_grad[:, 0, :].abs().sum(1) > 0.01).all()
    with torch.no_grad():
        first = predictor.rollout(start, order[0], cmd[:, :1], final_hold_ticks=0)
        for actual, replayed in zip(a.terminal.tensors, first.terminal.tensors, strict=True):
            torch.testing.assert_close(actual, replayed)
        single = predictor.rollout(a.terminal, order[1], cmd[:, 1:])
        # Central differences in the first command over full closed-loop predictions.
        delta = torch.zeros_like(cmd)
        delta[:, 0, 0] = 0.001
        minus = predictor.rollout(start, order, cmd - delta)
        plus = predictor.rollout(start, order, cmd + delta)
        for step, lower, upper in zip(pred.steps, minus.steps, plus.steps):
            assert torch.equal(step.clock, lower.clock) and torch.equal(step.clock, upper.clock)
        fd = (plus.steps[-1].achieved[:, 1 - support, 0] - minus.steps[-1].achieved[:, 1 - support, 0]) / 0.002
        torch.testing.assert_close(terminal_grad[:, 0, 0], fd, atol=0.02, rtol=0.03)
    torch.testing.assert_close(single.steps[0].achieved, b.achieved)
    empty = predictor.rollout(start, "", cmd[:, :0])
    assert empty.terminal is start and not empty.steps


@needs_cuda
@pytest.mark.parametrize("side", ["L", "R"])
def test_command_grid_directional_derivative_on_smooth_clocks(side, t2):
    predictor = t2
    c = torch.tensor(
        [[-0.12, 0.20, 0.03], [0.08, 0.23, -0.04], [0.15, 0.24, 0.02], [0.22, 0.26, 0.06]], device=predictor.device
    )
    sign = 1 if side == "L" else -1
    c = (c * c.new_tensor([1.0, sign, sign]))[:, None].requires_grad_()
    state = predictor.standing_start(nominal_landing_dynamics(t2, len(c), T2_LAG))
    v = c.new_tensor([0.8, -0.35 * sign, 0.2 * sign])

    def score(u):
        step = predictor.rollout(state, side, u).steps[0]
        return step.achieved[:, "LR".index(side), 0], step.clock

    with prediction_precision():
        value, clock = score(c)
        (jac,) = torch.autograd.grad(value.sum(), c)
        with torch.no_grad():
            lo, lc = score(c - 0.0007 * v)
            hi, hc = score(c + 0.0007 * v)
    smooth = (lc == clock) & (hc == clock)
    assert smooth.sum() >= 2
    torch.testing.assert_close((jac[:, 0] * v).sum(1)[smooth], ((hi - lo) / 0.0014)[smooth], rtol=0.035, atol=0.015)


@needs_cuda
@torch.no_grad()
def test_the_t2_bundle_takes_a_command_on_a_fresh_state(t2):
    """A step issued on a fresh state is taken on its first tick, with no settle before it."""
    state = t2.hold_start(t2.standing_pose(2))
    assert not state[-1].any()  # fresh: never ticked
    now = t2.model.feet(state[:6])[0]
    right = now[:, 1] - now[:, 0]  # the right sole relative to the left one
    issue = torch.cat((now.new_tensor([[1.0, 1.0]]).expand(2, -1), right + right.new_tensor([0.20, 0.0, 0.0])), -1)
    after = t2.model(state, issue, nominal_landing_dynamics(t2, 2, T2_LAG))[-1]
    assert (after[:, 0] == 1).all() and (after[:, 1] == 1).all()
    assert (after[:, 2] > 0).all() and (after[:, 3] == 0).all()  # steps_left, settle_left
