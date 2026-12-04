import os
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from cutamp.robots.t1 import REAL_LEGS
from cutamp.robots.t2 import T2_STEP
from cutamp.stepping.landing_predictor import (
    FORMAT_2,
    LandingPredictor,
    LandingState,
    controller_facts,
    landing_errors,
    nominal_landing_dynamics,
    prediction_precision,
)
from cutamp.tests.conftest import needs_cuda

LANDING_BUNDLE = REAL_LEGS.step.bundle  # the T1's
T2_BUNDLE = T2_STEP.bundle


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
def predictor():
    bundle = Path(os.environ.get("CUTAMP_LANDING_BUNDLE", LANDING_BUNDLE))
    return LandingPredictor(bundle)


@pytest.fixture(scope="module")
def t2():
    return LandingPredictor(T2_BUNDLE)


# The T2 planner's actuator delay in physics steps (the file's nominal_raw keeps bfm_wm's evaluation delay, 4)
T2_LAG = T2_STEP.lag


@needs_cuda
def test_the_t2_file_loads_with_its_own_facts(t2):
    assert t2.metadata["format"] == 3
    assert t2.context_dim == 134 and t2.clock_range == (40, 70)
    assert len(t2.metadata["joint_names"]) == 31 == t2.model.home_joints.numel()


def test_the_action_scale_is_read_when_a_file_records_it():
    """A file's ``action_scale`` (rad per action unit, one per joint) is the predictor's; a file without it gives
    None; one of the wrong length, or with a number that is not finite and positive, is refused."""
    record = {**FORMAT_2, "format": 3, "joint_names": ["a", "b", "c"]}
    assert controller_facts(record)["action_scale"] is None
    assert controller_facts({"format": 2, "joint_names": ["a", "b", "c"]})["action_scale"] is None
    assert controller_facts({**record, "action_scale": [0.3, 0.25, 0.2]})["action_scale"] == (0.3, 0.25, 0.2)
    with pytest.raises(ValueError, match=r"2 numbers for 3 joints"):
        controller_facts({**record, "action_scale": [0.3, 0.25]})
    for bad in (0.0, -0.3, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite and positive"):
            controller_facts({**record, "action_scale": [0.3, bad, 0.2]})


@needs_cuda
def test_a_hold_starts_with_the_action_that_holds_its_posture(t2, monkeypatch):
    """With an action scale, both previous actions of a hold's start are ``(joints - home) / scale`` (the last
    targets were on the posture), in the state and in the newest-action columns of its observation history: zero at
    the home joints, as without one, and not zero away from them."""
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
def test_a_hold_without_an_action_scale_starts_with_zero_previous_actions(t2, monkeypatch):
    """A file that records no action scale cannot form the holding action: its holds start as they always did."""
    monkeypatch.setattr(t2, "action_scale", None)
    p, R, v, w, q, qd = t2.standing_pose(1)
    state = t2.hold_start((p, R, v, w, q + 0.3, qd))
    assert not state[6].any() and not state[7][:, :, -q.shape[1]:].any()


@needs_cuda
@torch.no_grad()
def test_the_t2_stands_still_from_its_standing_start(t2):
    """The 50 hold ticks of the standing start leave both soles where the standing pose put them (bfm_wm's start:
    trunk at 0.984 m, pitched back 0.05 rad), within the planner's own landing pass line (2 cm, 1 deg)."""
    before = t2.model.feet(t2.standing_pose(1))[0]
    after = t2.model.feet(t2.standing_start(nominal_landing_dynamics(t2, 1, T2_LAG)).tensors[:6])[0]
    xy, yaw, still = landing_errors(after, before)
    assert still.item(), (xy.tolist(), yaw.tolist())


@needs_cuda
@torch.no_grad()
@pytest.mark.parametrize(("side", "command"), [("L", (0.20, 0.20, 0.0)), ("R", (0.20, -0.20, 0.0))])
def test_a_t2_step_passes_the_planners_landing_checks(t2, side, command):
    """What the planner asks of a step (validate_step_geometry): the clock accepts it, its phases pass under the
    predictor's own LandingProfile, and the landed soles are on the floor and flat. The planner judges no distance
    from the command (tracking_ok gates only the preparatory HOLD), so the error is in the message only."""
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
    t1_sized = torch.zeros(1, 38, device=t2.device)
    with pytest.raises(ValueError, match=r"134.*38"):
        t2.standing_start(t1_sized)
    start = t2.standing_start(nominal_landing_dynamics(t2, 1, T2_LAG))
    with pytest.raises(ValueError, match=r"134.*38"):
        t2.rollout(LandingState(start.tensors, t1_sized, start.history_source), "L",
                   t1_sized.new_tensor([[[0.20, 0.20, 0.0]]]))


@needs_cuda
@torch.no_grad()
@torch.no_grad()  # values only, as the planner runs the model
def test_captured_rollout_matches_eager_and_retains_prior_results(predictor):
    bundle = Path(os.environ.get("CUTAMP_LANDING_BUNDLE", LANDING_BUNDLE))
    fast = LandingPredictor(bundle, use_cuda_graph=True)
    ctx = torch.zeros(2, 38, device="cuda")
    ctx[:, -5:] = -1
    commands = ctx.new_tensor([[[.12,.21,0], [.10,-.21,0]], [[.24,.21,0], [.06,-.21,0]]])
    # TorchScript's fuser compiles during a model's first calls, which round differently from every later one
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
    ctx[:, 0] += .25
    other = predictor.standing_start(ctx)
    assert_same_prediction(fast.standing_start(ctx), other)
    assert_same_prediction(fast.rollout(other, "LR", changed), predictor.rollout(other, "LR", changed))
    assert_same_prediction(result, expected)


@needs_cuda
def test_reference_single_step_and_nonsettled_precision_pass(predictor):
    context = torch.zeros(1, 38, device="cuda")
    context[:, 0] = (1.0 - 0.75) / 0.45
    context[:, -5:] = -1.0  # two actuator-lag substeps
    start = predictor.standing_start(context)
    commands = torch.tensor([[[0.12, 0.21, 0]]], device="cuda", requires_grad=True)
    out = predictor.rollout(start, "L", commands)
    step = out.steps[0]
    assert out.tracking_ok.tolist() == [True]
    assert step.clock.tolist() == [46]
    # Independent eager bfm_wm/Python 3.13 evaluation of this fixture in paired-model.json.
    expected = commands.new_tensor([[[0.1539695, 0.0938335, 0.0220075], [0.0423440, -0.1177292, 0.0288627]]])
    torch.testing.assert_close(step.achieved, expected, rtol=0, atol=2e-5)
    (grad,) = torch.autograd.grad(step.achieved[0, 0, 0], commands)
    torch.testing.assert_close(grad[0, 0], commands.new_tensor([0.899625, -0.016141, 0.011681]), rtol=0.006, atol=3e-4)
    assert all(not p.requires_grad for p in predictor.model.parameters())


@needs_cuda
def test_chain_uses_terminal_histories_and_correct_row_clocks(predictor):
    order = "LR"  # the mirrored order ran the same checks
    context = torch.zeros(2, 38, device="cuda")
    context[:, 0] = (1.0 - 0.75) / 0.45
    context[:, -5:] = -1.0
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
        # Perturb only the first command. Recompute complete closed-loop predictions for both sides.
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
    assert empty.terminal is start and empty.tracking_ok.all()


@needs_cuda
def test_fresh_prediction_for_the_ranked_floor_pick(predictor):
    from cutamp.robots.t1 import REAL_LEGS
    from cutamp.task_planning.landing_options import TargetRegion, load_landing_options

    search, _ = load_landing_options(REAL_LEGS)
    target = TargetRegion("left", (0.48, 0.18, 0.025), (0.05,) * 3, solid_pick=True)
    from types import SimpleNamespace

    command = (0.24, 0.21, 0.0)  # a left step that brings the floor pick into reach
    stance = np.array([[search.home[1][0] + 0.24, search.home[1][1] + 0.21, 0.0], search.home[1]])
    assert search.reaches(stance[None], target)[0]
    edge = SimpleNamespace(order="L", commands=(command,))
    dynamics = torch.zeros(1, 38, device=predictor.device)
    dynamics[:, 0] = (1.0 - 0.75) / 0.45
    dynamics[:, -5:] = 1.0  # 8 physics ticks of actuator lag
    with torch.no_grad():
        start = predictor.standing_start(dynamics)
        commands = torch.tensor([edge.commands], device=predictor.device)
        prediction = predictor.rollout(start, edge.order, commands)
        assert prediction.tracking_ok.item()
        assert predictor.rollout(start, "", commands[:, :0]).terminal is start


@needs_cuda
def test_importing_external_history_into_fresh_module_preserves_command_jacobian(predictor):
    """A public planner run may construct its own predictor after an observation packet was prepared."""
    independent = LandingPredictor(Path(os.environ.get("CUTAMP_LANDING_BUNDLE", LANDING_BUNDLE)))
    context = torch.zeros(1, 38, device=predictor.device)
    context[:, 0] = 0.25 / 0.45
    context[:, -5:] = -1.0
    observed = predictor.standing_start(context)
    u = context.new_tensor([[[0.12, 0.21, 0.0]]]).requires_grad_()
    with prediction_precision():
        out = independent.rollout(observed, "L", u)
        (derivative,) = torch.autograd.grad(out.steps[0].achieved[0, 0, 0], u)
    delta = torch.zeros_like(u)
    delta[:, :, 0] = 0.001
    with torch.no_grad():
        left = independent.rollout(observed, "L", u - delta)
        right = independent.rollout(observed, "L", u + delta)
    fd = (right.steps[0].achieved[0, 0, 0] - left.steps[0].achieved[0, 0, 0]) / 0.002
    torch.testing.assert_close(derivative[0, 0, 0], fd, atol=0.004, rtol=0.008)
    torch.testing.assert_close(derivative[0, 0], u.new_tensor([0.899625, -0.016141, 0.011681]), rtol=0.006, atol=0.0003)


@needs_cuda
@pytest.mark.parametrize("side", ["L", "R"])
def test_command_grid_directional_derivative_on_smooth_clocks(side, predictor):
    c = torch.tensor(
        [[-0.12, 0.20, 0.03], [0.08, 0.23, -0.04], [0.15, 0.24, 0.02], [0.22, 0.26, 0.06]], device=predictor.device
    )
    sign = 1 if side == "L" else -1
    c = (c * c.new_tensor([1.0, sign, sign]))[:, None].requires_grad_()
    d = c.new_zeros(len(c), 38)
    d[:, 0] = 0.25 / 0.45
    d[:, -5:] = -1
    state = predictor.standing_start(d)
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
