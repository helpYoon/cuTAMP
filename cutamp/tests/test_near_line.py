"""The RRT's near-line draw: the rule that pulls cuRobo's uniform samples toward the start-goal line, and each joint's
share of the uniform spread, from how far the joint moves a sole."""

import pytest
import torch

from cutamp.tests.conftest import needs_cuda

STEPS = 12


def _case(seed=0, lanes=3, slots=24, dof=7):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.rand(*shape, generator=g, dtype=torch.float64)
    lows = -1.0 - r(dof)
    highs = 1.0 + r(dof)
    inside = lambda *shape: lows + r(*shape, dof) * (highs - lows)
    shares = torch.tensor([0.06, 1.0, 0.5, 1.0, 0.013, 0.3, 1.0], dtype=torch.float64)
    return inside(lanes, slots), inside(lanes), inside(lanes), shares, lows, highs


@pytest.mark.parametrize("step", [0, 5, 11, 40])
def test_samples_follow_the_rule(step):
    """sample = line + a c (uniform - line), the line a fraction u of the way from each lane's own start to its goal,
    u the uniform sample's first coordinate scaled to its limits, a = min(1, (step + 1) / 12): inside the limits, no
    further from the line than a c range, and at full width a joint whose share is 1 is the uniform draw."""
    from cutamp.motion.near_line import near_line_samples

    uniform, starts, goals, shares, lows, highs = _case()
    out = near_line_samples(uniform, starts, goals, step, shares, lows, highs, STEPS)
    a = min(1.0, (step + 1) / STEPS)
    u = (uniform[..., :1] - lows[0]) / (highs[0] - lows[0])
    line = starts[:, None] + u * (goals - starts)[:, None]
    torch.testing.assert_close(out, line + a * shares * (uniform - line), atol=1e-6, rtol=0)
    assert out.shape == uniform.shape
    assert (out >= lows - 1e-9).all() and (out <= highs + 1e-9).all()
    assert ((out - line).abs() <= a * shares * (highs - lows) + 1e-9).all()
    assert not torch.allclose(line[0], line[1])  # each lane has its own line
    if step >= STEPS - 1:
        torch.testing.assert_close(out[..., shares == 1.0], uniform[..., shares == 1.0], atol=1e-9, rtol=0)
    else:
        assert not torch.allclose(out[..., shares == 1.0], uniform[..., shares == 1.0])


@pytest.mark.parametrize("step", [0, 5, 11])
def test_samples_follow_a_given_curve(step):
    """With a ``curve`` ``[K, D]`` between the postures the samples spread about it, not about the line: sample =
    point + a c (uniform - point), the point a fraction u of the way along the curve's rows. A row outside the limits
    counts as the limit, so every sample still lies inside them."""
    from cutamp.motion.near_line import near_line_samples

    uniform, starts, goals, shares, lows, highs = _case()
    w = torch.linspace(0, 1, 9, dtype=torch.float64)[:, None]
    curve = starts[0] + w * (goals[0] - starts[0]) + 0.3 * torch.sin(torch.pi * w)  # bowed off the line
    curve[4, 2] = highs[2] + 1.0
    out = near_line_samples(uniform, starts, goals, step, shares, lows, highs, STEPS, curve)
    a = min(1.0, (step + 1) / STEPS)
    x = (uniform[..., 0] - lows[0]) / (highs[0] - lows[0]) * 8
    k = x.floor().long().clamp(max=7)
    inside = torch.minimum(torch.maximum(curve, lows), highs)
    point = inside[k] + (x - k)[..., None] * (inside[k + 1] - inside[k])
    torch.testing.assert_close(out, point + a * shares * (uniform - point), atol=1e-9, rtol=0)
    assert (out >= lows - 1e-9).all() and (out <= highs + 1e-9).all()
    assert ((out - point).abs() <= a * shares * (highs - lows) + 1e-9).all()
    assert not torch.allclose(out, near_line_samples(uniform, starts, goals, step, shares, lows, highs, STEPS))


def test_start_equal_to_goal():
    """The line of a query that goes nowhere is its start: the samples spread about it."""
    from cutamp.motion.near_line import near_line_samples

    uniform, starts, _, shares, lows, highs = _case(1)
    out = near_line_samples(uniform, starts, starts, 2, shares, lows, highs, STEPS)
    torch.testing.assert_close(out, starts[:, None] + 0.25 * shares * (uniform - starts[:, None]), atol=1e-9, rtol=0)


@needs_cuda
@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_shares_come_from_the_soles(robot):
    """c = min(1, sole width / (lever range)): an arm joint moves no sole and keeps the uniform spread; the trunk's
    x moves a sole metre for metre; a hip pitch swings the sole on the whole leg; left and right agree."""
    from curobo.types import DeviceCfg

    from cutamp.motion.near_line import sole_shares
    from cutamp.robots import load_model
    from cutamp.robots.curobo import get_kinematics

    model = load_model(robot)
    kin = get_kinematics(model, DeviceCfg())
    lows, highs = kin.get_joint_limits().position
    shares = sole_shares(kin, model, lows, highs)
    names = [n.lower() for n in model.joint_names]
    assert shares.shape == (len(names),)
    assert (shares > 0).all() and (shares <= 1).all()
    arms = list(range(*model.left_arm.indices(len(names)))) + list(range(*model.right_arm.indices(len(names))))
    assert (shares[arms] == 1.0).all()
    x = names.index("base_j_x")
    assert shares[x].item() == pytest.approx(model.sole_box[1] / (highs[x] - lows[x]).item(), abs=1e-3)
    hips = [i for i, n in enumerate(names) if "hip_pitch" in n]
    assert len(hips) == 2 and (shares[hips] < 0.1).all()
    left = [i for i, n in enumerate(names) if n.startswith("left_") and i not in arms]
    right = [names.index(names[i].replace("left_", "right_", 1)) for i in left]
    assert left
    torch.testing.assert_close(shares[left], shares[right], atol=1e-3, rtol=0)


@pytest.fixture(scope="module")
def t2_planner():
    """``(model, soles, planner)``: the T2's motion planner as the product builds it, without CUDA graphs."""
    from cutamp.tests.test_zmp_cost import _planner

    return _planner("t2", use_cuda_graph=False)


@needs_cuda
def test_planner_draws_near_the_line(t2_planner):
    """The built planner's RRT draws by the rule: for a query that starts and ends at home, a first-step sample is
    no further from home than a twelfth of each joint's share of its range, and at the last nominal step an arm
    joint is spread over its limits as cuRobo draws it."""
    from cutamp.motion.near_line import sole_shares

    model, _, planner = t2_planner
    rrt = planner.graph_planner
    lows, highs = rrt.resources.action_bound_lows, rrt.resources.action_bound_highs
    shares = sole_shares(rrt.resources.kinematics, model, lows, highs)
    home = torch.tensor(model.home, device=lows.device, dtype=lows.dtype)[None]
    reach = shares * (highs - lows)
    first = rrt._generate_proposal_batch(1, home, home, 0)
    assert first.shape[0] == 1 and first.shape[-1] == len(model.joint_names)
    assert ((first - home).abs() <= reach / rrt.config.max_iterations + 1e-6).all()
    last = rrt._generate_proposal_batch(1, home, home, rrt.config.max_iterations - 1)
    arm = model.left_arm.start
    assert ((last - home).abs() <= reach + 1e-6).all()
    assert (last[..., arm] - home[..., arm]).abs().max() > 0.25 * (highs - lows)[arm]


@needs_cuda
def test_a_planning_call_draws_around_the_curve_it_is_given(t2_planner):
    """``plan_cspace(..., around=path)`` has the RRT draw about ``path``'s postures (here home with the left elbow
    0.4 rad off, toward the middle of its range, where the query's own line is home): a first-step sample is within
    a twelfth of each joint's reach of that curve. A call without one draws about the line again."""
    from curobo.types import JointState

    from cutamp.motion.near_line import sole_shares

    model, _, planner = t2_planner
    rrt, names = planner.graph_planner, list(model.joint_names)
    lows, highs = rrt.resources.action_bound_lows, rrt.resources.action_bound_highs
    reach = sole_shares(rrt.resources.kinematics, model, lows, highs) * (highs - lows) / rrt.config.max_iterations
    home = torch.tensor(model.home, device=lows.device, dtype=lows.dtype)[None]
    rest = JointState.from_position(home.clone(), joint_names=names)
    bent = home.repeat(5, 1)
    elbow = model.left_arm.start + 3
    bent[:, elbow] += 0.4 * torch.sign((lows + highs)[elbow] / 2 - home[0, elbow])
    assert reach[elbow] < 0.2  # so a sample near one curve is not near the other
    try:
        planner.plan_cspace(rest, rest, max_attempts=1, around=JointState.from_position(bent, joint_names=names))
        first = rrt._generate_proposal_batch(1, home, home, 0)
        assert ((first - bent[:1]).abs() <= reach + 1e-6).all()
        planner.plan_cspace(rest, rest, max_attempts=1)
        first = rrt._generate_proposal_batch(1, home, home, 0)
        assert ((first - home).abs() <= reach + 1e-6).all()
    finally:
        planner._reset_graph_telemetry()


@needs_cuda
def test_a_planning_call_whose_rrt_finds_no_path_solves_twice_and_stops(t2_planner):
    """A segment no path or timing balances, with an RRT made to report no path: of the planning call's five tries the
    first solves from the straight line, the second searches once and solves from the straight-line seeds cuRobo
    gives a lane without a path, and the other three are skipped. The next planning call searches again."""
    from cutamp.tests.test_zmp_cost import _plan_unbalanceable

    model, soles, planner = t2_planner
    rrt, solver, searches, solves = planner.graph_planner, planner.trajopt_solver, [], []
    own_find, own_solve = rrt.find_path, solver.solve_cspace

    def no_path(*args, **kwargs):
        result = own_find(*args, **kwargs)
        result.success[:] = False
        searches.append(1)
        return result

    def solve(*args, **kwargs):
        solves.append(1)
        return own_solve(*args, **kwargs)

    rrt.find_path, solver.solve_cspace = no_path, solve
    try:
        result = _plan_unbalanceable(planner, model, soles, max_attempts=5)
        assert result is None or not bool(result.success.any())
        assert (len(searches), len(solves), planner._last_planning_attempts) == (1, 2, 5)
        _plan_unbalanceable(planner, model, soles, max_attempts=2)
        assert len(searches) == 2
    finally:
        rrt.find_path, solver.solve_cspace = own_find, own_solve
        planner._reset_graph_telemetry()

