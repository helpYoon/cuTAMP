"""The RRT's near-line draw: the rule that pulls cuRobo's uniform samples toward the start-goal line, and each joint's
share of today's spread, from how far the joint moves a sole."""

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


def test_start_equal_to_goal():
    """The line of a query that goes nowhere is its start: the samples spread about it."""
    from cutamp.motion.near_line import near_line_samples

    uniform, starts, _, shares, lows, highs = _case(1)
    out = near_line_samples(uniform, starts, starts, 2, shares, lows, highs, STEPS)
    torch.testing.assert_close(out, starts[:, None] + 0.25 * shares * (uniform - starts[:, None]), atol=1e-9, rtol=0)


@needs_cuda
@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_shares_come_from_the_soles(robot):
    """c = min(1, sole width / (lever range)): an arm joint moves no sole and keeps today's spread; the trunk's x
    moves a sole metre for metre; a hip pitch swings the sole on the whole leg; left and right agree."""
    from curobo.types import DeviceCfg

    from cutamp.motion.near_line import sole_shares
    from cutamp.robots import load_model
    from cutamp.robots.t1 import get_t1_kinematics

    model = load_model(robot)
    kin = get_t1_kinematics(model, DeviceCfg())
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
def test_the_built_planner_reuses_a_pathless_rrt_calls_seeds(t2_planner):
    """With an RRT made to report no path, the second seed request of a planning call searches nothing and returns
    the first one's seeds, which are what cuRobo's own second pathless call fits."""
    from curobo.types import JointState

    model, _, planner = t2_planner
    rrt, searches = planner.graph_planner, []
    own_find = rrt.find_path

    def no_path(*args, **kwargs):
        result = own_find(*args, **kwargs)
        result.success[:] = False
        searches.append(1)
        return result

    names = list(planner.trajopt_solver.joint_names)
    home = torch.tensor(model.home, device=rrt.resources.action_bound_lows.device)[None]
    start = JointState.from_position(home.clone(), joint_names=names)
    goals = home.repeat(planner.trajopt_solver.config.num_seeds, 1)[None]
    goals[..., names.index(model.joint_names[model.left_arm.start])] += 0.5
    rrt.find_path = no_path
    try:
        planner._reset_graph_telemetry()
        first = planner._get_graph_seed_trajectories(start, goals).clone()
        again = planner._get_graph_seed_trajectories(start, goals)
        assert len(searches) == 1 and torch.equal(again, first)
        fresh = type(planner)._get_graph_seed_trajectories(planner, start, goals)  # cuRobo's own, asked again
        assert len(searches) == 2 and torch.equal(fresh, first)
    finally:
        rrt.find_path = own_find
        planner._reset_graph_telemetry()

