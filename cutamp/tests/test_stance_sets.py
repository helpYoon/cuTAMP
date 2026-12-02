"""Stance sets: the sole pairs a plan's steps could have produced, drawn by one routine for the search and the
sampler."""

from types import SimpleNamespace

import torch

from cutamp.sampling import steps
from cutamp.sampling.steps import STANCE_DRAWS, StanceSet, entering, plan_stances, step_draws, stepped
from cutamp.stepping.landing_predictor import intended_pair
from cutamp.robots.t1 import REAL_LEGS
from cutamp.stepping.stance import rel_pose
from cutamp.stepping.step_bound import planner_step_bound, travel
from cutamp.stepping.step_set import rho

F64 = torch.float64
STEP = REAL_LEGS.step
HOME = torch.tensor([[[0.0, 0.10, 0.0], [0.0, -0.10, 0.0]]], dtype=F64)
FOOT_HALF = torch.tensor([0.112434, 0.05, 0.02183], dtype=F64)
NEAR, FAR, STILL = (0.12, 0.20, 0.0), (0.24, 0.20, 0.0), (0.0, 0.20, 0.0)  # STILL moves the sole 0 m: not a legal step


def fixed(commands, picks=None):
    """A stand-in for ``step_draws``: these commands, each from the pair its number in ``picks`` chooses (default 0)."""
    c = torch.tensor(commands, dtype=F64).reshape(-1, 3)
    p = torch.zeros(len(c), dtype=F64) if picks is None else torch.tensor(picks, dtype=F64)
    return lambda seed, index, facts: (c, p)


def pad(xy, half=(0.03, 0.03)):
    """A scene of one 1 cm tall pad on the floor centred at ``xy``."""
    box = torch.eye(4, dtype=F64)
    box[:2, 3] = torch.tensor(xy, dtype=F64)
    box[2, 3] = 0.005
    return box[None, None], torch.tensor([[*half, 0.005]], dtype=F64)


def test_a_steps_draws_follow_the_seed_and_the_steps_number_alone():
    torch.manual_seed(7)
    commands, picks = step_draws(11, 3, STEP)
    after = torch.rand(4)  # torch's own stream, which the draw must not touch
    assert (commands.shape == (STANCE_DRAWS, 3) and picks.shape == (STANCE_DRAWS,)
            and commands.dtype == picks.dtype == F64)
    lo = torch.tensor([-STEP.x_max, STEP.y_range[0], STEP.yaw_range[0]], dtype=F64)
    hi = torch.tensor([STEP.x_max, STEP.y_range[1], STEP.yaw_range[1]], dtype=F64)
    assert ((commands >= lo) & (commands <= hi)).all() and ((picks >= 0) & (picks < 1)).all()
    torch.manual_seed(99)  # a reseed in between changes nothing
    assert torch.equal(step_draws(11, 3, STEP)[0], commands) and torch.equal(step_draws(11, 3, STEP)[1], picks)
    assert not torch.equal(step_draws(11, 4, STEP)[0], commands)
    assert not torch.equal(step_draws(12, 3, STEP)[0], commands)
    torch.manual_seed(7)
    assert torch.equal(torch.rand(4), after)


def test_a_step_keeps_the_legal_draws_and_records_their_commands(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, STILL, FAR]))
    out = stepped(StanceSet.start(HOME), "L", 0, 0, None, FOOT_HALF, REAL_LEGS)
    assert len(out) == 2 and out.paths.tolist() == [[list(NEAR)], [list(FAR)]]
    assert torch.allclose(out.pairs[:, 0], torch.tensor([[0.12, 0.10, 0.0], [0.24, 0.10, 0.0]], dtype=F64))
    assert torch.equal(out.pairs[:, 1], HOME[:, 1].expand(2, -1))  # the planted sole stays


def test_a_right_step_is_the_mirror_image_and_extends_the_path(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR]))
    one = stepped(StanceSet.start(HOME), "L", 0, 0, None, FOOT_HALF, REAL_LEGS)
    both = stepped(one, "R", 0, 1, None, FOOT_HALF, REAL_LEGS)
    assert both.paths.tolist() == [[list(NEAR), list(NEAR)]]  # both in the left-swing convention
    assert torch.allclose(both.pairs[0, 1], torch.tensor([0.24, -0.10, 0.0], dtype=F64))


def test_each_draw_takes_the_pair_its_number_picks(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, FAR]))
    two = stepped(StanceSet.start(HOME), "L", 0, 0, None, FOOT_HALF, REAL_LEGS)  # pair 0 came by NEAR, pair 1 by FAR
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, NEAR, NEAR], picks=[0.0, 0.49, 0.5]))
    out = stepped(two, "R", 0, 1, None, FOOT_HALF, REAL_LEGS)
    assert out.paths[:, 0].tolist() == [list(NEAR), list(NEAR), list(FAR)]  # floor(pick x 2): 0, 0, 1


def test_a_landing_on_an_object_is_dropped(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, FAR]))
    out = stepped(StanceSet.start(HOME), "L", 0, 0, pad((0.30, 0.10)), FOOT_HALF, REAL_LEGS)  # under FAR's sole only
    assert out.paths.tolist() == [[list(NEAR)]]


def test_pairs_entering_a_gap_must_be_clear_of_its_scene():
    ahead = HOME + torch.tensor([0.5, 0.0, 0.0], dtype=F64)
    stances = StanceSet.start(torch.cat((HOME, ahead)))
    out = entering(stances, pad((0.5, 0.10)), FOOT_HALF)  # under the second pair's left sole
    assert len(out) == 1 and torch.equal(out.pairs, HOME) and len(entering(stances, None, FOOT_HALF)) == 2


def test_an_empty_set_stays_empty(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([STILL]))
    none = stepped(StanceSet.start(HOME), "L", 0, 0, None, FOOT_HALF, REAL_LEGS)
    assert len(none) == 0 and none.paths.shape == (0, 1, 3)
    assert len(stepped(none, "R", 0, 1, None, FOOT_HALF, REAL_LEGS)) == 0
    assert len(entering(none, pad((0, 0)), FOOT_HALF)) == 0


def test_the_real_draw_gives_only_legal_landings():
    out = stepped(StanceSet.start(HOME), "L", 5, 0, None, FOOT_HALF, REAL_LEGS)
    bound, c = planner_step_bound(REAL_LEGS, torch.device("cpu"), F64), out.paths[:, 0]
    moved = travel(rel_pose(HOME[:, 1], HOME[:, 0]).expand(len(c), -1), c, rho(REAL_LEGS))
    assert 0 < len(out) < STANCE_DRAWS
    assert ((bound.g(c, torch.ones(len(c), dtype=torch.bool)) <= 0) & (moved >= STEP.travel[0])
            & (moved <= STEP.travel[1])).all()
    assert torch.equal(out.pairs, intended_pair(HOME.expand(len(c), -1, -1), 0, c))


def test_the_scene_leaves_out_the_objects_named():
    block = SimpleNamespace(name="block", dims=(0.1, 0.1, 0.1))
    table = SimpleNamespace(name="pad", dims=(0.2, 0.2, 0.02))
    world = SimpleNamespace(movables=[block], statics=[table], get_object_pose=lambda obj: torch.eye(4, dtype=F64))
    assert steps.foot_scene(world, {}, {}, 1)[0].shape == (1, 2, 4, 4)
    boxes, halves = steps.foot_scene(world, {}, {}, 1, skip=("block",))
    assert boxes.shape == (1, 1, 4, 4) and halves.tolist() == [[0.1, 0.1, 0.01]]


def test_the_plans_set_is_built_gap_by_gap(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, FAR]))
    far_only = lambda pairs: pairs[:, 0, 0] > 0.2  # keeps the pairs whose left sole landed by FAR
    out = plan_stances(HOME, ("L", "R"), [far_only, None], [None, None], FOOT_HALF, 0, REAL_LEGS)
    assert out.paths.tolist() == [[list(FAR), list(NEAR)], [list(FAR), list(FAR)]]


def test_pairs_entering_a_later_gap_must_be_clear_of_its_scene(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, FAR]))
    under_far = pad((0.30, 0.10))  # under the left sole where FAR put it; in the second gap's scene only
    out = plan_stances(HOME, ("L", "R"), [None, None], [None, under_far], FOOT_HALF, 0, REAL_LEGS)
    assert out.paths[:, 0].tolist() == [list(NEAR), list(NEAR)]  # FAR's pair may not enter the second gap
    # No step in the second gap: no test there.
    assert len(plan_stances(HOME, ("L", ""), [None, None], [None, under_far], FOOT_HALF, 0, REAL_LEGS)) == 2


def test_the_sampler_rebuilds_the_set_the_search_ended_on():
    from cutamp.sampling.plan import reaching_set
    from cutamp.task_planning.astar import astar
    from cutamp.tests.test_step_task import make

    task = make(block=(0.45, 0.0, 0.55), seed=3)
    plan = next(astar(task))
    assert plan.g >= 1 and len(plan.stances) > 1
    proposal = SimpleNamespace(skeleton=plan.extract_solution(), orders=plan.foot_orders(), targets=plan.targets(),
                               reach=plan.reach_answers(),
                               landing_options=task.options, seed=3)
    torch.manual_seed(99)  # a reseed between the two stages changes nothing
    again = reaching_set(proposal, task.world, task.foot_half)
    assert torch.equal(again.pairs, plan.stances.pairs) and torch.equal(again.paths, plan.stances.paths)


def test_the_search_hands_the_sampler_its_seed_and_the_sampler_rebuilds_its_sets():
    """End to end through ``plan_search``, with plans whose steps fall in two gaps."""
    from itertools import islice

    from cutamp.domain import t1_domain
    from cutamp.sampling.plan import reaching_set
    from cutamp.task_planning.astar import astar
    from cutamp.task_planning.plan_search import plan_search
    from cutamp.tests.test_step_task import make

    seed, scene = 5, dict(block=(0.45, 0.0, 0.55), table=(0.0, 0.45, 0.55))
    task = make(**scene, seed=seed)
    plans = list(islice(plan_search(task.options, task.world, t1_domain.all_t1_operators, HOME[0], admitted={},
                                    seed=seed), 3))
    nodes = list(islice(astar(make(**scene, seed=seed)), len(plans)))  # the search's own nodes, in the same order
    assert any(sum(order != "none" for order in plan.orders) == 2 for plan in plans)
    torch.manual_seed(99)  # a reseed between the search and the rebuild changes nothing
    for plan, node in zip(plans, nodes):
        assert plan.seed == seed and [op.name for op in plan.skeleton] == [op.name for op in node.extract_solution()]
        again = reaching_set(plan, task.world, task.foot_half)
        assert len(again) == plan.pairs[-1]
        assert torch.equal(again.pairs, node.stances.pairs) and torch.equal(again.paths, node.stances.paths)
