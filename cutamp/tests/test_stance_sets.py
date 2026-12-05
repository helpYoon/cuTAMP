"""Stance sets: the sole pairs a plan's steps could have produced, drawn by one routine for the search and the
sampler."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cutamp.sampling import steps
from cutamp.sampling.steps import STANCE_DRAWS, StanceSet, entering, plan_stances, step_draws, stepped
from cutamp.stepping.landing_predictor import intended_pair
from cutamp.robots.t1 import REAL_LEGS
from cutamp.stepping.stance import rel_pose
from cutamp.task_planning.landing_options import reach_distance
from cutamp.stepping.step_bound import planner_step_bound, travel
from cutamp.stepping.step_set import rho
from cutamp.tests.conftest import needs_cuda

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


def test_the_sampler_keeps_every_landing_that_reaches_as_the_search_did():
    from cutamp.sampling.plan import reaching_set
    from cutamp.task_planning.astar import astar
    from cutamp.tests.test_step_task import make

    scene = dict(block=(0.45, 0.0, 0.55), seed=2)
    everything = next(astar(make(**scene)))
    task = make(**scene, comfort=0.30)  # some of the landings that reach are beyond the region
    plan = next(astar(task))
    assert plan.foot_orders() == everything.foot_orders() and len(plan.stances) == len(everything.stances) > 1
    assert plan.long_reaches == 0
    pairs, one = plan.stances.pairs.numpy(), np.array([True])
    reaches = [reach_distance(pairs[i:i + 1], plan.targets()[-1], one, task.world.model.comfort) for i in range(len(pairs))]
    assert min(reaches) <= 0.30 < max(reaches)
    proposal = SimpleNamespace(skeleton=plan.extract_solution(), orders=plan.foot_orders(), targets=plan.targets(),
                               reach=plan.reach_answers(), landing_options=task.options, seed=2)
    again = reaching_set(proposal, task.world, task.foot_half)
    assert torch.equal(again.pairs, plan.stances.pairs) and torch.equal(again.paths, plan.stances.paths)


def test_a_candidates_own_path_test_asks_the_map_for_reach(monkeypatch):
    from cutamp.sampling import plan as sampling
    from cutamp.task_planning.astar import astar
    from cutamp.tests.test_step_task import make

    task = make(block=(0.45, 0.0, 0.55), seed=3, comfort=0.30)
    plan = next(astar(task))
    proposal = SimpleNamespace(skeleton=plan.extract_solution(), orders=plan.foot_orders(), targets=plan.targets(),
                               reach=plan.reach_answers(), landing_options=task.options, seed=3)
    asked = []
    monkeypatch.setattr(sampling, "pick_pools", lambda *a: {})
    monkeypatch.setattr(sampling, "choose_grasps", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(sampling, "sample_grasps_and_placements", lambda *a: ({}, [{}] * 2, None, [{}] * 2))
    monkeypatch.setattr(sampling, "foot_scene", lambda *a, **k: None)
    monkeypatch.setattr(sampling, "draw_step_paths", lambda orders, incoming, reach, *a, **k:
                        (asked.extend(reach), ([None] * len(orders), {}))[1])
    sampling.sample_plan(proposal, task.world, 1, settle=lambda *a: None, tol=None)
    assert len(plan.stances) > 1 and asked[0](plan.stances.pairs.numpy()).all()  # every stance the search kept
    assert not asked[0](task.initial_node.stances.pairs.numpy()).any()  # home does not reach the block


def test_the_search_hands_the_sampler_its_seed_and_the_sampler_rebuilds_its_sets():
    """End to end through ``plan_search``, with plans whose steps fall in two gaps."""
    from itertools import islice

    from cutamp.domain import t1_domain
    from cutamp.sampling.plan import reaching_set
    from cutamp.task_planning.astar import astar
    from cutamp.task_planning.plan_search import plan_search
    from cutamp.tests.test_step_task import make

    seed, scene = 5, dict(block=(0.45, 0.0, 0.55), table=(0.25, 0.40, 0.55))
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


@needs_cuda
@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_the_squat_seeds_stand_on_the_floor(robot):
    """Every start of the step set's builder, home and the three squats, stands both soles flat on the floor. On the T1
    the squats' joints are the typed rule's (knee k, hip and ankle pitch -k/2); their heights, now computed, are printed
    beside the typed ones they replace (not asserted: those put the soles under the floor)."""
    from curobo.kinematics import Kinematics

    from cutamp.robots import get_kinematics, load_model
    from cutamp.stepping.step_set import _STARTS, _Legs
    from cutamp.utils.common import sole_matrices, strict_fp32

    model = load_model(robot)
    with strict_fp32():  # as the builder runs
        rb = _Legs(model, Kinematics(get_kinematics(model).config, compute_com=True, compute_jacobian=True))
        q = torch.cat([rb.seeds(2, kind) for kind in _STARTS])
        soles = sole_matrices(rb.fk(q).tool_poses, model.sole_frames, len(q))  # [8, 2, 4, 4]
    tilt = torch.asin(soles[..., :2, 2].norm(dim=-1).clamp(max=1.0))  # the sole's z axis from the world's
    assert tilt.amax() < 1e-3 and soles[..., 2, 3].abs().amax() < 1e-4
    if robot == "t1":
        z = rb.i["base_j_z"]
        for kind, (knee, typed_z) in {"squat1": (0.6, 0.57), "squat2": (1.0, 0.46), "squat3": (1.4, 0.36)}.items():
            typed = rb.home.clone()
            for side in ("Left", "Right"):
                typed[[rb.i[f"{side}_Hip_Pitch"], rb.i[f"{side}_Knee_Pitch"], rb.i[f"{side}_Ankle_Pitch"]]] = (
                    torch.tensor([-knee / 2, knee, -knee / 2], device=typed.device))
            seed = rb.seeds(1, kind)[0]
            typed[z] = seed[z]
            print(f"T1 {kind}: base_j_z {seed[z].item():.4f} m computed, {typed_z} typed; the other joints differ "
                  f"from the typed rule's by at most {(seed - typed).abs().amax().item():.1e}")
            assert torch.allclose(seed, typed, rtol=0.0, atol=1e-6)


def test_the_t2s_step_set_holds_its_home_stance_and_its_step_range_partly():
    """The T2's step set loads (built from the tree's model files) and holds the T2's home stance at least
    ``STEP_KIN_MARGIN`` inside for a swing of either foot, as the step bound reads it; home is inside the step range
    too. The share of the step range the bound allows is printed, not asserted."""
    from cutamp.robots.t2 import load_t2
    from cutamp.stepping.step_bound import StepBound, sole_half, step_range
    from cutamp.stepping.step_set import _facts, load_step_set

    model = load_t2()
    facts = model.step
    bound = StepBound(load_step_set(model), model, torch.device("cpu"), F64)
    home = torch.tensor([[0.0, _facts(model)["home_width"], 0.0]], dtype=F64)
    left = torch.ones(1, dtype=torch.bool)
    assert bound.g(home, left).item() <= 0 and step_range(home, facts, sole_half(model), rho(model)).item() <= 0
    axes = (torch.linspace(-facts.x_max, facts.x_max, 44, dtype=F64),
            torch.linspace(*facts.y_range, 24, dtype=F64), torch.linspace(*facts.yaw_range, 15, dtype=F64))
    box = torch.cartesian_prod(*axes)
    box = box[step_range(box, facts, sole_half(model), rho(model)) <= 0]
    allowed = bound.g(box, torch.ones(len(box), dtype=torch.bool)) <= 0
    print(f"T2: the step bound allows {allowed.double().mean().item():.1%} of {len(box)} step-range commands")
