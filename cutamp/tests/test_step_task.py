"""Tests of the plan search's task, where steps are actions and reach is a pick's or place's precondition."""

import dataclasses
from itertools import islice
from math import cos, dist, inf, sin, sqrt

import pytest
import torch
from curobo.scene import Cuboid, Scene
from curobo.types import DeviceCfg

from cutamp.robots import load_t2
from cutamp.robots.model import ComfortReach
from cutamp.sampling import steps
from cutamp.task_planning.astar import astar
from cutamp.task_planning.reachability_tests import ReachabilityTests
from cutamp.stepping.step_region import reach_per_step
from cutamp.task_planning import step_task
from cutamp.task_planning.step_task import StepTask
from cutamp.tests.conftest import HOME_SOLES, STEP_TASK_CELLS, arm_alone, make_step_task
from cutamp.utils.collision import WorldCollisionCost

NEAR, FAR = (0.12, 0.20, 0.0), (0.24, 0.20, 0.0)  # left-foot commands: the stance frame moves 0.06 and 0.12 m forward
RATE = reach_per_step(load_t2())  # the metres of reach one of the robot's steps is worth
LEAN = step_task.WALKED_PER_LEANED / RATE  # the steps a metre of stretch costs


@pytest.fixture(autouse=True)
def two_landings(monkeypatch):
    """Makes every step draw the two landings NEAR and FAR and turns off the body test."""
    c = torch.tensor([NEAR, FAR], dtype=torch.float64)
    monkeypatch.setattr(steps, "step_draws", lambda seed, index, facts: (c, torch.zeros(2, dtype=torch.float64)))
    monkeypatch.setattr(StepTask, "body", None)


def follow(task, node, *names):
    """Returns the node after the actions ``names`` from ``node``, each matching exactly one successor."""
    for name in names:
        (node,) = [s for s in task.successors(node) if s.operator.operator.name == name]
    return node


def offered(task, node):
    return {s.operator.operator.name for s in task.successors(node)}


def test_a_step_has_one_successor_per_foot_and_no_set_until_it_is_expanded():
    task = make_step_task()
    first = [s for s in task.successors(task.initial_node) if s.operator.operator.metadata.action_type == "step"]
    assert [s.operator.operator.name for s in first] == ["LeftStep", "RightStep"]
    assert all(s.stances is None and s.g == 1 and s.h == 0 for s in first)
    assert [s.history for s in first] == [("L",), ("R",)]
    assert follow(task, first[0], "LeftMoveFree").stances.paths.tolist() == [[list(NEAR)], [list(FAR)]]


def test_a_foot_steps_again_only_after_the_other_has():
    task = make_step_task(block=(0.75, 0.0, 0.55), comfort=1.0)  # a reach worth five steps
    stepped = follow(task, task.initial_node, "LeftStep")
    assert "LeftStep" not in offered(task, stepped) and "RightStep" in offered(task, stepped)
    both = follow(task, stepped, "RightStep")
    assert "LeftStep" in offered(task, both) and "RightStep" not in offered(task, both)
    task = make_step_task(block=(0.45, 0.0, 0.55))
    picked = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    assert {"LeftStep", "RightStep"} <= offered(task, picked)  # a pick or place makes both feet fresh


def test_a_pick_is_offered_when_some_stance_reaches_and_keeps_those():
    task = make_step_task(block=(0.45, 0.0, 0.55))  # 0.09 m beyond reach at home, 0.03 after NEAR, in reach after FAR
    assert "LeftPick" not in offered(task, follow(task, task.initial_node, "LeftMoveFree"))
    pick = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick")
    assert pick.steps_taken == 1 and pick.answered is True and not pick.missing_reach and pick.count == 1
    assert pick.g == pytest.approx(1 + pick.stretch * LEAN)  # the step and the stretch beyond the comfort region
    assert pick.stances.paths.tolist() == [[list(FAR)]]  # only the stance that reaches is kept


def test_a_place_is_offered_only_from_a_set_in_reach():
    task = make_step_task(table=(0.45, 0.0, 0.45))  # the block is in reach at home and its place 0.09 m beyond
    picked = follow(task, task.initial_node, "LeftMoveFree", "LeftPick")
    assert picked.h == 1
    held = follow(task, picked, "LeftRetractHolding")
    assert held.h == 1 and "LeftPlace" not in offered(task, follow(task, held, "LeftMoveHolding"))
    place = follow(task, held, "LeftStep", "LeftMoveHolding", "LeftPlace")
    assert place.steps_taken == 1 and task.goal_reached(place) and place.reach_counts() == (1, 1)
    assert place.g == pytest.approx(1 + place.stretch * LEAN)


def test_no_map_answer_counts_as_in_reach_and_sets_the_flag():
    task = make_step_task(block=(0.9, 0.0, 0.55), arms=("left",))  # beyond the left hand, and the right hand has no map
    pick = follow(task, task.initial_node, "RightMoveFree", "RightPick")
    assert pick.answered is False and pick.missing_reach and pick.after[0] is True and pick.count == 1
    assert follow(task, pick, "RightRetractHolding").missing_reach


def test_the_heuristic_is_zero_in_reach_and_one_out_of_reach():
    task = make_step_task(block=(0.45, 0.0, 0.55))
    root = task.initial_node
    assert root.h == 1
    step = follow(task, root, "LeftStep")
    assert step.h == 0 and step.stances is None  # not built yet, so counted as 0
    moved = follow(task, step, "LeftMoveFree")
    assert moved.h == 0 and follow(task, root, "LeftMoveFree").h == 1
    done = follow(task, moved, "LeftPick", "LeftRetractHolding", "LeftMoveHolding", "LeftPlace")
    assert task.goal_reached(done) and done.h == 0


def test_the_approach_is_measured_from_the_set_before_the_picks_own_steps():
    task = make_step_task(block=(0.45, 0.0, 0.55))
    pick = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick")
    assert pick.approach == pytest.approx(dist((0.0, 0.2, 0.5), (0.45, 0.0, 0.55)))  # the palm at the home stance
    assert pick.origin is pick.stances and len(pick.origin) == 1


def test_the_approach_carries_the_palm_to_each_yawed_stance_of_the_anchor():
    task = make_step_task()
    pairs = (((0.1, 0.1, 0.3), (0.1, -0.1, 0.3)), ((0.0, 0.2, 0.6), (0.1, 0.0, 0.2)),
             ((0.3, 0.1, 1.2), (0.2, -0.1, 1.0)))
    point = (0.45, 0.0, 0.55)
    expected = []
    for (lx, ly, lyaw), (rx, ry, ryaw) in pairs:
        x, y, yaw = (lx + rx) / 2, (ly + ry) / 2, (lyaw + ryaw) / 2  # the stance frame
        # The left palm rests 0.2 m left of the stance frame and 0.5 m up.
        expected.append(dist((x - 0.2 * sin(yaw), y + 0.2 * cos(yaw), 0.5), point))
    origin = steps.CandidateStances.start(torch.tensor(pairs, dtype=torch.float64))
    assert task._approach(origin, "left", point) == pytest.approx(sum(expected) / len(expected))


def test_two_arms_to_the_same_goal_are_two_plans():
    first, second = islice(astar(make_step_task()), 2)
    arms = [{op.operator.metadata.arm for op in node.extract_solution()
             if op.operator.metadata.action_type in ("pick", "place")} for node in (first, second)]
    assert sorted(map(tuple, arms)) == [("left",), ("right",)]
    assert first.steps_taken == second.steps_taken == 0 and first.g == second.g  # in reach from home, so no step


def test_the_search_steps_only_as_far_as_reach_needs():
    plan = next(astar(make_step_task(block=(0.45, 0.0, 0.55))))
    assert plan.steps_taken == 1 and plan.foot_orders() in (("L", "none"), ("R", "none"))
    assert plan.reach_answers() == (True, True) and plan.reach_counts() == (1, 1)
    # A block beyond two steps of these landings takes more steps, the feet taking turns.
    far = next(astar(make_step_task(block=(0.75, 0.0, 0.55), comfort=1.0)))
    order = far.foot_orders()[0]
    assert 2 < len(order) <= 5 and far.steps_taken == len(order) and all(a != b for a, b in zip(order, order[1:]))


def test_the_steps_before_a_pick_or_place_number_at_most_what_its_reach_is_worth(monkeypatch):
    # The block and its place, 0.34 m from the shoulders, are worth 2 steps of 0.2 m or 7 of 0.05 m.
    feet = ("LeftStep", "RightStep")
    for rate, worth in ((0.2, 2), (0.05, 7)):
        monkeypatch.setattr(step_task, "reach_per_step", lambda model, rate=rate: rate)
        task = make_step_task(block=(0.34, 0.0, 0.55), comfort=0.30)
        node = follow(task, task.initial_node, *(feet[i % 2] for i in range(worth)))
        assert "LeftMoveFree" in offered(task, node) and not set(feet) & offered(task, node)
    # The count starts again at a pick, from the place's reach at the pick's stance.
    held = follow(task, task.initial_node, "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    node = follow(task, held, *(feet[i % 2] for i in range(7)))
    assert "LeftMoveHolding" in offered(task, node) and not set(feet) & offered(task, node)
    # With nothing left to pick or place there is no reach for a step to shorten.
    done = follow(task, held, "LeftMoveHolding", "LeftPlace")
    assert task.goal_reached(done) and not set(feet) & offered(task, done)


def test_where_a_reach_has_no_length_each_foot_steps_once_before_it(monkeypatch):
    monkeypatch.setattr(step_task, "reach_distance", lambda *a: None)  # a target without a box has no reach distance
    task = make_step_task()
    both = follow(task, task.initial_node, "LeftStep", "RightStep")
    assert "LeftMoveFree" in offered(task, both) and not {"LeftStep", "RightStep"} & offered(task, both)


def test_the_search_runs_out(monkeypatch):
    assert list(astar(make_step_task(block=(1.5, 0.0, 0.55)))) == []  # beyond the 6 steps its reach is worth
    monkeypatch.setattr(step_task, "reach_per_step", lambda model: 0.5)
    # Worth three steps of 0.5 m, but these landings move the robot 0.12 m a step.
    assert list(astar(make_step_task(block=(1.5, 0.0, 0.55), comfort=1.0))) == []
    # Each reach is worth one step, or a step of each foot where the hand reaches from no stance of a set.
    plans = list(astar(make_step_task(block=(0.45, 0.0, 0.55), comfort=1.0)))
    assert plans and {len(order) for plan in plans for order in plan.foot_orders() if order != "none"} == {1, 2}


def test_foot_orders_group_the_steps_before_each_pick_or_place():
    task = make_step_task(arms=("left",))  # the right hand is unmapped, so its pick and place are offered from any set
    node = follow(task, task.initial_node, "LeftStep", "RightStep", "RightMoveFree", "RightPick",
                  "RightRetractHolding", "RightMoveHolding", "RightPlace")
    assert node.foot_orders() == ("LR", "none") and node.reach_answers() == (False, False)
    assert [n.target.arm for n in node._actions() if n.target is not None] == ["right", "right"]
    assert [op.operator.name for op in node.extract_solution()][:2] == ["LeftStep", "RightStep"]
    assert node.stances.paths.shape == (2, 2, 3) and node.reach_counts() == (2, 2)


def test_a_plan_may_handle_an_object_the_goal_does_not_need(monkeypatch):
    asked, real = [], ReachabilityTests.allowed
    monkeypatch.setattr(ReachabilityTests, "allowed", lambda self, *a: asked.append(a) or real(self, *a))
    # Picking up the in-reach junk before the out-of-reach block is a legal plan.
    plans = list(astar(make_step_task(block=(0.45, 0.0, 0.55), junk=(0.3, 0.0, 0.55))))
    through_junk = [p for p in plans if any(name.endswith(":junk") or ":junk:" in name for name in p.history)]
    assert through_junk and len(through_junk) < len(plans)
    # The direct plan comes first.
    assert plans[0].steps_taken == 1 and not any("junk" in name for name in plans[0].history)
    # A set's reach test runs once per target, shared by the nodes that carry the set.
    tests = [(id(pairs), target) for pairs, target in asked]
    assert tests and len(set(tests)) == len(tests)


def test_among_plans_with_equal_steps_those_with_every_map_answer_come_first():
    # Neither hand steps, and only the left has a map answer.
    first, second = islice(astar(make_step_task(arms=("left",), comfort=1.0)), 2)
    assert (first.steps_taken, second.steps_taken) == (0, 0)
    assert (first.missing_reach, second.missing_reach) == (False, True)
    # A plan without an answer still comes before any plan with more steps.
    plans = list(islice(astar(make_step_task(arms=("left",))), 6))
    assert [p.g for p in plans] == sorted(p.g for p in plans)


def test_a_stepped_plans_names_are_those_of_steps_inserted_into_the_plan_without_steps():
    from cutamp.tests.conftest import skeleton_through, with_steps

    task = make_step_task(block=(0.45, 0.0, 0.55))
    world = task.world
    for plan in islice(astar(task), 8):
        actions = [(op.operator.name, op.arg("obj")) for op in plan.extract_solution()
                   if op.operator.metadata.action_type in ("pick", "place")]
        blocks = {i: order for i, order in enumerate(plan.foot_orders()) if order != "none"}
        bare = skeleton_through(world.initial_state, world.goal_state, *actions)
        expected = with_steps(bare, blocks, world.initial_state, world.goal_state)
        assert [op.name for op in plan.extract_solution()] == [op.name for op in expected]


def test_no_set_is_built_before_a_plan_that_needs_no_step(monkeypatch):
    built, real = [], steps.stepped
    monkeypatch.setattr(steps, "stepped", lambda *a, **kw: built.append(a[1]) or real(*a, **kw))
    # The block is in reach and in comfort from home, so no step pays.
    assert next(astar(make_step_task(comfort=1.0))).steps_taken == 0 and built == []


def test_a_step_with_no_legal_landing_ends_its_branch(monkeypatch):
    still = torch.tensor([[0.0, 0.20, 0.0]], dtype=torch.float64)  # moves the sole 0 m, which is not a legal step
    monkeypatch.setattr(steps, "step_draws", lambda seed, index, facts: (still, torch.zeros(1, dtype=torch.float64)))
    task = make_step_task(block=(0.45, 0.0, 0.55))
    assert list(task.successors(follow(task, task.initial_node, "LeftStep"))) == [] and list(astar(task)) == []


def test_the_scene_is_the_statics_and_the_objects_not_yet_picked():
    task = make_step_task(junk=(0.3, 0.3, 0.55))
    assert task.scene(task.initial_node.state)[0].shape == (1, 3, 4, 4)  # block, junk, table
    picked = follow(task, task.initial_node, "LeftMoveFree", "LeftPick")
    assert task.scene(picked.state)[0].shape == (1, 2, 4, 4)  # the block is in the hand


def test_a_landing_on_an_object_is_not_in_the_set():
    task = make_step_task(block=(0.45, 0.0, 0.55), junk=(0.39, 0.10, 0.05))  # under the left sole's FAR landing
    left = follow(task, task.initial_node, "LeftStep", "LeftMoveFree")
    assert left.stances.paths.tolist() == [[list(NEAR)]] and "LeftPick" not in offered(task, left)
    assert next(astar(task)).foot_orders() == ("R", "none")


def body_world(task, table):
    """Gives ``task``'s stand-in world a 0.1 m table at ``table`` and a 0.05 m sphere per movable for the body test."""
    scene, cfg = Scene(), DeviceCfg()
    scene.add_obstacle(Cuboid(name="table", pose=[*table, 1.0, 0.0, 0.0, 0.0], dims=[0.1, 0.1, 0.1]))
    task.world.collision_fn = WorldCollisionCost(scene, cfg)
    task.world.get_collision_spheres = lambda obj: cfg.to_device([[0.0, 0.0, 0.0, 0.05]])
    task.__dict__["body"] = torch.tensor([[0.0, 0.0, 0.55, 0.30]], dtype=torch.float64)


@pytest.mark.parametrize("table", [(0.45, 0.0, 0.55), (5.0, 0.0, 0.55)])
def test_the_search_drops_landings_whose_body_is_in_the_scene(table):
    """A body sphere that reaches the block or its table from FAR but not from NEAR drops FAR."""
    task = make_step_task(block=(0.45, 0.0, 0.55))
    free = task._built(follow(task, task.initial_node, "LeftStep"))
    task = make_step_task(block=(0.45, 0.0, 0.55))
    body_world(task, table)
    kept = task._built(follow(task, task.initial_node, "LeftStep"))
    assert len(free.stances) == 2 and kept.stances.paths.tolist() == [[list(NEAR)]]


def test_the_body_test_leaves_out_the_objects_already_picked(monkeypatch):
    skipped, real = [], steps.body_clear
    monkeypatch.setattr(steps, "body_clear", lambda *a: skipped.append(set(a[3])) or real(*a))
    task = make_step_task(block=(0.45, 0.0, 0.55))
    body_world(task, (5.0, 0.0, 0.55))
    task.__dict__["body"] = torch.tensor([[0.0, 0.0, 2.0, 0.01]], dtype=torch.float64)  # a body that touches nothing
    held = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    task._built(follow(task, held, "RightStep"))
    assert skipped == [set(), {"block"}]  # the first step's set, then the one after the pick


def test_pairs_entering_a_later_gap_are_tested_against_its_scene(monkeypatch):
    seen, real = [], steps.entering
    monkeypatch.setattr(steps, "entering", lambda stances, *a: seen.append(len(stances)) or real(stances, *a))
    task = make_step_task(block=(0.45, 0.0, 0.55))
    held = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    assert seen == []  # the first block's steps start from the standing feet
    follow(task, held, "RightStep", "LeftMoveHolding")  # expanding the step builds its set
    assert seen == [1]  # the one pair coming into the second block


def test_among_tied_plans_the_one_with_more_surviving_paths_comes_first(monkeypatch):
    wide = torch.tensor([(0.24, 0.20, 0.0), (0.24, 0.30, 0.0)], dtype=torch.float64)  # the second lands 0.10 m out
    monkeypatch.setattr(steps, "step_draws", lambda seed, index, facts: (wide, torch.zeros(2, dtype=torch.float64)))
    first, second = islice(astar(make_step_task(block=(0.42, -0.03, 0.55))), 2)
    # Both of a right step's stances reach the block, and one of a left step's.
    assert first.foot_orders() == ("R", "none") and first.reach_counts() == (2, 2)
    assert second.foot_orders() == ("L", "none") and second.reach_counts() == (1, 1)
    assert first.g == second.g and first.approach == second.approach  # they tie on everything before the margin
    arms = [{op.operator.metadata.arm for op in node.extract_solution()
             if op.operator.metadata.action_type in ("pick", "place")} for node in (first, second)]
    assert arms == [{"right"}, {"right"}]


def test_a_finished_plan_sorts_behind_every_unfinished_node_it_ties_with():
    task = make_step_task()
    plan = next(astar(task))
    # Both reaches are long, and the pick and the place each keep the one stance.
    assert plan.after == (False, 2, plan.stretch, plan.approach, 0, -1) and plan.stretch > 0
    assert task.initial_node.after == (False, 0, 0.0, 0.0, 0, -inf)


# ---- Among tied plans, fewer steps before a pick the robot could already make in comfort ----------------------------
# A block in the mapped reach and in comfort from home, from NEAR and from FAR.
IN_REACH = dict(block=(0.2, 0.0, 0.55), dims=(0.3, 0.1, 0.1), comfort=0.30,
                cells=((0.2, 0.005, 0.555), (0.2, 0.005, 0.655)))


def test_of_tied_plans_one_that_picks_what_is_in_comfortable_reach_before_stepping_comes_first(monkeypatch):
    monkeypatch.setattr(step_task, "reach_per_step", lambda model: 0.05)
    # With the place two steps on, the margin alone would put the step before the pick first.
    plans = list(islice(astar(make_step_task(table=(0.50, 0.0, 0.55), **IN_REACH)), 8))
    assert len({(p.g, *p.after[:4]) for p in plans}) == 1  # they tie on the cost and on every key before this one
    orders = [p.foot_orders() for p in plans]  # each foot order comes with either arm
    assert set(orders[:4]) == {("none", "LR"), ("none", "RL")} and set(orders[4:]) == {("L", "R"), ("R", "L")}
    assert [p.idle_steps for p in plans] == [0] * 4 + [1] * 4 and plans[0].after[4:] == (0, -1.5)
    assert plans[0].margin < plans[4].margin


def test_steps_before_a_pick_count_only_where_every_stance_they_start_from_has_it_in_comfortable_reach(monkeypatch):
    monkeypatch.setattr(step_task, "reach_per_step", lambda model: 0.05)
    # The block is in the mapped reach from home but 0.04 m outside comfort, so the step brings it inside.
    assert next(astar(make_step_task(block=(0.34, 0.0, 0.55), comfort=0.30))).idle_steps == 0
    home = torch.tensor(HOME_SOLES, dtype=torch.float64)
    # A second start stance beside home, 0.18 m ahead or 0.12 m back.
    for shift, idle in ((0.02, 1), (0.18, 0), (-0.12, 0)):
        task = make_step_task(table=(0.40, 0.0, 0.55), **IN_REACH)
        ahead = home.clone()
        ahead[:, 0] += shift
        two = steps.CandidateStances.start(torch.stack((home, ahead)))
        start = step_task._replace(task.initial_node, stances=two, origin=two)
        pick = follow(task, start, "LeftStep", "LeftMoveFree", "LeftPick")
        assert pick.idle_steps == idle
        held = follow(task, pick, "LeftRetractHolding")
        # The table is in comfortable reach from both landings the pick kept, and a step is taken before the place.
        assert follow(task, held, "RightStep", "LeftMoveHolding", "LeftPlace").idle_steps == idle  # a place adds none


def test_the_margin_averages_every_pick_and_place_not_only_the_last(monkeypatch):
    wide = torch.tensor([(0.24, 0.20, 0.0), (0.24, 0.30, 0.0)], dtype=torch.float64)
    monkeypatch.setattr(steps, "step_draws", lambda seed, index, facts: (wide, torch.zeros(2, dtype=torch.float64)))
    # Stepping left first, only one of the two landings reaches the block, and comfort holds both targets.
    task = make_step_task(block=(0.42, -0.03, 0.55), table=(0.66, 0.0, 0.55), dims=(0.1, 0.14, 0.1), comfort=1.0)
    first, second = islice(astar(task), 2)
    assert first.foot_orders() == ("R", "L") and first.reach_counts() == (2, 2)
    assert second.foot_orders() == ("L", "R") and second.reach_counts() == (1, 2)
    assert first.g == second.g and first.approach == second.approach


def test_a_pick_or_place_keeps_its_parents_reach_answers_for_the_stances_it_keeps(monkeypatch):
    asked, real = [], ReachabilityTests.allowed
    monkeypatch.setattr(ReachabilityTests, "allowed", lambda self, *a: asked.append(a[1:]) or real(self, *a))
    task = make_step_task(block=(0.435, 0.0, 0.55))  # in reach after FAR, not after NEAR
    stepped = follow(task, task.initial_node, "LeftStep")
    moved = follow(task, stepped, "LeftMoveFree")
    task._allowed(moved, task.pick_target("right", "block"))
    picked = follow(task, moved, "LeftPick")
    assert len(moved.stances) == 2 and len(picked.stances) == 1 and len(moved.reach_tests) >= 2
    before = len(asked)
    for target in moved.reach_tests:
        got = task._allowed(picked, target)
        fresh = real(task.options, picked.stances.pairs, target)
        assert got[0].tolist() == fresh[0].tolist() and got[1] == fresh[1]
    assert len(asked) == before


# ---- A pick or place is charged its stretch beyond the comfort region, in steps -------------------------------------
# A block 0.34 m away is in the mapped reach from home and from NEAR, but not from FAR.

def test_a_step_is_taken_where_it_shortens_the_stretches_by_more_than_it_costs(monkeypatch):
    monkeypatch.setattr(step_task, "reach_per_step", lambda model: 0.05)
    plan = next(astar(make_step_task(block=(0.34, 0.0, 0.55), comfort=0.30)))
    assert plan.foot_orders() in (("L", "none"), ("R", "none")) and plan.steps_taken == 1
    assert plan.g == pytest.approx(1)  # both reaches are inside from NEAR
    assert plan.reach_distances() == pytest.approx((0.28, 0.28)) and (plan.long_reaches, plan.stretch) == (0, 0.0)


def test_a_step_is_taken_where_it_saves_more_stretch_than_a_step_is_worth_over_eleven():
    # The step to NEAR brings both 0.04 m stretches inside and costs less than they do.
    plan = next(astar(make_step_task(block=(0.34, 0.0, 0.55), comfort=0.30)))
    assert plan.steps_taken == 1 and (plan.long_reaches, plan.stretch) == (0, 0.0) and plan.g == pytest.approx(1)


def test_a_stretch_under_a_steps_worth_over_eleven_takes_no_step():
    plan = next(astar(make_step_task(block=(0.34, 0.0, 0.55), comfort=0.335)))  # 0.005 m of stretch at each
    assert (plan.foot_orders(), plan.long_reaches) == (("none", "none"), 2)
    assert plan.g == pytest.approx(0.01 * LEAN) and plan.reach_distances() == pytest.approx((0.34, 0.34))


def test_a_reach_inside_the_comfort_region_costs_nothing():
    plan = next(astar(make_step_task(block=(0.34, 0.0, 0.55), comfort=0.36)))
    assert (plan.foot_orders(), plan.g, plan.long_reaches) == (("none", "none"), 0, 0)


def test_a_pick_and_its_place_are_charged_from_one_stance_of_the_set(monkeypatch):
    """A pick and its place are charged from one stance of the set, not each from its own nearest stance."""
    import numpy as np
    from cutamp.task_planning.reachability_tests import outside_distances

    task = make_step_task(block=(0.05, 0.0, 0.55), table=(0.45, 0.0, 0.55), comfort=0.10)
    monkeypatch.setattr(task.options, "allowed", lambda pairs, target: (np.ones(len(pairs), dtype=bool), True))
    home = torch.tensor(HOME_SOLES, dtype=torch.float64)
    ahead = home.clone()
    ahead[:, 0] += 0.40
    two = steps.CandidateStances.start(torch.stack((home, ahead)))
    start = step_task._replace(task.initial_node, stances=two, origin=two)
    pick = follow(task, start, "LeftMoveFree", "LeftPick")
    place = follow(task, pick, "LeftRetractHolding", "LeftMoveHolding", "LeftPlace")
    comfort, pairs = task.world.model.comfort, two.pairs.numpy()
    targets = (task.pick_target("left", "block"), task.place_target("left", "block", "table"))
    stretch = [[float(outside_distances(pairs[i:i + 1], t, comfort)[0]) for t in targets] for i in range(2)]
    assert stretch[1][0] == pytest.approx(0.35)  # the pick lies 0.35 m behind the second stance
    assert min(s[0] for s in stretch) == 0.0 and min(s[1] for s in stretch) == 0.0  # each free from its own stance
    assert place.stances.charge.tolist() == pytest.approx([sum(s) for s in stretch])
    assert min(sum(s) for s in stretch) > 0.1
    assert place.g == pytest.approx(min(sum(s) for s in stretch) * LEAN)
    assert pick.g == 0.0 and pick.stances.charge.tolist() == pytest.approx([s[0] for s in stretch])


SHOULDERS = {"left": (0.0, 0.1, 0.6), "right": (0.0, -0.1, 0.6)}  # level with the blocks, so the slice is the radius


def reaching(task, monkeypatch, *more):
    """Returns ``task`` with a hand map that reaches everything, and its first node at home and on ``more``."""
    import numpy as np

    monkeypatch.setattr(task.options, "allowed", lambda pairs, target: (np.ones(len(pairs), dtype=bool), True))
    stances = steps.CandidateStances.start(torch.tensor((HOME_SOLES, *more), dtype=torch.float64))
    return task, step_task._replace(task.initial_node, stances=stances, origin=stances)  # its reach tests asked anew


def test_a_block_a_waist_turn_reaches_adds_no_step(monkeypatch):
    from math import radians

    side = (0.3 * cos(radians(60)), 0.1 + 0.3 * sin(radians(60)), 0.6)  # 60 degrees to the left of the left shoulder
    for turn, charged in ((0.0, True), (radians(20), False)):
        task, start = reaching(make_step_task(block=side, comfort=arm_alone(SHOULDERS, 0.5, turn)), monkeypatch)
        pick = follow(task, start, "LeftMoveFree", "LeftPick")
        # With a waist turn allowed, the block is in comfort and not charged.
        assert (pick.stretch > 0.05, pick.long_reaches, pick.g > 0) == (charged, int(charged), charged)


def test_a_block_behind_the_robot_is_charged_and_the_stance_that_faces_it_is_not(monkeypatch):
    import numpy as np

    region = arm_alone(SHOULDERS, 0.5)
    about = ((0.0, 0.1, np.pi), (0.0, 0.3, np.pi))  # turned round to face it
    task, two = reaching(make_step_task(block=(-0.3, 0.1, 0.6), comfort=region), monkeypatch, about)
    pick = follow(task, two, "LeftMoveFree", "LeftPick")
    assert pick.reach_distance == pytest.approx(0.3) and 0.3 < region.radius  # inside the shoulder sphere
    assert pick.stances.charge.tolist() == pytest.approx([0.3, 0.0], abs=1e-5)  # 0.3 m behind the shoulders' line
    assert (pick.stretch, pick.long_reaches, pick.g) == (0.0, 0, 0.0)  # the plan is priced from the stance facing it
    alone = follow(task, reaching(task, monkeypatch)[1], "LeftMoveFree", "LeftPick")
    assert alone.stretch == pytest.approx(0.3, abs=1e-5) and alone.g == pytest.approx(0.3 * LEAN, abs=1e-3)


def test_the_step_cap_reads_the_nearest_centre(monkeypatch):
    from math import ceil, hypot

    # A floor block between the feet, 0.1 m from each shoulder but far from the low spots.
    low = ComfortReach({"left": (0.0, 0.1, 1.0), "right": (0.0, -0.1, 1.0)}, 0.5, ankle_x=-0.04, low_top=0.62,
                       spots=((0.10, 0.40, 0.12, 0.10), (0.60, 0.46, 0.09, 0.08)), turn=0.0)
    task = make_step_task(block=(0.0, 0.0, 0.10), comfort=low)
    assert task.steps_worth(task.initial_node) == ceil(hypot(0.36, 0.12) / RATE) == 2
    # without a low part, only the shoulders count
    bare, node = reaching(make_step_task(block=(0.0, 0.0, 0.10), comfort=arm_alone(low.shoulders, 0.5)), monkeypatch)
    assert bare.steps_worth(node) == 1


def test_a_target_the_hand_reaches_from_no_stance_is_allowed_a_step_of_each_foot(monkeypatch):
    import numpy as np

    # Where the hand map reaches the block from no stance, each foot may step once.
    low = ComfortReach(SHOULDERS, 0.4, ankle_x=-0.04, low_top=0.62,
                       spots=((0.10, 0.40, 0.0, 0.10), (0.60, 0.46, 0.0, 0.08)), turn=0.0)
    task, node = reaching(make_step_task(block=(0.36, 0.0, 0.10), comfort=low), monkeypatch)
    assert task.steps_worth(node) == 0
    monkeypatch.setattr(task.options, "allowed", lambda pairs, target: (np.zeros(len(pairs), dtype=bool), True))
    unreached = step_task._replace(node, stances=node.stances)  # its reach tests asked anew
    assert task.steps_worth(unreached) == 2
    assert {n.operator.operator.name for n in task.successors(unreached)} >= {"LeftStep", "RightStep"}


def test_rounding_noise_in_a_reach_is_worth_no_step(monkeypatch):
    task, node = reaching(make_step_task(comfort=0.5), monkeypatch)
    monkeypatch.setattr(step_task, "reach_distance", lambda *a: 1e-17)  # a centre inside a place's patch, by rounding
    assert task.steps_worth(node) == 0


def test_the_region_allows_a_reach_by_its_targets_height():
    # The pick lies inside the shoulder sphere, and the higher place beyond the sphere's smaller slice.
    region = arm_alone({"left": (0.0, 0.0, 0.55), "right": (0.0, 0.0, 0.55)}, 0.345)
    task = make_step_task(block=(0.34, 0.0, 0.55), comfort=region)
    pick = follow(task, task.initial_node, "LeftMoveFree", "LeftPick")
    assert (pick.long_reaches, pick.stretch, pick.g) == (0, 0.0, 0)
    place = follow(task, pick, "LeftRetractHolding", "LeftMoveHolding", "LeftPlace")
    height = task.place_target("left", "block", "table").center[2]
    assert height > 0.55 and place.long_reaches == 1
    assert place.stretch == pytest.approx(0.34 - sqrt(0.345 ** 2 - (height - 0.55) ** 2))  # the slice's radius
    assert place.g == pytest.approx(place.stretch * LEAN)


def test_the_metres_a_step_is_worth_are_half_the_farthest_landing_ahead_the_step_region_accepts():
    from cutamp.stepping.step_region import load_step_region

    model = load_t2()
    assert reach_per_step(model) == pytest.approx(0.21)
    region = load_step_region(model)
    ahead = region.xs[region.accepted.any(axis=(0, 2, 3))].max()
    assert reach_per_step(model) == ahead / 2 and not region.accepted[:, region.xs > ahead].any()


def test_two_steps_are_taken_before_a_place_they_bring_near(monkeypatch):
    # Two steps before the place bring it within the near cells' reach.
    monkeypatch.setattr(step_task, "reach_per_step", lambda model: 0.05)
    plans = list(astar(make_step_task(block=(0.15, 0.0, 0.55), table=(0.34, 0.0, 0.55), comfort=0.20,
                            cells=(*STEP_TASK_CELLS, (0.15, 0.005, 0.555), (0.15, 0.005, 0.655)))))
    first = plans[0]
    assert first.foot_orders() in (("none", "LR"), ("none", "RL")) and (first.long_reaches, first.stretch) == (0, 0.0)
    assert first.g == pytest.approx(2)
    standing = [p for p in plans if p.foot_orders() == ("none", "none")]
    assert standing and standing[0].long_reaches == 1 and standing[0].g == pytest.approx(11 * (0.34 - 0.20) / 0.05)
    assert first.g < standing[0].g


def test_of_two_plans_with_as_many_long_reaches_the_smaller_stretch_comes_first():
    node = make_step_task().initial_node
    near, far = (dataclasses.replace(node, long_reaches=1, stretch=s, approach=a) for s, a in ((0.1, 2.0), (0.2, 1.0)))
    assert near.after < far.after


def test_a_pick_keeps_every_landing_that_reaches_and_the_maps_answers_for_them():
    # The block at 0.40 m is out of reach from home, 0.34 m from NEAR and 0.28 m from FAR.
    for comfort in (0.30, 0.35, 0.10):  # FAR alone inside the region, both, neither
        task = make_step_task(block=(0.40, 0.0, 0.55), comfort=comfort)
        pick = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick")
        assert pick.stances.paths.tolist() == [[list(NEAR)], [list(FAR)]]
        assert pick.count == 2 and pick.reach_distance == pytest.approx(0.28)
        # The step, and the stretch from the nearest stance kept.
        assert pick.g == pytest.approx(1 + max(0.28 - comfort, 0.0) * LEAN)
        assert pick.reach_tests
        for target, (mask, known) in pick.reach_tests.items():
            fresh = task.options.allowed(pick.stances.pairs, target)
            assert (mask.tolist(), known) == (fresh[0].tolist(), fresh[1])


def test_the_answers_a_pick_hands_on_for_a_later_place_are_the_maps_own():
    # Both landings reach the pick and the place, and only FAR's place is inside the region.
    task = make_step_task(block=(0.40, 0.0, 0.55), table=(0.405, 0.0, 0.55), comfort=0.342)
    pick = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick")
    assert pick.stances.paths.tolist() == [[list(NEAR)], [list(FAR)]]
    mask, known = pick.reach_tests[task.place_target("left", "block", "table")]
    assert known and mask.tolist() == [True, True]
    place = follow(task, pick, "LeftRetractHolding", "LeftMoveHolding", "LeftPlace")
    assert place.stances.paths.tolist() == [[list(NEAR)], [list(FAR)]] and place.long_reaches == 0


def test_a_long_reach_does_not_shift_the_draws_of_a_later_step(monkeypatch):
    drawn, real = [], steps.stepped
    monkeypatch.setattr(steps, "stepped", lambda *a, **kw: drawn.append(a[3]) or real(*a, **kw))  # a[3]: its number
    task = make_step_task(block=(0.34, 0.0, 0.55), comfort=0.10)
    held = follow(task, task.initial_node, "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    assert (held.steps_taken, held.long_reaches) == (0, 1) and held.g == pytest.approx(0.24 * LEAN)
    follow(task, held, "LeftStep", "LeftMoveHolding")
    assert drawn == [0]  # the plan's first step, as the sampler counts it


def test_the_first_step_after_a_long_reach_starts_the_plans_steps(monkeypatch):
    # A long reach before the first step does not count as a step.
    entered = []
    monkeypatch.setattr(steps, "entering", lambda stances, *a: entered.append(1) or stances)
    task = make_step_task(block=(0.34, 0.0, 0.55), comfort=0.10)
    held = follow(task, task.initial_node, "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    follow(task, held, "LeftStep", "LeftMoveHolding")
    assert entered == []
