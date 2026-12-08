"""The plan search's task: steps as actions, reach as the precondition of a pick or a place."""

import dataclasses
from itertools import islice
from math import cos, dist, inf, sin
from types import SimpleNamespace

import pytest
import torch
from curobo.scene import Cuboid, Scene
from curobo.types import DeviceCfg

from cutamp.domain import domain
from cutamp.robots.model import ComfortReach
from cutamp.robots.t1 import T1
from cutamp.sampling import steps
from cutamp.task_planning.astar import astar
from cutamp.task_planning.reachability_tests import ReachabilityTests
from cutamp.stepping.step_region import reach_per_step
from cutamp.task_planning import step_task
from cutamp.task_planning.reachability import ReachMap
from cutamp.task_planning.step_task import StepTask
from cutamp.utils.collision import WorldCollisionCost

HOME = ((0.0, 0.10, 0.0), (0.0, -0.10, 0.0))
NEAR, FAR = (0.12, 0.20, 0.0), (0.24, 0.20, 0.0)  # left-foot commands: the stance frame moves 0.06 and 0.12 m forward
CELLS = ((0.3, 0.005, 0.555), (0.3, 0.005, 0.655))  # where a mapped hand reaches, in the stance frame
RATE = reach_per_step(T1)  # the metres of reach one of the T1's steps is worth
LEAN = step_task.WALKED_PER_LEANED / RATE  # the steps a metre of stretch costs


@pytest.fixture(autouse=True)
def two_landings(monkeypatch):
    """Every step draws two landings, NEAR and FAR, each from the first pair of the set it steps from. The stand-in
    world has no kinematics, so there is no body test unless a test sets a body."""
    c = torch.tensor([NEAR, FAR], dtype=torch.float64)
    monkeypatch.setattr(steps, "step_draws", lambda seed, index, facts: (c, torch.zeros(2, dtype=torch.float64)))
    monkeypatch.setattr(StepTask, "body", None)


def level(radius):
    """A comfort region ``radius`` wide at the heights of these tests' picks (0.55 m) and places (0.65 m), from
    shoulders over the stance's middle: a sphere about 0.60 m. Only what is ahead of the shoulders counts."""
    return ComfortReach({"left": (0.0, 0.0, 0.60), "right": (0.0, 0.0, 0.60)}, (radius ** 2 + 0.05 ** 2) ** 0.5)


def make(*, block=(0.3, 0.0, 0.55), table=None, arms=("left", "right"), dims=(0.1, 0.1, 0.1), junk=None, seed=0,
         comfort=None, cells=CELLS):
    """A task to put ``block`` on ``table`` (by default at the block's own pose), with the hands of ``arms`` reaching
    ``cells`` from any stance and the other hand unmapped. ``junk`` is the pose of a second movable the goal does not
    mention. ``comfort`` is the metres the robot reaches in comfort ahead of it (:func:`level`), or a
    :class:`ComfortReach`; by default it has no comfort region."""
    line = level(comfort) if isinstance(comfort, float) else comfort
    poses = {"block": block, "table": block if table is None else table, "junk": junk}
    things = {name: SimpleNamespace(name=name, pose=(*pose, 1, 0, 0, 0), dims=dims)
              for name, pose in poses.items() if pose}

    def pose_of(obj):
        matrix = torch.eye(4, dtype=torch.float64)
        matrix[:3, 3] = torch.tensor(obj.pose[:3], dtype=torch.float64)
        return matrix

    soles = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)  # float64: the sampler's start equals HOME to the bit
    soles[:, 1, 3] = torch.tensor([0.10, -0.10], dtype=torch.float64)
    world = SimpleNamespace(
        initial_state=domain.get_initial_state(["block"] + (["junk"] if junk else []), ["table"]),
        goal_state=frozenset([domain.On.ground("block", "table")]),
        get_object=lambda name: things[name],
        arm_home_ee_world={"left": torch.tensor([0.0, 0.2, 0.5]), "right": torch.tensor([0.0, -0.2, 0.5])},
        movables=[things[name] for name in ("block", "junk") if name in things], statics=[things["table"]],
        get_object_pose=pose_of, model=dataclasses.replace(T1, comfort=line), stance_soles=soles,
    )
    atlas = ReachMap(0.01, {"home_soles": HOME, "sole_box_m": [0.20, 0.08], "foot_height_m": 0.04366})
    atlas.add_stance(HOME, [dict(arm=arm, posture="stand", points=cells) for arm in arms])
    return StepTask(ReachabilityTests(atlas), world, domain.ARM_OPERATORS, HOME, seed=seed)


def follow(task, node, *names):
    """The node after the actions ``names`` from ``node``. Exactly one successor must match each."""
    for name in names:
        (node,) = [s for s in task.successors(node) if s.operator.operator.name == name]
    return node


def offered(task, node):
    return {s.operator.operator.name for s in task.successors(node)}


def test_a_step_has_one_successor_per_foot_and_no_set_until_it_is_expanded():
    task = make()
    first = [s for s in task.successors(task.initial_node) if s.operator.operator.metadata.action_type == "step"]
    assert [s.operator.operator.name for s in first] == ["LeftStep", "RightStep"]
    assert all(s.stances is None and s.g == 1 and s.h == 0 for s in first)
    assert [s.history for s in first] == [("L",), ("R",)]
    assert follow(task, first[0], "LeftMoveFree").stances.paths.tolist() == [[list(NEAR)], [list(FAR)]]


def test_a_foot_steps_again_only_after_the_other_has():
    task = make(block=(0.75, 0.0, 0.55), comfort=1.0)  # a reach worth five steps
    stepped = follow(task, task.initial_node, "LeftStep")
    assert "LeftStep" not in offered(task, stepped) and "RightStep" in offered(task, stepped)
    both = follow(task, stepped, "RightStep")
    assert "LeftStep" in offered(task, both) and "RightStep" not in offered(task, both)
    task = make(block=(0.45, 0.0, 0.55))
    picked = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    assert {"LeftStep", "RightStep"} <= offered(task, picked)  # a pick or place makes both feet fresh


def test_a_pick_is_offered_when_some_stance_reaches_and_keeps_those():
    task = make(block=(0.45, 0.0, 0.55))  # 0.09 m beyond reach at home, 0.03 after NEAR, in reach after FAR
    assert "LeftPick" not in offered(task, follow(task, task.initial_node, "LeftMoveFree"))
    pick = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick")
    assert pick.g == 1 and pick.answered is True and not pick.missing_reach and pick.count == 1
    assert pick.stances.paths.tolist() == [[list(FAR)]]  # only the stance that reaches is kept


def test_a_place_is_offered_only_from_a_set_in_reach():
    task = make(table=(0.45, 0.0, 0.45))  # the block is in reach at home; its place is 0.09 m beyond
    picked = follow(task, task.initial_node, "LeftMoveFree", "LeftPick")
    assert picked.h == 1
    held = follow(task, picked, "LeftRetractHolding")
    assert held.h == 1 and "LeftPlace" not in offered(task, follow(task, held, "LeftMoveHolding"))
    place = follow(task, held, "LeftStep", "LeftMoveHolding", "LeftPlace")
    assert place.g == 1 and task.goal_reached(place) and place.reach_counts() == (1, 1)


def test_no_map_answer_counts_as_in_reach_and_sets_the_flag():
    task = make(block=(0.9, 0.0, 0.55), arms=("left",))  # far beyond the left hand; the right hand has no map
    pick = follow(task, task.initial_node, "RightMoveFree", "RightPick")
    assert pick.answered is False and pick.missing_reach and pick.after[0] is True and pick.count == 1
    assert follow(task, pick, "RightRetractHolding").missing_reach


def test_the_heuristic_is_zero_in_reach_and_one_out_of_reach():
    task = make(block=(0.45, 0.0, 0.55))
    root = task.initial_node
    assert root.h == 1 and task.heuristic(root) == 1
    step = follow(task, root, "LeftStep")
    assert step.h == 0 and step.stances is None  # not built yet: counted as 0
    moved = follow(task, step, "LeftMoveFree")
    assert moved.h == 0 and follow(task, root, "LeftMoveFree").h == 1
    done = follow(task, moved, "LeftPick", "LeftRetractHolding", "LeftMoveHolding", "LeftPlace")
    assert task.goal_reached(done) and done.h == 0


def test_the_approach_is_measured_from_the_set_before_the_picks_own_steps():
    task = make(block=(0.45, 0.0, 0.55))
    pick = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick")
    assert pick.approach == pytest.approx(dist((0.0, 0.2, 0.5), (0.45, 0.0, 0.55)))  # the palm at the home stance
    assert pick.origin is pick.stances and len(pick.origin) == 1


def test_the_approach_carries_the_palm_to_each_yawed_stance_of_the_anchor():
    task = make()
    pairs = (((0.1, 0.1, 0.3), (0.1, -0.1, 0.3)), ((0.0, 0.2, 0.6), (0.1, 0.0, 0.2)),
             ((0.3, 0.1, 1.2), (0.2, -0.1, 1.0)))
    point = (0.45, 0.0, 0.55)
    expected = []
    for (lx, ly, lyaw), (rx, ry, ryaw) in pairs:
        x, y, yaw = (lx + rx) / 2, (ly + ry) / 2, (lyaw + ryaw) / 2  # the stance frame
        # The left palm rests 0.2 m to the left of the home stance frame and 0.5 m up; carried to this frame:
        expected.append(dist((x - 0.2 * sin(yaw), y + 0.2 * cos(yaw), 0.5), point))
    origin = steps.CandidateStances.start(torch.tensor(pairs, dtype=torch.float64))
    assert task._approach(origin, "left", point) == pytest.approx(sum(expected) / len(expected))


def test_two_arms_to_the_same_goal_are_two_plans():
    first, second = islice(astar(make()), 2)
    arms = [{op.operator.metadata.arm for op in node.extract_solution() if op.operator.metadata.is_actionable}
            for node in (first, second)]
    assert sorted(map(tuple, arms)) == [("left",), ("right",)] and first.key != second.key
    assert first.g == second.g == 0  # in reach from the home stance: no step


def test_the_search_steps_only_as_far_as_reach_needs():
    plan = next(astar(make(block=(0.45, 0.0, 0.55))))
    assert plan.g == 1 and plan.foot_orders() in (("L", "none"), ("R", "none"))
    assert plan.reach_answers() == (True, True) and plan.reach_counts() == (1, 1)
    # Beyond two steps of these landings, and worth five of the robot's steps (0.75 m / RATE): the feet take turns.
    far = next(astar(make(block=(0.75, 0.0, 0.55), comfort=1.0)))
    order = far.foot_orders()[0]
    assert 2 < len(order) <= 5 and far.steps_taken == len(order) and all(a != b for a, b in zip(order, order[1:]))


def test_the_steps_before_a_pick_or_place_number_at_most_what_its_reach_is_worth(monkeypatch):
    # The block and its place are 0.34 m from the standing robot's shoulders: worth 2 steps of 0.2 m, 7 of 0.05 m.
    feet = ("LeftStep", "RightStep")
    for rate, worth in ((0.2, 2), (0.05, 7)):
        monkeypatch.setattr(step_task, "reach_per_step", lambda model, rate=rate: rate)
        task = make(block=(0.34, 0.0, 0.55), comfort=0.30)
        node = follow(task, task.initial_node, *(feet[i % 2] for i in range(worth)))
        assert "LeftMoveFree" in offered(task, node) and not set(feet) & offered(task, node)
    # The count starts again at a pick, from the place's reach at the pick's stance (0.34 m: 7 more steps).
    held = follow(task, task.initial_node, "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    node = follow(task, held, *(feet[i % 2] for i in range(7)))
    assert "LeftMoveHolding" in offered(task, node) and not set(feet) & offered(task, node)
    # With nothing left to pick or place there is no reach for a step to shorten.
    done = follow(task, held, "LeftMoveHolding", "LeftPlace")
    assert task.goal_reached(done) and not set(feet) & offered(task, done)


def test_where_a_reach_has_no_length_each_foot_steps_once_before_it():
    task = make()  # no comfort region: no reach distance
    both = follow(task, task.initial_node, "LeftStep", "RightStep")
    assert "LeftMoveFree" in offered(task, both) and not {"LeftStep", "RightStep"} & offered(task, both)


def test_the_search_runs_out(monkeypatch):
    assert list(astar(make(block=(1.5, 0.0, 0.55)))) == []  # beyond a step of each foot
    monkeypatch.setattr(step_task, "reach_per_step", lambda model: 0.5)
    # Worth three steps of 0.5 m, but these landings move the robot 0.12 m a step.
    assert list(astar(make(block=(1.5, 0.0, 0.55), comfort=1.0))) == []
    # Each reach is worth one step; where the hand reaches from no stance of a set, a step of each foot.
    plans = list(astar(make(block=(0.45, 0.0, 0.55), comfort=1.0)))
    assert plans and {len(order) for plan in plans for order in plan.foot_orders() if order != "none"} == {1, 2}


def test_foot_orders_group_the_steps_before_each_pick_or_place():
    task = make(arms=("left",))  # the right hand is unmapped, so its pick and place are offered from any set
    node = follow(task, task.initial_node, "LeftStep", "RightStep", "RightMoveFree", "RightPick",
                  "RightRetractHolding", "RightMoveHolding", "RightPlace")
    assert node.foot_orders() == ("LR", "none") and node.reach_answers() == (False, False)
    assert [t.arm for t in node.targets()] == ["right", "right"]
    assert [op.operator.name for op in node.extract_solution()][:2] == ["LeftStep", "RightStep"]
    assert node.stances.paths.shape == (2, 2, 3) and node.reach_counts() == (2, 2)


def test_a_plan_may_handle_an_object_the_goal_does_not_need(monkeypatch):
    asked, real = [], ReachabilityTests.allowed
    monkeypatch.setattr(ReachabilityTests, "allowed", lambda self, *a: asked.append(a) or real(self, *a))
    # The block is out of reach at home; the other movable is in reach. Picking it up first is a legal plan.
    plans = list(astar(make(block=(0.45, 0.0, 0.55), junk=(0.3, 0.0, 0.55))))
    through_junk = [p for p in plans if any(name.endswith(":junk") or ":junk:" in name for name in p.history)]
    assert through_junk and len(through_junk) < len(plans)
    assert plans[0].g == 1 and not any("junk" in name for name in plans[0].history)  # the direct plan comes first
    # A set's reach test runs once per target: the nodes that carry the set share it. ``asked`` holds every set's
    # pairs, so no two sets share an id. (With a comfort region, which this robot has not, a pick after steps asks the
    # set those steps started from once more, for its idle steps.)
    tests = [(id(pairs), target) for pairs, target in asked]
    assert tests and len(set(tests)) == len(tests)


def test_among_plans_with_equal_steps_those_with_every_map_answer_come_first():
    # Both hands take no step: the left has a map answer, the right has none.
    first, second = islice(astar(make(arms=("left",))), 2)
    assert (first.g, second.g) == (0, 0) and (first.missing_reach, second.missing_reach) == (False, True)
    # A plan without an answer still comes before any plan with more steps.
    plans = list(islice(astar(make(arms=("left",))), 6))
    assert [p.g for p in plans] == sorted(p.g for p in plans)


def test_a_stepped_plans_names_are_those_of_steps_inserted_into_the_plan_without_steps():
    from cutamp.tests.conftest import skeleton_through, with_steps

    task = make(block=(0.45, 0.0, 0.55))
    world = task.world
    for plan in islice(astar(task), 8):
        actions = [(op.operator.name, op.arg("obj")) for op in plan.extract_solution() if op.operator.metadata.is_actionable]
        blocks = {i: order for i, order in enumerate(plan.foot_orders()) if order != "none"}
        bare = skeleton_through(world.initial_state, world.goal_state, *actions)
        expected = with_steps(bare, blocks, world.initial_state, world.goal_state)
        assert [op.name for op in plan.extract_solution()] == [op.name for op in expected]


def test_no_set_is_built_before_a_plan_that_needs_no_step(monkeypatch):
    built, real = [], steps.stepped
    monkeypatch.setattr(steps, "stepped", lambda *a, **kw: built.append(a[1]) or real(*a, **kw))
    assert next(astar(make())).g == 0 and built == []  # in reach from the home stance


def test_a_step_with_no_legal_landing_ends_its_branch(monkeypatch):
    still = torch.tensor([[0.0, 0.20, 0.0]], dtype=torch.float64)  # moves the sole 0 m: not a legal step
    monkeypatch.setattr(steps, "step_draws", lambda seed, index, facts: (still, torch.zeros(1, dtype=torch.float64)))
    task = make(block=(0.45, 0.0, 0.55))
    assert list(task.successors(follow(task, task.initial_node, "LeftStep"))) == [] and list(astar(task)) == []


def test_the_scene_is_the_statics_and_the_objects_not_yet_picked():
    task = make(junk=(0.3, 0.3, 0.55))
    assert task.scene(task.initial_node.state)[0].shape == (1, 3, 4, 4)  # block, junk, table
    picked = follow(task, task.initial_node, "LeftMoveFree", "LeftPick")
    assert task.scene(picked.state)[0].shape == (1, 2, 4, 4)  # the block is in the hand


def test_a_landing_on_an_object_is_not_in_the_set():
    task = make(block=(0.45, 0.0, 0.55), junk=(0.40, 0.10, 0.05))  # junk lies under the left sole's FAR landing
    left = follow(task, task.initial_node, "LeftStep", "LeftMoveFree")
    assert left.stances.paths.tolist() == [[list(NEAR)]] and "LeftPick" not in offered(task, left)
    assert next(astar(task)).foot_orders() == ("R", "none")


def body_world(task, table):
    """Give ``task``'s stand-in world what the body test asks: cuRobo's static scene with a 0.1 m table at ``table``,
    and each movable as one sphere of 0.05 m at its origin."""
    scene, cfg = Scene(), DeviceCfg()
    scene.add_obstacle(Cuboid(name="table", pose=[*table, 1.0, 0.0, 0.0, 0.0], dims=[0.1, 0.1, 0.1]))
    task.world.collision_fn = WorldCollisionCost(scene, cfg)
    task.world.get_collision_spheres = lambda obj: cfg.to_device([[0.0, 0.0, 0.0, 0.05]])
    task.__dict__["body"] = torch.tensor([[0.0, 0.0, 0.55, 0.30]], dtype=torch.float64)


@pytest.mark.parametrize("table", [(0.45, 0.0, 0.55), (5.0, 0.0, 0.55)])
def test_the_search_drops_landings_whose_body_is_in_the_scene(table):
    """The block and its table are 0.1 m across at 0.45 m, their near face at 0.40 m. A body sphere of 0.30 m over the
    stance's middle reaches them from FAR (frame 0.12 m ahead: 0.28 m away) and not from NEAR (0.06 m ahead: 0.34 m).
    With cuRobo's table far away, the block alone, a sphere at its pose, drops FAR."""
    task = make(block=(0.45, 0.0, 0.55))
    free = task._built(follow(task, task.initial_node, "LeftStep"))
    task = make(block=(0.45, 0.0, 0.55))
    body_world(task, table)
    kept = task._built(follow(task, task.initial_node, "LeftStep"))
    assert len(free.stances) == 2 and kept.stances.paths.tolist() == [[list(NEAR)]]


def test_the_body_test_leaves_out_the_objects_already_picked(monkeypatch):
    skipped, real = [], steps.body_clear
    monkeypatch.setattr(steps, "body_clear", lambda *a: skipped.append(set(a[3])) or real(*a))
    task = make(block=(0.45, 0.0, 0.55))
    body_world(task, (5.0, 0.0, 0.55))
    task.__dict__["body"] = torch.tensor([[0.0, 0.0, 2.0, 0.01]], dtype=torch.float64)  # a body that touches nothing
    held = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    task._built(follow(task, held, "RightStep"))
    assert skipped == [set(), {"block"}]  # the first step's set, then the one after the pick


def test_pairs_entering_a_later_gap_are_tested_against_its_scene(monkeypatch):
    seen, real = [], steps.entering
    monkeypatch.setattr(steps, "entering", lambda stances, *a: seen.append(len(stances)) or real(stances, *a))
    task = make(block=(0.45, 0.0, 0.55))
    held = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    assert seen == []  # the first block's steps start from the standing feet
    follow(task, held, "RightStep", "LeftMoveHolding")  # expanding the step builds its set
    assert seen == [1]  # the one pair coming into the second block


def test_among_tied_plans_the_one_with_more_surviving_paths_comes_first(monkeypatch):
    wide = torch.tensor([(0.24, 0.20, 0.0), (0.24, 0.30, 0.0)], dtype=torch.float64)  # the second lands 0.10 m out
    monkeypatch.setattr(steps, "step_draws", lambda seed, index, facts: (wide, torch.zeros(2, dtype=torch.float64)))
    first, second = islice(astar(make(block=(0.42, -0.03, 0.55))), 2)
    # A right step puts the stance frame at y 0 or -0.05, both in reach; a left step at y 0 or +0.05, one in reach.
    assert first.foot_orders() == ("R", "none") and first.reach_counts() == (2, 2)
    assert second.foot_orders() == ("L", "none") and second.reach_counts() == (1, 1)
    assert first.g == second.g and first.approach == second.approach  # they tie on everything before the margin
    arms = [{op.operator.metadata.arm for op in node.extract_solution() if op.operator.metadata.is_actionable}
            for node in (first, second)]
    assert arms == [{"right"}, {"right"}]


def test_a_finished_plan_sorts_behind_every_unfinished_node_it_ties_with():
    task = make()
    plan = next(astar(task))
    assert plan.after == (False, 0, 0.0, plan.approach, 0, -1)  # its pick and its place each keep the one stance
    assert task.initial_node.after == (False, 0, 0.0, 0.0, 0, -inf)


# ---- Among tied plans, fewer steps before a pick the robot could already make in comfort ----------------------------
# A block 0.3 m long at 0.2 m, with the hands' cells at 0.2 m, is in the mapped reach from home, from NEAR and from
# FAR, and inside a comfort region 0.30 m deep from all three.
IN_REACH = dict(block=(0.2, 0.0, 0.55), dims=(0.3, 0.1, 0.1), comfort=0.30,
                cells=((0.2, 0.005, 0.555), (0.2, 0.005, 0.655)))


def test_of_tied_plans_one_that_picks_what_is_in_comfortable_reach_before_stepping_comes_first(monkeypatch):
    monkeypatch.setattr(step_task, "reach_per_step", lambda model: 0.05)
    # The place is two steps on. A step before the pick keeps both its landings at the pick and the pick from home
    # the one stance, so the reach margin alone puts the step first.
    plans = list(islice(astar(make(table=(0.50, 0.0, 0.55), **IN_REACH)), 8))
    assert len({(p.g, *p.after[:4]) for p in plans}) == 1  # they tie on the cost and on every key before this one
    orders = [p.foot_orders() for p in plans]  # each foot order comes with either arm
    assert set(orders[:4]) == {("none", "LR"), ("none", "RL")} and set(orders[4:]) == {("L", "R"), ("R", "L")}
    assert [p.idle_steps for p in plans] == [0] * 4 + [1] * 4 and plans[0].after[4:] == (0, -1.5)
    assert plans[0].margin < plans[4].margin


def test_steps_before_a_pick_count_only_where_every_stance_they_start_from_has_it_in_comfortable_reach(monkeypatch):
    monkeypatch.setattr(step_task, "reach_per_step", lambda model: 0.05)
    # In the mapped reach from home, but 0.04 m outside the comfort region: the step brings it inside.
    assert next(astar(make(block=(0.34, 0.0, 0.55), comfort=0.30))).idle_steps == 0
    home = torch.tensor(HOME, dtype=torch.float64)
    # A second stance to start from: beside home; 0.18 m on, where the block is under the shoulders (inside the
    # region) and behind the hands' cells (out of the mapped reach); or 0.12 m back, where the block is 0.02 m outside
    # the region and its near end still on the cells.
    for shift, idle in ((0.02, 1), (0.18, 0), (-0.12, 0)):
        task = make(table=(0.40, 0.0, 0.55), **IN_REACH)
        ahead = home.clone()
        ahead[:, 0] += shift
        two = steps.CandidateStances.start(torch.stack((home, ahead)))
        start = step_task._replace(task.initial_node, stances=two, origin=two)
        pick = follow(task, start, "LeftStep", "LeftMoveFree", "LeftPick")
        assert pick.idle_steps == idle
        held = follow(task, pick, "LeftRetractHolding")
        # The table is in comfortable reach from both landings the pick kept, and a step is taken before the place.
        assert follow(task, held, "RightStep", "LeftMoveHolding", "LeftPlace").idle_steps == idle  # a place adds none
    task = make(**{**IN_REACH, "comfort": None})  # no comfort region: no reach is known to be comfortable
    assert follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick").idle_steps == 0


def test_the_margin_averages_every_pick_and_place_not_only_the_last(monkeypatch):
    wide = torch.tensor([(0.24, 0.20, 0.0), (0.24, 0.30, 0.0)], dtype=torch.float64)
    monkeypatch.setattr(steps, "step_draws", lambda seed, index, facts: (wide, torch.zeros(2, dtype=torch.float64)))
    # The block is one step away and the table one more. Both foot orders end on two stances at the place; stepping
    # left first, only one of the two landings reaches the block.
    task = make(block=(0.42, -0.03, 0.55), table=(0.66, 0.0, 0.55), dims=(0.1, 0.14, 0.1))
    first, second = islice(astar(task), 2)
    assert first.foot_orders() == ("R", "L") and first.reach_counts() == (2, 2)
    assert second.foot_orders() == ("L", "R") and second.reach_counts() == (1, 2)
    assert first.g == second.g and first.approach == second.approach


def test_a_pick_or_place_keeps_its_parents_reach_answers_for_the_stances_it_keeps(monkeypatch):
    asked, real = [], ReachabilityTests.allowed
    monkeypatch.setattr(ReachabilityTests, "allowed", lambda self, *a: asked.append(a[1:]) or real(self, *a))
    task = make(block=(0.435, 0.0, 0.55))  # in reach after FAR, not after NEAR
    stepped = follow(task, task.initial_node, "LeftStep")
    moved = follow(task, stepped, "LeftMoveFree")
    task._allowed(moved, task.pick_target("right", "block"))
    picked = follow(task, moved, "LeftPick")
    assert len(moved.stances) == 2 and len(picked.stances) == 1 and len(moved.reach_tests) >= 2
    before = len(asked)
    for target, (mask, answered) in moved.reach_tests.items():
        got = task._allowed(picked, target)
        fresh = real(task.options, picked.stances.pairs, target)
        assert got[0].tolist() == fresh[0].tolist() and got[1] == fresh[1]
    assert len(asked) == before


# ---- A pick or place is charged its stretch beyond the comfort region, in steps -------------------------------------
# A block 0.34 m away is in the mapped reach from home (its box starts at 0.29, the cells are at 0.30) and, 0.28 m
# away, from NEAR; from FAR (0.22 m) it is not. A reach of d metres to a target the region allows a metres costs
# 11 max(d - a, 0) / the metres one step is worth (RATE, read from the robot's step region), so one step, which here
# shortens the pick and the place by 0.06 m each, pays when it takes more than an eleventh of a step's worth off them.

def test_a_step_is_taken_where_it_shortens_the_stretches_by_more_than_it_costs(monkeypatch):
    monkeypatch.setattr(step_task, "reach_per_step", lambda model: 0.05)
    plan = next(astar(make(block=(0.34, 0.0, 0.55), comfort=0.30)))
    assert plan.foot_orders() in (("L", "none"), ("R", "none")) and plan.steps_taken == 1
    assert plan.g == pytest.approx(1)  # both reaches are inside from NEAR; without the step: 0.08 / 0.05
    assert plan.reach_distances() == pytest.approx((0.28, 0.28)) and (plan.long_reaches, plan.stretch) == (0, 0.0)


def test_a_step_is_taken_where_it_saves_more_stretch_than_a_step_is_worth_over_eleven():
    # 0.04 m of stretch at the pick and at the place, half a step's worth of reach (RATE, 0.16 m): people pay 11 m walked
    # for a metre leaned, so the step to NEAR, which brings both inside, pays.
    plan = next(astar(make(block=(0.34, 0.0, 0.55), comfort=0.30)))
    assert plan.steps_taken == 1 and (plan.long_reaches, plan.stretch) == (0, 0.0) and plan.g == pytest.approx(1)


def test_a_stretch_under_a_steps_worth_over_eleven_takes_no_step():
    plan = next(astar(make(block=(0.34, 0.0, 0.55), comfort=0.335)))  # 0.005 m at each: 11 * 0.01 / 0.16 < 1
    assert (plan.foot_orders(), plan.long_reaches) == (("none", "none"), 2)
    assert plan.g == pytest.approx(0.01 * LEAN) and plan.reach_distances() == pytest.approx((0.34, 0.34))


def test_a_reach_inside_the_comfort_region_costs_nothing():
    plan = next(astar(make(block=(0.34, 0.0, 0.55), comfort=0.36)))
    assert (plan.foot_orders(), plan.g, plan.long_reaches) == (("none", "none"), 0, 0)


def test_a_pick_and_its_place_are_charged_from_one_stance_of_the_set(monkeypatch):
    """Two stances 0.40 m apart, the pick at the first and the place at the second: each reach is free from its own
    nearest stance, but no one stance has both free."""
    import numpy as np
    from cutamp.task_planning.reachability_tests import outside_distances

    task = make(block=(0.05, 0.0, 0.55), table=(0.45, 0.0, 0.55), comfort=0.10)
    monkeypatch.setattr(task.options, "allowed", lambda pairs, target: (np.ones(len(pairs), dtype=bool), True))
    home = torch.tensor(HOME, dtype=torch.float64)
    ahead = home.clone()
    ahead[:, 0] += 0.40
    two = steps.CandidateStances.start(torch.stack((home, ahead)))
    start = step_task._replace(task.initial_node, stances=two, origin=two)
    pick = follow(task, start, "LeftMoveFree", "LeftPick")
    place = follow(task, pick, "LeftRetractHolding", "LeftMoveHolding", "LeftPlace")
    comfort, pairs = task.world.model.comfort, two.pairs.numpy()
    stretch = [[float(outside_distances(pairs[i:i + 1], t, comfort)[0]) for t in place.targets()] for i in range(2)]
    assert stretch[1][0] == pytest.approx(0.35)  # the pick is behind the second stance: by its distance, 0.35 m
    assert min(s[0] for s in stretch) == 0.0 and min(s[1] for s in stretch) == 0.0  # each free from its own stance
    assert place.stances.charge.tolist() == pytest.approx([sum(s) for s in stretch])
    assert min(sum(s) for s in stretch) > 0.1
    assert place.g == pytest.approx(min(sum(s) for s in stretch) * LEAN)
    assert pick.g == 0.0 and pick.stances.charge.tolist() == pytest.approx([s[0] for s in stretch])


SHOULDERS = {"left": (0.0, 0.1, 0.6), "right": (0.0, -0.1, 0.6)}  # level with the blocks: the slice is the radius


def reaching(task, monkeypatch, *more):
    """``task`` with a hand map that reaches every target from every stance, and its first node, standing at home
    and on the sole pairs ``more``."""
    import numpy as np

    monkeypatch.setattr(task.options, "allowed", lambda pairs, target: (np.ones(len(pairs), dtype=bool), True))
    stances = steps.CandidateStances.start(torch.tensor((HOME, *more), dtype=torch.float64))
    return task, step_task._replace(task.initial_node, stances=stances, origin=stances)  # its reach tests asked anew


def test_a_block_a_waist_turn_reaches_adds_no_step(monkeypatch):
    from math import radians

    side = (0.3 * cos(radians(60)), 0.1 + 0.3 * sin(radians(60)), 0.6)  # 60 degrees to the left of the left shoulder
    for turn, charged in ((0.0, True), (radians(20), False)):
        task, start = reaching(make(block=side, comfort=ComfortReach(SHOULDERS, 0.5, turn=turn)), monkeypatch)
        pick = follow(task, start, "LeftMoveFree", "LeftPick")
        # In comfort with the waist turned: no charge for a step to save.
        assert (pick.stretch > 0.05, pick.long_reaches, pick.g > 0) == (charged, int(charged), charged)


def test_a_block_behind_the_robot_is_charged_and_the_stance_that_faces_it_is_not(monkeypatch):
    import numpy as np

    region = ComfortReach(SHOULDERS, 0.5)
    about = ((0.0, 0.1, np.pi), (0.0, 0.3, np.pi))  # turned round to face it
    task, two = reaching(make(block=(-0.3, 0.1, 0.6), comfort=region), monkeypatch, about)
    pick = follow(task, two, "LeftMoveFree", "LeftPick")
    assert pick.reach_distance == pytest.approx(0.3) and region.allowance("left", 0.6) == 0.5  # in the sphere from both
    assert pick.stances.charge.tolist() == pytest.approx([0.3, 0.0], abs=1e-5)  # behind the shoulders' line: 0.3 m
    assert (pick.stretch, pick.long_reaches, pick.g) == (0.0, 0, 0.0)  # the plan is priced from the stance facing it
    alone = follow(task, reaching(task, monkeypatch)[1], "LeftMoveFree", "LeftPick")
    assert alone.stretch == pytest.approx(0.3, abs=1e-5) and alone.g == pytest.approx(0.3 * LEAN, abs=1e-3)


def test_the_step_cap_reads_the_nearest_centre(monkeypatch):
    from math import ceil, hypot

    # A block on the floor between the feet: 0.1 m from each shoulder, but 0.38 m from where people bend to pick.
    low = ComfortReach({"left": (0.0, 0.1, 1.0), "right": (0.0, -0.1, 1.0)}, 0.5, ankle_x=-0.04, low_top=0.62,
                       spots=((0.10, 0.40, 0.12, 0.10), (0.60, 0.46, 0.09, 0.08)))
    task = make(block=(0.0, 0.0, 0.10), comfort=low)
    assert task.steps_worth(task.initial_node) == ceil(hypot(0.36, 0.12) / RATE) == 3
    # no low part: the shoulder's alone
    bare, node = reaching(make(block=(0.0, 0.0, 0.10), comfort=ComfortReach(low.shoulders, 0.5)), monkeypatch)
    assert bare.steps_worth(node) == 1


def test_a_target_the_hand_reaches_from_no_stance_is_allowed_a_step_of_each_foot(monkeypatch):
    import numpy as np

    # The block is on the centre of both arms' low part: no step is worth its reach. Where the hand map reaches it
    # from no stance, only steps can bring it in reach, so each foot may step once (the search would end otherwise).
    low = ComfortReach(SHOULDERS, 0.4, ankle_x=-0.04, low_top=0.62,
                       spots=((0.10, 0.40, 0.0, 0.10), (0.60, 0.46, 0.0, 0.08)))
    task, node = reaching(make(block=(0.36, 0.0, 0.10), comfort=low), monkeypatch)
    assert task.steps_worth(node) == 0
    monkeypatch.setattr(task.options, "allowed", lambda pairs, target: (np.zeros(len(pairs), dtype=bool), True))
    unreached = step_task._replace(node, stances=node.stances)  # its reach tests asked anew
    assert task.steps_worth(unreached) == 2
    assert {n.operator.operator.name for n in task.successors(unreached)} >= {"LeftStep", "RightStep"}


def test_rounding_noise_in_a_reach_is_worth_no_step(monkeypatch):
    task, node = reaching(make(comfort=0.5), monkeypatch)
    monkeypatch.setattr(step_task, "reach_distance", lambda *a: 1e-17)  # a centre inside a place's patch, by rounding
    assert task.steps_worth(node) == 0


def test_without_a_comfort_region_every_charge_stays_zero():
    plan = next(astar(make()))
    assert plan.g == plan.steps_taken == 0 and plan.stances.charge.tolist() == [0.0]


def test_the_region_allows_a_reach_by_its_targets_height():
    # Shoulders level with the block: the pick, 0.34 m away, is inside a sphere of 0.345 m. The place is on top of
    # the block's own spot, higher, where the sphere's slice is smaller than 0.34 m.
    region = ComfortReach({"left": (0.0, 0.0, 0.55), "right": (0.0, 0.0, 0.55)}, 0.345)
    task = make(block=(0.34, 0.0, 0.55), comfort=region)
    pick = follow(task, task.initial_node, "LeftMoveFree", "LeftPick")
    assert (pick.long_reaches, pick.stretch, pick.g) == (0, 0.0, 0)
    place = follow(task, pick, "LeftRetractHolding", "LeftMoveHolding", "LeftPlace")
    height = task.place_target("left", "block", "table").center[2]
    assert height > 0.55 and place.long_reaches == 1
    assert place.stretch == pytest.approx(0.34 - region.allowance("left", height))
    assert place.g == pytest.approx(place.stretch * LEAN)


def test_the_metres_a_step_is_worth_are_half_the_farthest_landing_ahead_the_step_region_accepts():
    from cutamp.robots import load_t2
    from cutamp.stepping.step_region import load_step_region

    assert reach_per_step(T1) == pytest.approx(0.16) and reach_per_step(load_t2()) == pytest.approx(0.21)
    region = load_step_region(T1)
    ahead = region.xs[region.accepted.any(axis=(0, 2, 3))].max()
    assert reach_per_step(T1) == ahead / 2 and not region.accepted[:, region.xs > ahead].any()


def test_two_steps_are_taken_before_a_place_they_bring_near(monkeypatch):
    # The pick is 0.15 m away and the place 0.34 m. One step before the place leaves it at 0.28 m; the second brings
    # the middle of the feet to 0.18 or 0.24 m, from where the near cells reach it.
    monkeypatch.setattr(step_task, "reach_per_step", lambda model: 0.05)
    plans = list(astar(make(block=(0.15, 0.0, 0.55), table=(0.34, 0.0, 0.55), comfort=0.20,
                            cells=(*CELLS, (0.15, 0.005, 0.555), (0.15, 0.005, 0.655)))))
    first = plans[0]
    assert first.foot_orders() in (("none", "LR"), ("none", "RL")) and (first.long_reaches, first.stretch) == (0, 0.0)
    assert first.g == pytest.approx(2)
    standing = [p for p in plans if p.foot_orders() == ("none", "none")]
    assert standing and standing[0].long_reaches == 1 and standing[0].g == pytest.approx(11 * (0.34 - 0.20) / 0.05)
    assert first.g < standing[0].g


def test_of_two_plans_with_as_many_long_reaches_the_smaller_stretch_comes_first():
    node = make().initial_node
    near, far = (dataclasses.replace(node, long_reaches=1, stretch=s, approach=a) for s, a in ((0.1, 2.0), (0.2, 1.0)))
    assert near.after < far.after


def test_a_pick_keeps_every_landing_that_reaches_and_the_maps_answers_for_them():
    # From home the block at 0.40 m is out of reach; NEAR reaches it at 0.34 m, FAR at 0.28 m.
    for comfort in (0.30, 0.35, 0.10):  # FAR alone inside the region, both, neither
        task = make(block=(0.40, 0.0, 0.55), comfort=comfort)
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
    # Both landings reach the pick (0.34 and 0.28 m) and the place (0.345 and 0.285 m); only FAR's place is inside
    # the region, and both are kept.
    task = make(block=(0.40, 0.0, 0.55), table=(0.405, 0.0, 0.55), comfort=0.342)
    pick = follow(task, task.initial_node, "LeftStep", "LeftMoveFree", "LeftPick")
    assert pick.stances.paths.tolist() == [[list(NEAR)], [list(FAR)]]
    mask, known = pick.reach_tests[task.place_target("left", "block", "table")]
    assert known and mask.tolist() == [True, True]
    place = follow(task, pick, "LeftRetractHolding", "LeftMoveHolding", "LeftPlace")
    assert place.stances.paths.tolist() == [[list(NEAR)], [list(FAR)]] and place.long_reaches == 0


def test_a_long_reach_does_not_shift_the_draws_of_a_later_step(monkeypatch):
    drawn, real = [], steps.stepped
    monkeypatch.setattr(steps, "stepped", lambda *a, **kw: drawn.append(a[3]) or real(*a, **kw))  # a[3]: its number
    task = make(block=(0.34, 0.0, 0.55), comfort=0.10)
    held = follow(task, task.initial_node, "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    assert (held.steps_taken, held.long_reaches) == (0, 1) and held.g == pytest.approx(0.24 * LEAN)
    follow(task, held, "LeftStep", "LeftMoveHolding")
    assert drawn == [0]  # the plan's first step, as the sampler counts it


def test_the_first_step_after_a_long_reach_starts_the_plans_steps(monkeypatch):
    # Only a step that is not the plan's first enters a scene it did not start from; a long reach before it is no step.
    entered = []
    monkeypatch.setattr(steps, "entering", lambda stances, *a: entered.append(1) or stances)
    task = make(block=(0.34, 0.0, 0.55), comfort=0.10)
    held = follow(task, task.initial_node, "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    follow(task, held, "LeftStep", "LeftMoveHolding")
    assert entered == []


def test_without_a_comfort_region_no_reach_costs_anything():
    plan = next(astar(make(block=(0.34, 0.0, 0.55))))
    assert (plan.foot_orders(), plan.g, plan.long_reaches) == (("none", "none"), 0, 0)
    assert plan.reach_distances() == (None, None)
