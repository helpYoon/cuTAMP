"""The plan search's task: steps as actions, reach as the precondition of a pick or a place."""

from itertools import islice
from math import dist
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from cutamp.domain import t1_domain
from cutamp.task_planning import landing_options
from cutamp.task_planning.astar import astar
from cutamp.task_planning.landing_options import LandingOptions, _tuples
from cutamp.task_planning.reachability import ReachMap, apply_command
from cutamp.task_planning.step_task import StepTask

HOME = ((0.0, 0.10, 0.0), (0.0, -0.10, 0.0))
NEAR, FAR = (0.12, 0.20, 0.0), (0.24, 0.20, 0.0)  # left-foot commands: the stance frame moves 0.06 and 0.12 m forward
CELLS = ((0.3, 0.005, 0.555), (0.3, 0.005, 0.655))  # where a mapped hand reaches, in the stance frame


def make(*, block=(0.3, 0.0, 0.55), table=None, arms=("left", "right"), commands=(NEAR, FAR), dims=(0.1, 0.1, 0.1),
         junk=None):
    """A task to put ``block`` on ``table`` (by default at the block's own pose, so its top is one box higher), with
    the hands of ``arms`` reaching ``CELLS`` from any stance and the other hand unmapped. ``junk`` is the pose of a
    second movable the goal does not mention."""
    poses = {"block": block, "table": block if table is None else table, "junk": junk}
    world = SimpleNamespace(
        initial_state=t1_domain.get_initial_state(["block"] + (["junk"] if junk else []), ["table"]),
        goal_state=frozenset([t1_domain.On.ground("block", "table")]),
        get_object=lambda name: SimpleNamespace(name=name, pose=(*poses[name], 1, 0, 0, 0), dims=dims),
        arm_home_ee_world={"left": torch.tensor([0.0, 0.2, 0.5]), "right": torch.tensor([0.0, -0.2, 0.5])},
    )
    atlas = ReachMap(0.01, {"home_soles": HOME, "sole_box_m": [0.20, 0.08], "foot_height_m": 0.04366})
    atlas.add_stance(HOME, [dict(arm=arm, posture="stand", points=CELLS, q=[[0.0]] * 2, margin=[0.06] * 2)
                            for arm in arms])
    with mock.patch.object(landing_options, "COMMANDS", commands):  # the menu the options are built on
        options = LandingOptions(atlas)
    return StepTask(options, world, t1_domain.all_t1_operators, HOME)


def follow(task, node, *names):
    """The node after the actions ``names`` from ``node``: an operator name, or ``(operator name, command)`` for a
    step. Exactly one successor must match each."""
    for name in names:
        name, command = name if isinstance(name, tuple) else (name, None)
        (node,) = [s for s in task.successors(node) if s.operator.operator.name == name and s.command == command]
    return node


def offered(task, node):
    return {s.operator.operator.name for s in task.successors(node)}


def test_a_step_has_one_successor_per_legal_menu_command():
    task = make()
    steps = [s for s in task.successors(task.initial_node) if s.operator.operator.name == "LeftStep"]
    assert [s.command for s in steps] == [NEAR, FAR]
    assert [s.feet for s in steps] == [_tuples(apply_command(HOME, "L", c)) for c in (NEAR, FAR)]
    assert all(s.g == 1 and s.history == ("L",) for s in steps)
    mirrored = [s.command for s in task.successors(task.initial_node) if s.operator.operator.name == "RightStep"]
    assert mirrored == [(x, -y, -yaw) for x, y, yaw in (NEAR, FAR)]


def test_a_foot_steps_once_between_picks():
    task = make()
    stepped = follow(task, task.initial_node, ("LeftStep", NEAR))
    assert "LeftStep" not in offered(task, stepped) and "RightStep" in offered(task, stepped)
    picked = follow(task, task.initial_node, "LeftMoveFree", "LeftPick", "LeftRetractHolding")
    assert {"LeftStep", "RightStep"} <= offered(task, picked)


def test_a_pick_is_offered_only_from_a_stance_in_reach():
    task = make(block=(0.45, 0.0, 0.55))  # 0.09 m beyond the hands' reach from the home stance
    assert "LeftPick" not in offered(task, follow(task, task.initial_node, "LeftMoveFree"))
    short = follow(task, task.initial_node, ("LeftStep", NEAR), "LeftMoveFree")
    assert "LeftPick" not in offered(task, short)
    pick = follow(task, task.initial_node, ("LeftStep", FAR), "LeftMoveFree", "LeftPick")
    assert pick.g == 1 and pick.reach == 0 and not pick.missing_reach


def test_a_place_is_offered_only_from_a_stance_in_reach():
    task = make(table=(0.45, 0.0, 0.45))  # the block is in reach at home; its place on the table is 0.09 m beyond
    picked = follow(task, task.initial_node, "LeftMoveFree", "LeftPick")
    assert picked.h == 1  # the retract gives the feet back: a step can still come before the place
    held = follow(task, picked, "LeftRetractHolding")
    assert held.h == 1
    assert "LeftPlace" not in offered(task, follow(task, held, "LeftMoveHolding"))
    place = follow(task, held, ("LeftStep", FAR), "LeftMoveHolding", "LeftPlace")
    assert place.g == 1 and task.goal_reached(place)


def test_a_pick_with_a_sole_on_the_object_is_not_offered():
    task = make(block=(0.0, 0.1, 0.025), dims=(0.05, 0.05, 0.05), arms=())  # under the left sole; no hand is mapped
    for arm in ("Left", "Right"):
        assert f"{arm}Pick" not in offered(task, follow(task, task.initial_node, f"{arm}MoveFree"))
    clear = make(block=(0.3, 0.3, 0.025), dims=(0.05, 0.05, 0.05), arms=())
    assert "LeftPick" in offered(clear, follow(clear, clear.initial_node, "LeftMoveFree"))


def test_no_map_answer_counts_as_in_reach_and_sets_the_flag():
    task = make(block=(0.9, 0.0, 0.55), arms=("left",))  # far beyond the left hand; the right hand has no map
    pick = follow(task, task.initial_node, "RightMoveFree", "RightPick")
    assert pick.reach is None and pick.missing_reach and pick.after[0] is True
    assert follow(task, pick, "RightRetractHolding").missing_reach  # the flag stays on the path


def test_the_heuristic_is_zero_in_reach_and_one_out_of_reach():
    task = make(block=(0.45, 0.0, 0.55))
    root = task.initial_node
    assert root.h == 1 and root.d == pytest.approx(0.09) and task.heuristic(root) == 1
    short, far = (follow(task, root, ("LeftStep", c)) for c in (NEAR, FAR))
    assert (short.h, far.h) == (1, 0) and 0 < short.d < root.d and far.d == 0
    assert follow(task, root, "LeftMoveFree").h == 1  # out of reach stays 1 whatever else may come first
    done = follow(task, far, "LeftMoveFree", "LeftPick", "LeftRetractHolding", "LeftMoveHolding", "LeftPlace")
    assert task.goal_reached(done) and (done.h, done.d) == (0, 0)


def test_the_approach_is_measured_from_the_feet_before_the_picks_own_steps():
    task = make(block=(0.45, 0.0, 0.55))
    pick = follow(task, task.initial_node, ("LeftStep", FAR), "LeftMoveFree", "LeftPick")
    assert pick.approach == pytest.approx(dist((0.0, 0.2, 0.5), (0.45, 0.0, 0.55)))  # the palm at the home stance
    assert pick.anchor == pick.feet != HOME


def test_two_arms_to_the_same_goal_are_two_plans():
    first, second = islice(astar(make()), 2)
    arms = [{op.operator.metadata.arm for op in node.extract_solution() if op.operator.metadata.is_actionable}
            for node in (first, second)]
    assert sorted(map(tuple, arms)) == [("left",), ("right",)] and first.key != second.key
    assert first.g == second.g == 0  # in reach from the home stance: no step


def test_the_search_steps_only_as_far_as_reach_needs():
    plan = next(astar(make(block=(0.45, 0.0, 0.55))))
    assert plan.g == 1 and plan.foot_orders() in (("L", "none"), ("R", "none"))
    assert plan.reach_misses() == (0.0, 0.0)
    assert list(astar(make(block=(1.5, 0.0, 0.55)))) == []  # beyond two steps of this menu: no plan


def test_foot_orders_group_the_steps_before_each_pick_or_place():
    task = make(arms=("left",))  # the right hand is unmapped, so its pick and place are offered from any stance
    right = (NEAR[0], -NEAR[1], 0.0)
    node = follow(task, task.initial_node, ("LeftStep", NEAR), ("RightStep", right), "RightMoveFree", "RightPick",
                  "RightRetractHolding", "RightMoveHolding", "RightPlace")
    assert node.foot_orders() == ("LR", "none") and node.reach_misses() == (None, None)
    assert [t.arm for t in node.targets()] == ["right", "right"]
    assert [op.operator.name for op in node.extract_solution()][:2] == ["LeftStep", "RightStep"]


def test_a_plan_may_handle_an_object_the_goal_does_not_need():
    # The block is out of reach at home; the other movable is in reach. Picking it up first is a legal plan.
    plans = list(astar(make(block=(0.45, 0.0, 0.55), junk=(0.3, 0.0, 0.55))))
    through_junk = [p for p in plans if any(name.endswith(":junk") or ":junk:" in name for name in p.history)]
    assert through_junk and len(through_junk) < len(plans)
    assert plans[0].g == 1 and not any("junk" in name for name in plans[0].history)  # the direct plan comes first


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
        gaps = {i: order for i, order in enumerate(plan.foot_orders()) if order != "none"}
        bare = skeleton_through(world.initial_state, world.goal_state, *actions)
        expected = with_steps(bare, gaps, world.initial_state, world.goal_state)
        assert [op.name for op in plan.extract_solution()] == [op.name for op in expected]
