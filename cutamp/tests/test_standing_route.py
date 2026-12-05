"""A robot that cannot step plans standing: the search offers no step and asks no reach map, and the run loads no
stepping model. Both robots step; the robot here is the T2 without its stepping facts (``step`` None)."""

import dataclasses
import math
from types import SimpleNamespace

import pytest
import torch

import cutamp.algorithm as alg
from cutamp.config import TAMPConfiguration
from cutamp.domain import t1_domain
from cutamp.motion.step_preview import PredictedSteppedMotion
from cutamp.optimization.loop.plan_optimization import optimize_plan
from cutamp.optimization.loop.plan_result import PlanInputs, PlanResult, PlanRow
from cutamp.optimization.objective.judging import CostReducer
from cutamp.robots import load_model
from cutamp.scripts.utils import default_constraint_to_mult
from cutamp.stepping.stance import planar
from cutamp.stepping.step_validation import StepStateAdapter
from cutamp.task_planning import landing_options
from cutamp.task_planning.astar import astar
from cutamp.task_planning.plan_search import RankedPlan
from cutamp.task_planning.step_task import StepTask
from cutamp.tests import test_search_loop
from cutamp.tests.conftest import (
    BLOCKS_T1_ACTIONS,
    default_checker,
    landing_predictor,
    needs_cuda,
    needs_graspgenx,
    skeleton_through,
    with_steps,
)
from cutamp.tests.t2_scene import _boom, no_step_world
from cutamp.tests.test_step_task import follow, offered

harness = test_search_loop.harness  # taken by assignment, as t2_scene's fixtures are (an imported fixture trips F811)
HOME = ((0.0, 0.10, 0.0), (0.0, -0.10, 0.0))


def _t2_that_cannot_step(monkeypatch):
    """The run's T2 (``alg.load_model("t2")``) without its stepping facts, for the rest of the test."""
    model, load = dataclasses.replace(load_model("t2"), step=None), alg.load_model
    monkeypatch.setattr(alg, "load_model", lambda name: model if name == "t2" else load(name))


def test_a_robot_that_cannot_step_loads_no_stepping_model_or_reach_map_and_is_offered_no_step(harness, monkeypatch):
    run, _, _ = harness
    _t2_that_cannot_step(monkeypatch)
    monkeypatch.setattr(alg, "_load_predictor", _boom)
    monkeypatch.setattr(landing_options, "load_landing_options", _boom)
    monkeypatch.setattr(alg, "_refine_step_schedule", lambda *a, **kw: PlanResult([], None, "unresolved"))
    torch.manual_seed(7)
    _, n, m = run(robot="t2")  # the T2's model, stepping facts removed, on the harness's world, block and left hand
    assert n == 0 and not m["found_solution"] and m["status"] == "unresolved"
    assert m["step_search"] == {"map": None, "seed": 7}
    (attempt,) = m["step_attempts"]  # one pick and one place, standing; then the search runs out
    assert attempt["step_count"] == 0 and attempt["orders"] == ["none", "none"]
    assert not any("Step(" in op for op in attempt["skeleton"])
    assert attempt["map_reaches"] == [False, False] and attempt["missing_reach_evidence"]  # no map, so no answer
    assert attempt["reach_pairs"] == [1, 1]  # the standing pair, kept by the pick and by the place


def test_a_standing_start_scene_is_refused_on_a_robot_that_cannot_step(harness, monkeypatch, tmp_path):
    # The harness stubs the sampler load and leaves the landing bundle missing.
    _t2_that_cannot_step(monkeypatch)
    monkeypatch.setattr(alg, "setup_cutamp", lambda *a, **kw: pytest.fail("set up a scene it refuses"))
    scene = SimpleNamespace(robot_start="synthetic_standing", name="standing-start")
    cfg = TAMPConfiguration(robot="t2", enable_visualizer=False, experiment_root=str(tmp_path))
    with pytest.raises(ValueError, match="t2 cannot step"):
        alg.run_cutamp(scene, cfg, SimpleNamespace(cost_config={}), SimpleNamespace(constraint_config={}),
                       experiment_id="test")


def _standing_task(block, comfort=None):
    """The search on the T2's soles with no step operators, for putting a 5 cm block at ``block`` on a 5 cm table at
    the same place. Its ``model`` has only ``comfort``: a search that never steps reads no step facts."""
    things = {name: SimpleNamespace(name=name, pose=(*block, 1, 0, 0, 0), dims=(0.05, 0.05, 0.05))
              for name in ("block", "table")}
    world = SimpleNamespace(
        initial_state=t1_domain.get_initial_state(["block"], ["table"]),
        goal_state=frozenset([t1_domain.On.ground("block", "table")]),
        get_object=things.__getitem__, movables=[things["block"]], statics=[things["table"]],
        arm_home_ee_world={"left": torch.tensor([0.0, 0.2, 0.5]), "right": torch.tensor([0.0, -0.2, 0.5])},
        model=SimpleNamespace(comfort=comfort),
    )
    return StepTask(landing_options.StandingOptions(load_model("t2")), world, t1_domain.all_t1_operators, HOME,
                    seed=0, step_operators=())


def test_the_search_still_refuses_a_pick_under_a_foot():
    under = _standing_task((0.0, 0.10, 0.025))  # centred on the left sole, below the T2's foot height
    assert not {"LeftStep", "RightStep"} & offered(under, under.initial_node)
    for arm in ("Left", "Right"):
        assert f"{arm}Pick" not in offered(under, follow(under, under.initial_node, f"{arm}MoveFree"))
    assert list(astar(under)) == []
    ahead = _standing_task((0.40, 0.10, 0.025))  # the same block 0.4 m ahead of the left sole
    pick = follow(ahead, ahead.initial_node, "LeftMoveFree", "LeftPick")
    assert pick.answered is False and pick.missing_reach and pick.count == 1 and pick.g == 0
    plans = list(astar(ahead))  # one per hand
    assert len(plans) == 2
    assert all(p.g == 0 and p.foot_orders() == ("none", "none") and p.reach_counts() == (1, 1) for p in plans)


def test_a_robot_that_cannot_step_still_gets_a_plan_per_hand_beyond_the_comfort_region():
    plans = list(astar(_standing_task((0.90, 0.10, 0.025), load_model("t2").comfort)))
    assert [(p.g, p.long_reaches, p.steps_taken) for p in plans] == [(0, 2, 0)] * 2  # a long pick and a long place each; with no step to buy, a reach costs nothing


def test_a_standing_plan_with_motion_is_standing_motion(harness, monkeypatch):
    run, _, _ = harness
    _t2_that_cannot_step(monkeypatch)
    monkeypatch.setattr(alg, "_load_predictor", _boom)
    monkeypatch.setattr(landing_options, "load_landing_options", _boom)
    monkeypatch.setattr(alg, "play_curobo_motion", lambda *a: None)
    row = PlanRow(1, {}, 0.0, {"com_center_distances_m": [0.02], "human_cost": 0.0, "score": 0.0, "rank": 0.0,
                               "joint_effort": 0.0},
                  ["motion"])
    monkeypatch.setattr(alg, "_refine_step_schedule", lambda *a, **kw: PlanResult([row], None, "model_feasible"))
    motion, n, m = run(robot="t2", curobo_plan=True)
    assert motion == ["motion"] and n == 1 and m["total_steps"] == 0 and m["status"] == "standing_motion"


def _pick(obj, arm):
    """A pick of ``obj`` with ``arm``, as much of a ground operator as the run reads from it."""
    meta = SimpleNamespace(action_type="pick", arm=arm)
    return SimpleNamespace(name=f"{arm}Pick({obj})", values=(obj,), operator=SimpleNamespace(metadata=meta))


@pytest.mark.parametrize("robot,calls,keys", [
    ("t1", [("left", ["block", "cup"])], {"block": 1, "cup": 1}),
    ("t2", [("left", ["block"]), ("right", ["cup", "block"])],
     {("block", "left"): 1, ("cup", "right"): 2, ("block", "right"): 2}),
])
def test_grasps_are_made_once_per_hand_description(harness, monkeypatch, robot, calls, keys):
    """One grasp call per distinct GraspGenX description among the arms that pick, each with its own counts, its sets
    kept per object on the T1 (whose arms share a description) and per object and arm on the T2 (whose hands have one
    each). The skeleton picks the block with the left hand, then the cup and the block with the right. Every call asks
    for ``GRASP_PROPOSALS``, whatever the number of candidates."""
    from cutamp.robots.model import load_sweep_volume
    from cutamp.sampling.grasps import GRASP_PROPOSALS
    from cutamp.task_planning import plan_search

    run, _, world = harness
    model = load_model(robot)
    sha = {arm: load_sweep_volume(path)["sha256"] for arm, path in model.sweep_volume.items()}
    made = []

    def grasp_sets(objs, device, *, max_grasps, counts, sweep_volume):
        assert max_grasps == GRASP_PROPOSALS
        assert counts == {} and all(counts is not c for _, _, c in made)  # a new counts dict for every call
        made.append((sweep_volume["sha256"], [o.name for o in objs], counts))
        counts.update({o.name: len(made) for o in objs})
        return {o.name: f"set{len(made)}:{o.name}" for o in objs}

    skeleton = [_pick("block", "left"), _pick("cup", "right"), _pick("block", "right")]
    proposal = SimpleNamespace(skeleton=skeleton, orders=("none",) * 3, step_count=0, cost=(0, 0), arm_approach_m=0.0,
                               reach=(True,) * 3, pairs=(1,) * 3, reach_m=(None,) * 3, long_reaches=0)
    monkeypatch.setattr(alg, "grasp_sets", grasp_sets)
    monkeypatch.setattr(alg, "_load_predictor", lambda config, model: object())
    monkeypatch.setattr(alg, "_refine_step_schedule", lambda *a, **kw: PlanResult([], None, "unresolved"))
    # Proposed twice: the second time every pick has its grasps, so nothing new is made.
    monkeypatch.setattr(plan_search, "plan_search", lambda *a, **kw: iter([proposal, proposal]))
    _, _, m = run(robot=robot)
    assert [(s, names) for s, names, _ in made] == [(sha[arm], names) for arm, names in calls]
    assert world.grasps == {key: f"set{call}:{key if isinstance(key, str) else key[0]}" for key, call in keys.items()}
    assert m["grasp_proposals_by_object"] == {key if isinstance(key, str) else ":".join(key): call
                                              for key, call in keys.items()}
    assert m["grasp_generation_calls"] == len(calls) and len(m["step_attempts"]) == 2


def _standing_proposal(world, gaps=None):
    """blocks_t1's plan through ``BLOCKS_T1_ACTIONS`` (:func:`skeleton_through`), with the steps of ``gaps`` (pick or
    place index -> foot order, :func:`with_steps`; none by default), as the plan search hands it on."""
    initial, goal = world.initial_state, world.goal_state
    gaps = gaps or {}
    skeleton = with_steps(skeleton_through(initial, goal, *BLOCKS_T1_ACTIONS), gaps, initial, goal)
    return RankedPlan(skeleton, tuple(gaps.get(j, "none") for j in range(len(BLOCKS_T1_ACTIONS))), 0.0)


def _worst(a, b):
    """The largest absolute difference between ``a`` and ``b`` over every number they hold, through dicts, lists and
    tuples (a NaN equals a NaN); infinite where their keys, lengths, a tensor's shape or dtype, or any value that is
    not a number differ."""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if (a.shape, a.dtype) != (b.shape, b.dtype):
            return math.inf
        x, y = a.detach().double(), b.detach().double()
        same = (x == y) | (x.isnan() & y.isnan())
        return torch.where(same, 0.0, (x - y).abs().nan_to_num(math.inf)).max().item() if x.numel() else 0.0
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return math.inf
        return max((_worst(a[key], b[key]) for key in a), default=0.0)
    if isinstance(a, (list, tuple)) and type(a) is type(b):
        return max((_worst(x, y) for x, y in zip(a, b)), default=0.0) if len(a) == len(b) else math.inf
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers) and not isinstance(a, bool) and not isinstance(b, bool):
        return 0.0 if a == b or (math.isnan(a) and math.isnan(b)) else math.fabs(a - b)
    return 0.0 if type(a) is type(b) and a == b else math.inf


@needs_cuda
@needs_graspgenx
def test_a_model_that_cannot_step_refuses_a_stepped_skeleton(real_world):
    world = no_step_world(real_world)
    config = TAMPConfiguration(num_particles=64, enable_visualizer=False)
    result = optimize_plan(_standing_proposal(world, {0: "L"}), world, config,
                           CostReducer(default_constraint_to_mult.copy()), default_checker(), inputs=PlanInputs(),
                           predictor=None, timer=None, visualizer=None, deadline=None)
    assert result.status == "unresolved" and result.rows == []
    assert result.reason == f"the {world.model.name} model cannot step"


def _pick_skeleton(world):
    """The task plan that picks block3 with the left hand and ends holding it, with no steps (:func:`skeleton_through`)."""
    holding = next(f for f in t1_domain.all_t1_fluents if f.name == "LeftHolding")
    return skeleton_through(world.initial_state, frozenset([holding.ground("block3")]), ("LeftPick", "block3"))


@needs_cuda
@needs_graspgenx
def test_the_no_step_route_stands_on_the_planners_sole_frames(real_world):
    """A robot that cannot step has no stepping model, so the motion check has no adapter and stands the robot on its
    own sole frames at its start. On the T1 they lie within the stepping model's 0.05 mm of its soles."""
    motion = PredictedSteppedMotion(_pick_skeleton(real_world), {}, {}, None, no_step_world(real_world), None)
    assert motion.adapter is None
    assert torch.equal(motion.stance, planar(real_world.stance_soles))
    adapter = StepStateAdapter(landing_predictor(), real_world.model)
    model_feet = adapter.predictor.model.feet(adapter.physical(real_world.q_init[None]))[0][0]
    assert (motion.stance[:, :2] - model_feet[:, :2]).norm(dim=-1).max() < 5e-5     # the stepping model's sole: 0.05 mm
