"""A robot that cannot step plans standing: the search offers no step and asks no reach map, and the run loads no
stepping model."""

import dataclasses
import math
from types import SimpleNamespace

import pytest
import torch

import cutamp.algorithm as alg
from cutamp.config import TAMPConfiguration
from cutamp.domain import t1_domain
from cutamp.motion import step_preview
from cutamp.motion.step_preview import PredictedSteppedMotion, check_arm_motion
from cutamp.optimization.loop.plan_optimization import optimize_plan, start_optimization
from cutamp.optimization.loop.plan_result import PlanInputs, PlanResult, PlanRow, final_rows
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
    run_optimizer,
    skeleton_through,
    with_steps,
)
from cutamp.tests.t2_scene import _boom, no_step_world
from cutamp.tests.test_step_task import follow, offered
from cutamp.utils.timer import TorchTimer

harness = test_search_loop.harness  # taken by assignment, as t2_scene's fixtures are (an imported fixture trips F811)
HOME = ((0.0, 0.10, 0.0), (0.0, -0.10, 0.0))


def test_a_robot_that_cannot_step_loads_no_stepping_model_or_reach_map_and_is_offered_no_step(harness, monkeypatch):
    run, _, _ = harness
    monkeypatch.setattr(alg, "_load_predictor", _boom)
    monkeypatch.setattr(landing_options, "load_landing_options", _boom)
    monkeypatch.setattr(alg, "_refine_step_schedule", lambda *a, **kw: PlanResult([], None, "unresolved"))
    torch.manual_seed(7)
    _, n, m = run(robot="t2")  # the T2's model on the harness's world, block and left-hand operators
    assert n == 0 and not m["found_solution"] and m["status"] == "unresolved"
    assert m["step_search"] == {"map": None, "seed": 7}
    (attempt,) = m["step_attempts"]  # one pick and one place, standing; then the search runs out
    assert attempt["step_count"] == 0 and attempt["orders"] == ["none", "none"]
    assert not any("Step(" in op for op in attempt["skeleton"])
    assert attempt["map_reaches"] == [False, False] and attempt["missing_reach_evidence"]  # no map, so no answer
    assert attempt["reach_pairs"] == [1, 1]  # the standing pair, kept by the pick and by the place


def test_a_standing_start_scene_is_refused_on_the_t2(harness, monkeypatch, tmp_path):                 # Review Focus 1
    # The harness stubs the sampler load and leaves the landing bundle missing.
    monkeypatch.setattr(alg, "setup_cutamp", lambda *a, **kw: pytest.fail("set up a scene it refuses"))
    scene = SimpleNamespace(robot_start="synthetic_standing", name="standing-start")
    cfg = TAMPConfiguration(robot="t2", enable_visualizer=False, experiment_root=str(tmp_path))
    with pytest.raises(ValueError, match="t2 cannot step"):
        alg.run_cutamp(scene, cfg, SimpleNamespace(cost_config={}), SimpleNamespace(constraint_config={}),
                       experiment_id="test")


def _standing_task(block):
    """The search on the T2's soles with no step operators, for putting a 5 cm block at ``block`` on a 5 cm table at
    the same place. The world has no ``model``: a search that never steps reads no step facts."""
    things = {name: SimpleNamespace(name=name, pose=(*block, 1, 0, 0, 0), dims=(0.05, 0.05, 0.05))
              for name in ("block", "table")}
    world = SimpleNamespace(
        initial_state=t1_domain.get_initial_state(["block"], ["table"]),
        goal_state=frozenset([t1_domain.On.ground("block", "table")]),
        get_object=things.__getitem__, movables=[things["block"]], statics=[things["table"]],
        arm_home_ee_world={"left": torch.tensor([0.0, 0.2, 0.5]), "right": torch.tensor([0.0, -0.2, 0.5])},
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


@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_the_run_says_the_t2_plans_standing_only(monkeypatch, caplog, tmp_path, robot):             # Review Focus 1
    import cutamp.scripts.run_cutamp as rc

    monkeypatch.setattr(rc, "run_cutamp", lambda *a, **kw: (None, 0, {}))
    cfg = TAMPConfiguration(robot=robot, enable_visualizer=False, experiment_root=str(tmp_path))
    rc.cutamp_demo(SimpleNamespace(name="blocks_t1"), cfg, experiment_id="no-plan")
    assert "No complete motion was found." in caplog.text
    says = "The t2 plans standing only: a target out of standing reach has no plan." in caplog.text
    assert says == (robot == "t2")


def test_a_standing_plan_with_motion_is_standing_motion(harness, monkeypatch):
    run, _, _ = harness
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
    each). The skeleton picks the block with the left hand, then the cup and the block with the right."""
    from cutamp.robots.model import load_sweep_volume
    from cutamp.task_planning import plan_search

    run, _, world = harness
    model = load_model(robot)
    sha = {arm: load_sweep_volume(path)["sha256"] for arm, path in model.sweep_volume.items()}
    made = []

    def grasp_sets(objs, device, *, max_grasps, counts, sweep_volume):
        assert counts == {} and all(counts is not c for _, _, c in made)  # a new counts dict for every call
        made.append((sweep_volume["sha256"], [o.name for o in objs], counts))
        counts.update({o.name: len(made) for o in objs})
        return {o.name: f"set{len(made)}:{o.name}" for o in objs}

    skeleton = [_pick("block", "left"), _pick("cup", "right"), _pick("block", "right")]
    proposal = SimpleNamespace(skeleton=skeleton, orders=("none",) * 3, step_count=0, cost=(0, 0), arm_approach_m=0.0,
                               reach=(True,) * 3, pairs=(1,) * 3)
    monkeypatch.setattr(alg, "grasp_sets", grasp_sets)
    monkeypatch.setattr(alg, "_load_predictor", lambda config: object())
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


def _candidates(world, predictor, seed=0, proposal=None, lift_cut=False):
    """(particles, result): ``proposal`` (None: blocks_t1's standing plan, BLOCKS_T1_ACTIONS) on 64 particles through
    start_optimization (``lift_cut``: the planner's lifted try, :func:`cutamp.sampling.grasp_choice.deal`), the Adam
    loop (run_optimizer) and final_rows, drawn after torch.manual_seed(seed)."""
    config = TAMPConfiguration(num_particles=64, enable_visualizer=False)
    reducer, checker = CostReducer(default_constraint_to_mult.copy()), default_checker()
    torch.manual_seed(seed)
    plan = start_optimization(proposal or _standing_proposal(world), world, config, predictor, PlanInputs(), checker,
                              reducer=reducer, lift_cut=lift_cut)
    run_optimizer(plan, config)
    result = final_rows(plan, plan.particles, reducer, checker)
    return {key: value.detach().clone() for key, value in plan.particles.items()}, result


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
@pytest.mark.slow
def test_no_step_candidates_equal_todays(real_world):
    """Proven on the T1, where the answer is known: a T1 model marked as unable to step (``no_step_world``, a test
    helper) plans blocks_t1's standing plan with no stepping model and no adapter, and its candidates and rows are
    today's route's to rounding, with the stepping model's four report keys left out. ``noise`` is what today's route
    shows against itself."""
    today, again = _candidates(real_world, landing_predictor()), _candidates(real_world, landing_predictor())
    standing = _candidates(no_step_world(real_world), None)
    noise = _worst(again[0], today[0])                       # today's route against itself, over every particle value
    assert math.isfinite(noise)                              # else the bound below would pass anything
    assert _worst(standing[0], today[0]) <= max(1e-6, noise)
    a, b = standing[1], today[1]
    assert a.status == b.status and [r.index for r in a.rows] == [r.index for r in b.rows]
    assert a.rows and torch.equal(a.endpoint_ok, b.endpoint_ok)
    stepping = {"deployment_sha256", "checkpoint_sha256", "normalized_dynamics", "step_lag"}
    for row, old in zip(a.rows, b.rows):
        assert set(row.metrics) == set(old.metrics) - stepping and stepping <= set(old.metrics)
        assert row.motion_inputs == (None, {}) and row.evidence is None
        # Every other key's value, com_margins_m, com_center_distances_m, score, rank and joint_effort among them.
        assert _worst(row.metrics, {key: old.metrics[key] for key in row.metrics}) <= max(1e-6, noise)
        assert _worst(row.soft_cost, old.soft_cost) <= max(1e-6, noise)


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


def _motion(world, skeleton, row, adapter):
    """A copy of ``row`` through the arm-motion check on ``world`` (:func:`check_arm_motion` on ``skeleton``), its
    ``motion_inputs`` handing it ``adapter`` and the row's saved refresh. The copy holds the motion plan (None: refused,
    and ``metrics["reason"]`` says why), the check's metrics and the evidence the check left."""
    copied = dataclasses.replace(row, particle=dict(row.particle), metrics=dict(row.metrics), motion_plan=None,
                                 evidence=None, motion_inputs=(adapter, row.motion_inputs[1]))
    check_arm_motion([copied], skeleton, world, TAMPConfiguration(enable_visualizer=False), default_checker(),
                     timer=TorchTimer(), deadline=None)
    return copied


def _worst_position(a, b):
    """The largest joint-position difference between the motion plans ``a`` and ``b``, segment by segment
    (:func:`_worst`); infinite where their segment or frame counts differ."""
    if len(a) != len(b):
        return math.inf
    return max((_worst(x["plan"].position, y["plan"].position) for x, y in zip(a, b)), default=0.0)


@needs_cuda
@needs_graspgenx
def test_the_no_step_route_stands_on_the_planners_sole_frames(real_world):
    """A robot that cannot step has no stepping model, so the motion check has no adapter and stands the robot on its
    own sole frames at its start. On the T1 they lie within the stepping model's 0.05 mm of its soles."""
    motion = PredictedSteppedMotion(_pick_skeleton(real_world), {}, {}, None, no_step_world(real_world), None)
    assert motion.adapter is None
    assert torch.equal(motion.stance, planar(real_world.stance_soles))
    adapter = StepStateAdapter(landing_predictor())
    model_feet = adapter.predictor.model.feet(adapter.physical(real_world.q_init[None]))[0][0]
    assert (motion.stance[:, :2] - model_feet[:, :2]).norm(dim=-1).max() < 5e-5     # the stepping model's sole: 0.05 mm


@needs_cuda
@needs_graspgenx
def test_no_step_motion_equals_todays_on_the_same_feet(real_world, monkeypatch):
    """Proven on the T1: handed the same feet, the planner's own sole frames, the motion check of a T1 marked as unable
    to step (``no_step_world``) gives today's route's motion for today's best row (``PlanRow.order``) of the left-hand
    pick of block3, seed 0, to the larger of 1e-5 and what today's route shows against itself. The same feet because
    today's route reads them from the stepping model, whose soles sit up to 0.05 mm from the planner's.

    The candidates are the planner's lifted try (``lift_cut``): this pick plans only through it. With the cut, its one
    grasp under the T1's cut (grasp 3, 13.53 under 13.75) has no approach motion on any row; lifted, the candidates
    take the reached grasps the cut left out (14.14, 14.76, 15.94, 20.42), so the row compared holds a grasp over the
    cut."""
    feet = planar(real_world.stance_soles)
    init = step_preview.PredictedSteppedMotion.__init__

    def on_the_same_feet(self, *args, **kwargs):          # both routes are handed the planner's own sole frames
        init(self, *args, **kwargs)
        self.stance = feet.clone()

    monkeypatch.setattr(step_preview.PredictedSteppedMotion, "__init__", on_the_same_feet)
    skeleton = _pick_skeleton(real_world)
    _, result = _candidates(real_world, landing_predictor(), proposal=RankedPlan(skeleton, ("none",), 0.0),
                            lift_cut=True)
    row = min(result.rows, key=lambda r: r.order)
    assert row.motion_inputs[0] is not None and row.motion_inputs[1] == {}  # today's route; no steps, nothing saved
    today, again = _motion(real_world, skeleton, row, row.motion_inputs[0]), _motion(real_world, skeleton, row,
                                                                                      row.motion_inputs[0])
    standing = _motion(no_step_world(real_world), skeleton, row, None)
    checked = (today, again, standing)
    assert all(c.motion_plan for c in checked), [c.metrics.get("reason") for c in checked]

    def tags(plan):
        return [(e["op_idx"], e["phase"], e["gripper"], e["motion_source"], e["plan"].position.shape[-2]) for e in plan]

    assert tags(standing.motion_plan) == tags(today.motion_plan)
    assert tags(again.motion_plan) == tags(today.motion_plan)
    noise = _worst_position(again.motion_plan, today.motion_plan)  # today's route against itself
    assert math.isfinite(noise)                                     # else the bound below would pass anything
    assert _worst_position(standing.motion_plan, today.motion_plan) <= max(1e-5, noise)
    # The standing motion predicts no landing and leaves no stepping model's evidence.
    landing = {"max_predicted_landing_xy_m", "max_predicted_landing_yaw_deg"}
    assert standing.metrics["motion_validation"] == "planned" and not landing & set(standing.metrics)
    assert today.metrics["motion_validation"] == "model_predicted" and landing <= set(today.metrics)
    assert standing.metrics["independent_motion"] == "untested"
    assert standing.metrics["connected_motion_gaps"] == today.metrics["connected_motion_gaps"]
    assert standing.evidence is None and today.evidence is not None
