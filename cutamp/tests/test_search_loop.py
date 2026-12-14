"""Tests of the public planner with stand-in refinement and the real symbolic domain."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import cutamp.algorithm as alg
from cutamp.config import TAMPConfiguration
from cutamp.domain import domain
from cutamp.optimization.loop.plan_result import PlanResult, PlanRow, furthest_endpoint
from cutamp.robots import load_t2
from cutamp.sampling import steps
from cutamp.task_planning import reachability_tests
from cutamp.task_planning.step_task import StepTask
from cutamp.tests.conftest import atlas, first_schedules


def test_predictor_cache_is_scoped_to_deployment_stream_and_worker(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    from cutamp.stepping import landing_predictor

    bundle = tmp_path / "landing.pt"
    bundle.write_bytes(b"deployment")
    robot = SimpleNamespace(step=SimpleNamespace(bundle=bundle))
    config = TAMPConfiguration()
    stream = SimpleNamespace(device=torch.device("cuda:0"), cuda_stream=0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(landing_predictor, "LandingPredictor", lambda path, **kw: SimpleNamespace(
        device=stream.device, metadata={"deployment_sha256": "deployment"}, path=path, **kw
    ))

    model = alg._load_predictor(config, robot)
    assert alg._load_predictor(config, robot) is model and model.use_cuda_graph
    # A second bundle file with the same bytes gets its own predictor.
    second = SimpleNamespace(step=SimpleNamespace(bundle=tmp_path / "second-landing.pt"))
    second.step.bundle.write_bytes(b"deployment")
    assert alg._load_predictor(config, second).path == second.step.bundle
    assert alg._load_predictor(config, robot).path == bundle
    model = alg._load_predictor(config, robot)
    with ThreadPoolExecutor(max_workers=1) as worker:
        assert worker.submit(alg._load_predictor, config, robot).result() is not model
    stream.cuda_stream = 1
    other = alg._load_predictor(config, robot)
    assert other is not model
    bundle.write_bytes(b"changed deployment")
    assert alg._load_predictor(config, robot) is not other
    eager = replace(config, cuda_graphs=False)
    assert alg._load_predictor(eager, robot) is not alg._load_predictor(eager, robot)
    bundle.unlink()
    with pytest.raises(FileNotFoundError):
        alg._load_predictor(config, robot)


def test_endpoint_prefix_belongs_to_one_row():
    assert furthest_endpoint(torch.tensor([[True, False], [False, True]])) == 1
    assert furthest_endpoint(torch.tensor([[False, False]])) == 0
    assert furthest_endpoint(torch.ones((0, 2), dtype=torch.bool)) is None


@pytest.fixture
def harness(monkeypatch, tmp_path):
    from cutamp.task_planning.reachability_tests import ReachabilityTests

    model = load_t2()
    goal = frozenset([domain.On.ground("block", "table")])
    world = SimpleNamespace(
        initial_state=domain.get_initial_state(["block"], ["table"]),
        goal_state=goal,
        grasps={},
        grasp_counts={},
        device="cpu",
        get_object=lambda name: SimpleNamespace(name=name, pose=(0.3, 0, 0.72, 1, 0, 0, 0), dims=(0.1, 0.1, 0.1)),
        stance_soles=torch.eye(4).repeat(2, 1, 1),
        arm_home_ee_world={"left": torch.tensor([0., .2, .5]), "right": torch.tensor([0., -.2, .5])},
        movables=[],
        statics=[],
        get_object_pose=lambda obj: torch.eye(4),
        model=model,
    )
    world.stance_soles[:, 1, 3] = torch.tensor([0.1, -0.1])
    monkeypatch.setattr(StepTask, "body", None)  # the stand-in world has no kinematics for the body test
    seen = []
    timer = SimpleNamespace(
        time=lambda *a, **kw: nullcontext(), start=lambda key: None, stop=lambda key: 0.0, get_summaries=dict
    )
    monkeypatch.setattr(
        alg, "setup_cutamp", lambda *a, **kw: (SimpleNamespace(log_dict=lambda *a: None), None, timer, world)
    )
    monkeypatch.setattr(alg, "grasp_sets", lambda objs, dev, **kw: seen.append("generate") or {"block": object()})
    monkeypatch.setattr(alg, "start_sampler_load", lambda: seen.append("load"))
    monkeypatch.setattr(alg, "wait_for_sampler_load", lambda: seen.append("wait"))

    class Search(ReachabilityTests):
        def allowed(self, *args, **kwargs):
            seen.append("rank")
            return super().allowed(*args, **kwargs)

    # Every step draws one fixed landing, and the left hand reaches from home and from stances up to four steps ahead.
    monkeypatch.setattr(steps, "step_draws", lambda seed, index, facts: (
        torch.tensor([[0.12, 0.21, 0.0]], dtype=torch.float64), torch.zeros(1, dtype=torch.float64)))
    reach = atlas(points=[(.3 - .06 * i, .005, z) for i in range(8) for z in (.725, .825)])
    def options(*a, **kw):
        return Search(reach), {}

    monkeypatch.setattr(reachability_tests, "load_reachability_tests", options)
    # The left hand's plans only.
    monkeypatch.setattr(alg, "ARM_OPERATORS", [op for op in domain.ARM_OPERATORS if op.metadata.arm == "left"])
    cfg = {
        "enable_visualizer": False,
        "curobo_plan": False,  # exercise the keyframe search unless a test requests motion
        "experiment_root": str(tmp_path),
    }

    def run(**options):
        return alg.run_cutamp(
            SimpleNamespace(robot_start="home"),
            TAMPConfiguration(**(cfg | options)),
            SimpleNamespace(cost_config={}),
            SimpleNamespace(constraint_config={}),
            experiment_id="test",
        )

    return run, seen, world


def _no_refinement(monkeypatch):
    """Record the search's attempts without optimizing any of them."""
    def unresolved(*args, **kwargs):
        return PlanResult([], None, "unresolved")

    monkeypatch.setattr(alg, "_load_predictor", lambda config, model: object())
    monkeypatch.setattr(alg, "_refine_step_schedule", unresolved)


@pytest.mark.parametrize("options,expected", [({}, None), ({"max_loop_dur": 2.}, 2.)])
def test_search_deadline_scope_and_world_setup(harness, monkeypatch, options, expected):
    run, seen, _ = harness
    clock = [alg.monotonic()]
    monkeypatch.setattr(alg, "monotonic", lambda: clock[0])
    setup = alg.setup_cutamp

    def slow_setup(*args, **kwargs):
        clock[0] += 9.
        return setup(*args, **kwargs)

    monkeypatch.setattr(alg, "setup_cutamp", slow_setup)
    _no_refinement(monkeypatch)
    first_schedules(monkeypatch, 1)
    _, _, metrics = run(**options)
    assert metrics["search_budget_s"] == expected
    if expected is not None:
        assert metrics["time_limit_reached"] and metrics["status"] == "unresolved"
        assert metrics["num_optimized_plans"] == 0 and not seen and not metrics["step_search"]
    else:
        assert not metrics["time_limit_reached"] and len(metrics["step_attempts"]) == 1


def test_search_deadline_passed_in_the_model_load_stops_the_plan(harness, monkeypatch):
    run, _, _ = harness
    clock = [alg.monotonic()]
    monkeypatch.setattr(alg, "monotonic", lambda: clock[0])

    def expensive_model_load(config, model):
        clock[0] += 10.
        return object()

    monkeypatch.setattr(alg, "_load_predictor", expensive_model_load)
    monkeypatch.setattr(alg, "_refine_step_schedule", lambda *a, **kw: pytest.fail("started after deadline"))
    monkeypatch.setattr(alg, "play_curobo_motion", lambda *a: None)
    motion, count, metrics = run(curobo_plan=True, max_loop_dur=9.5)
    assert metrics["search_budget_s"] == 9.5
    assert motion is None and count == 0
    assert metrics["time_limit_reached"] and not metrics["found_solution"]
    assert metrics["step_attempts"][-1]["status"] == "budget_exhausted"


@pytest.mark.parametrize("explicit", [None, 12.])
def test_full_motion_returns_on_success_with_time_remaining(harness, monkeypatch, explicit):
    run, _, _ = harness
    clock = [alg.monotonic()]
    monkeypatch.setattr(alg, "monotonic", lambda: clock[0])
    row = PlanRow(1, {}, 0., {"com_center_distances_m": [.02, .03], "human_cost": 0., "score": 0.,
                              "rank": 0., "joint_effort": 0.}, ["complete"])

    def refine(*args, **kwargs):
        clock[0] += 5.2
        return PlanResult([row], None, "model_feasible")

    monkeypatch.setattr(alg, "_load_predictor", lambda config, model: object())
    monkeypatch.setattr(alg, "_refine_step_schedule", refine)
    monkeypatch.setattr(alg, "play_curobo_motion", lambda *a: None)
    motion, _, metrics = run(curobo_plan=True, max_loop_dur=explicit)
    assert motion == ["complete"]
    assert len(metrics["step_attempts"]) == 1
    assert not metrics["time_limit_reached"]


@pytest.mark.parametrize("side,near_arm", [(-.15, "right"), (.15, "left")])
@pytest.mark.parametrize("near_can_reach", [True, False])
def test_plan_search_prefers_the_nearer_arm_that_reaches(harness, monkeypatch, side, near_arm, near_can_reach):
    from cutamp.task_planning.reachability_tests import ReachabilityTests
    from cutamp.task_planning.reachability import ReachMap

    run, seen, world = harness
    homes = {"left": torch.tensor([0., .2, .5]), "right": torch.tensor([0., -.2, .5])}
    world.arm_home_ee_world = homes
    far_arm = "left" if near_arm == "right" else "right"
    pick = (.8, side, .5)
    pad = (.85, side, .45)
    world.get_object = lambda name: SimpleNamespace(
        name=name, dims=(.1, .1, .1), pose=(*(pick if name == "block" else pad), 1., 0., 0., 0.)
    )
    soles = ((0., .1, 0.), (0., -.1, 0.))
    atlas = ReachMap(.01, {"home_soles": soles})
    layers = []
    for arm in homes:
        dx = -1.2 if arm == near_arm and not near_can_reach else 0.
        layers.append({
            "arm": arm, "posture": "stand",
            "points": [(pick[0] + dx, side, .5), (pad[0] + dx, side, .55)],
        })
    atlas.add_stance(soles, layers)
    search = ReachabilityTests(atlas)
    monkeypatch.setattr(reachability_tests, "load_reachability_tests", lambda *args, **kwargs: (search, {}))
    # Always declare the expected winner last, so declaration order alone cannot pass.
    winner = near_arm if near_can_reach else far_arm
    ops = sorted(domain.ARM_OPERATORS, key=lambda op: op.metadata.arm == winner)
    monkeypatch.setattr(alg, "ARM_OPERATORS", ops)
    _no_refinement(monkeypatch)
    first_schedules(monkeypatch, 1)
    _, _, metrics = run()

    attempt, = metrics["step_attempts"]
    assert any(op.startswith(f"{winner.capitalize()}Pick(block,") for op in attempt["skeleton"])
    # No step before the pick and one before the place, whose pad lies far outside the comfort region.
    assert attempt["orders"][0] == "none" and len(attempt["orders"][1]) == 1
    approach = (torch.tensor(pick) - homes[winner]).norm().item()
    assert attempt["arm_approach_m"] == pytest.approx(approach) and attempt["step_count"] == 1
    assert seen.count("generate") == 1  # only for the one attempted skeleton


def test_pose_still_ranks_both_hands_when_object_reach_bounds_are_unknown(harness, monkeypatch):
    from cutamp.task_planning.reachability_tests import ReachabilityTests

    run, _, world = harness
    pick = (.5, -.15, .5)
    world.get_object = lambda name: SimpleNamespace(name=name, pose=(*pick, 1., 0., 0., 0.))
    homes = {"left": torch.tensor([0., .2, .5]), "right": torch.tensor([0., -.2, .5])}
    world.arm_home_ee_world = homes
    monkeypatch.setattr(steps, "step_draws", lambda seed, index, facts: (  # no landing
        torch.zeros(0, 3, dtype=torch.float64), torch.zeros(0, dtype=torch.float64)))
    search = ReachabilityTests(atlas())
    monkeypatch.setattr(reachability_tests, "load_reachability_tests", lambda *a, **kw: (search, {}))
    monkeypatch.setattr(alg, "ARM_OPERATORS", domain.ARM_OPERATORS)
    _no_refinement(monkeypatch)
    first_schedules(monkeypatch, 2)
    _, _, metrics = run()

    right, left = metrics["step_attempts"]
    for attempt, arm in ((right, "right"), (left, "left")):
        assert any(op.startswith(f"{arm.capitalize()}Pick(block,") for op in attempt["skeleton"])
        assert attempt["map_reaches"] == [False, False] and attempt["step_count"] == 0
        distance = (torch.tensor(pick) - homes[arm]).norm().item()
        assert attempt["arm_approach_m"] == pytest.approx(distance)


@pytest.mark.parametrize("orders", [("L", "none"), ("none", "none")])  # a plan without steps needs the model too
def test_missing_predictor_never_marks_model_feasible_or_draws_grasps(harness, monkeypatch, tmp_path, orders):
    from dataclasses import replace

    from cutamp.tests.conftest import only_schedule

    run, seen, _ = harness
    only_schedule(monkeypatch, orders, "left")
    load = alg._load_predictor  # the loader on a model whose step model file is missing
    monkeypatch.setattr(alg, "_load_predictor", lambda config, model: load(
        config, replace(model, step=replace(model.step, bundle=tmp_path / "no-checkpoint"))))
    _, n, m = run()
    assert n == 0 and not m["found_solution"] and m["status"] == "unavailable"
    assert m["step_attempts"][0]["status"] == "unavailable"
    assert "bundle" in m["step_attempts"][0]["reason"].lower()
    assert "generate" not in seen


def test_every_legal_order_pair_once_then_the_search_runs_out(harness, monkeypatch):

    run, seen, world = harness
    empty = PlanResult([], None, "initialization_failed")
    monkeypatch.setattr(alg, "_load_predictor", lambda config, model: object())
    monkeypatch.setattr(alg, "_refine_step_schedule", lambda *a, **k: empty)
    _, n, metrics = run()
    attempts = metrics["step_attempts"]
    assert n == 0 and metrics["status"] == "unresolved"
    assert attempts[0]["orders"] == ["none", "none"]
    assert seen.index("rank") < seen.index("generate") and seen.count("generate") == 1
    assert seen.index("generate") < seen.index("wait")
    model = world.model
    no_scene = (torch.empty(1, 0, 4, 4, dtype=torch.float64), torch.empty(0, 3, dtype=torch.float64))

    def landings(stances):
        """Yields each foot order and its non-empty stances from ``stances`` with the harness's one landing."""
        yield "none", stances
        for first, second in ("LR", "RL"):
            one = steps.stepped(stances, first, 0, 0, no_scene, model)
            if len(one):
                yield first, one
                two = steps.stepped(one, second, 0, 1, no_scene, model)
                if len(two):
                    yield first + second, two

    home = steps.CandidateStances.start(torch.tensor([[[0., .1, 0.], [0., -.1, 0.]]]))
    # Every stance is in reach in the harness, so each legal order pair is tried once.
    legal = {(a, b) for a, stances in landings(home) for b, _ in landings(stances) if a in ("none", "L", "R")}
    assert len({tuple(a["orders"]) for a in attempts}) == len(attempts) == len(legal) == 11
    assert {tuple(a["orders"]) for a in attempts} == legal
    assert attempts[0]["reach_pairs"] == [1, 1]


def test_the_search_gets_the_seed_the_run_started_with(harness, monkeypatch):
    from cutamp.task_planning import plan_search as search_module

    run, _, _ = harness
    seeds, real = [], search_module.plan_search
    monkeypatch.setattr(search_module, "plan_search", lambda *a, **kw: seeds.append(kw["seed"]) or real(*a, **kw))
    _no_refinement(monkeypatch)
    torch.manual_seed(1234)
    run()
    assert seeds == [1234]


def test_retry_failed_skeletons_then_return_best_connected_row(harness, monkeypatch):
    run, _, _ = harness
    calls = []
    monkeypatch.setattr(alg, "_load_predictor", lambda *a: object())
    monkeypatch.setattr(alg, "play_curobo_motion", lambda *a: None)

    def refine(p, *args, **kwargs):
        if ("R", "none") in calls:
            pytest.fail("refined another skeleton after success")
        calls.append(p.orders)
        if not p.step_count:  # the first plan takes no step and fails
            return PlanResult([], torch.tensor([[False, True]]), "unresolved")
        rows = [
            PlanRow(7, {}, 0.2, {"com_center_distances_m": [.001, .05], 
                                 "human_cost": 10., "score": 10., "rank": 10., "joint_effort": .1}),
            PlanRow(8, {"q": torch.tensor([8])}, 0.6, {"com_center_distances_m": [.04, .04], 
                                                       "human_cost": 8., "score": 8., "rank": 8.,
                                                       "joint_effort": .6}),
            PlanRow(9, {}, 0.1, {"com_center_distances_m": [.001, .001], 
                                 "human_cost": 0., "score": 0., "rank": 0., "joint_effort": 0.}),
        ]
        if p.orders == ("R", "none"):
            rows[0].motion_plan = ["less centered"]
            rows[1].motion_plan = ["motion"]
        return PlanResult(rows, torch.ones(len(rows), 2, dtype=torch.bool), "model_feasible")

    monkeypatch.setattr(alg, "_refine_step_schedule", refine)
    motion, count, m = run(curobo_plan=True)
    assert motion == ["motion"] and m["motion_plan_success"] and m["selected_particle"]["q"] == [8]
    assert count == 2 and m["row_index"] == 8 and m["best_soft_cost"] == 0.6 and m["max_center_distance_m"] == .04
    assert calls[0] == ("none", "none") and calls[-1] == ("R", "none") and len(calls) > 2
    assert [(a["status"], a["accepted_rows"]) for a in m["step_attempts"]] == [
        ("unresolved", 0), *[("model_feasible", 0)] * (len(calls) - 2), ("model_feasible", 2),
    ]
    assert not m["time_limit_reached"]


@pytest.mark.parametrize("steps", [0, 1])  # the winning plan's step count
def test_motion_feasibility_then_rank_then_joint_effort_in_successful_skeleton(harness, monkeypatch, steps):
    run, _, _ = harness
    viewer, displayed = object(), []
    setup = alg.setup_cutamp
    def with_viewer(*args, **kwargs):
        logger, _, timer, world = setup(*args, **kwargs)
        return logger, viewer, timer, world
    monkeypatch.setattr(alg, "setup_cutamp", with_viewer)
    monkeypatch.setattr(alg, "play_curobo_motion", lambda world, motion, vis: displayed.append((motion, vis)))
    monkeypatch.setattr(alg, "_load_predictor", lambda *a: object())

    def refine(proposal, *args, **kwargs):
        assert kwargs["visualizer"] is viewer  # the run's viewer goes to the Adam loop
        if proposal.step_count != steps:
            return PlanResult([], None, "unresolved")
        candidates = [
            (1, [.0, .03], .01, .0, 4102., ["better centred, leans a unit more"]),
            (2, [.049, .049], 8., 1., 9., ["selected"]),
            (3, [.049, .005], 6., 2., 9., ["higher effort"]),
            (4, [.001, .001], .001, .001, 0., None),
        ]
        rows = [
            PlanRow(i, {}, soft, {"com_center_distances_m": ds, 
                                  "human_cost": rank, "score": rank, "rank": rank, "joint_effort": effort}, motion)
            for i, ds, soft, effort, rank, motion in candidates
        ]
        return PlanResult(rows, None, "model_feasible")

    monkeypatch.setattr(alg, "_refine_step_schedule", refine)
    motion, _, metrics = run(curobo_plan=True)
    assert metrics["row_index"] == 2
    assert len(metrics["step_attempts"]) == steps + 1 and metrics["total_steps"] == steps
    assert motion == ["selected"]
    assert displayed == [(motion, viewer)]
    assert metrics["max_center_distance_m"] == .049


def test_logs_only_the_final_accepted_rows_model_evidence(harness, monkeypatch, tmp_path):
    run, _, _ = harness
    evidence_calls = []
    costs = {"L": 2.0, "R": 1.0}
    setup = alg.setup_cutamp

    def recording_setup(*args, **kwargs):
        logger, viz, timer, world = setup(*args, **kwargs)
        logger.log_dict = lambda name, data: tmp_path / (name + ".json")
        return logger, viz, timer, world

    monkeypatch.setattr(alg, "setup_cutamp", recording_setup)
    monkeypatch.setattr(alg, "_load_predictor", lambda *a: object())

    def refine(proposal, *args, **kwargs):
        if proposal.orders[1] != "none" or proposal.orders[0] not in costs:
            return PlanResult([], None, "unresolved")
        side = proposal.orders[0]
        row = PlanRow(2, {}, costs[side], {"com_center_distances_m": [.04], 
                                           "human_cost": 8., "score": 8., "rank": 8.,
                                           "joint_effort": costs[side]},
                      evidence=lambda: evidence_calls.append(side) or {"side": side})
        return PlanResult([row], None, "model_feasible")

    monkeypatch.setattr(alg, "_refine_step_schedule", refine)
    _, _, result = run()
    assert result["gap_schedule"] == ["R", "none"]
    assert evidence_calls == ["R"]
    assert result["model_evidence_path"] == str(tmp_path / "model_evidence.json")


def test_particle_and_motion_defaults():
    assert TAMPConfiguration().num_particles == 128
    assert TAMPConfiguration().curobo_plan
    assert TAMPConfiguration(num_particles=8).num_particles == 8


@pytest.mark.parametrize("limit,expire,expected", [(1, False, [5]), (5, False, [5, 2]), (5, True, [5])])
def test_stepped_motion_honors_global_retry_order_and_deadline(monkeypatch, limit, expire, expected):
    from cutamp.motion import step_preview as step_loop

    # Rows share one score, so they are tried by human cost: 5, 2, 1, then 0.
    rows = [PlanRow(i, {"left_q1": torch.tensor([float(i)])}, 0.0,
                    {"score": 0.0, "human_cost": cost, "rank": 0.0, "joint_effort": 0.0})
            for i, cost in [(0, 4.0), (1, 3.0), (2, 1.0), (5, 0.1)]]
    calls = []
    monkeypatch.setattr(step_loop, "monotonic", lambda: 1.0 if expire and calls else 0.0)
    monkeypatch.setattr(step_loop, "MOTION_PLAN_TRIES", limit)

    def attempt(row):
        calls.append(row.index)
        if row.index == 2:
            return ["validated path"], {"motion_validation": "accepted"}
        return None, {"motion_validation": "rejected", "reason": "connection failed"}

    report = step_loop._validate_motion_rows(rows, attempt, deadline=0.5)
    assert calls == expected
    assert report["motion_plan_attempts"] == len(calls)
    assert report["motion_plan_failures"] == ["connection failed"]
    winners = [r for r in rows if r.motion_plan is not None]
    assert [r.index for r in winners] == ([2] if 2 in expected else [])
    if winners:
        assert winners[0].metrics["motion_plan_rank"] == 1


def test_rank_assets_are_reused_and_regeneration_invalidates_cache(tmp_path):
    import dataclasses
    import os

    from cutamp.task_planning.reachability import ReachMap

    path = tmp_path / "nominal.npz"
    t2 = load_t2()
    model = dataclasses.replace(t2, step=dataclasses.replace(t2.step, reach_map=path))
    with pytest.raises(FileNotFoundError, match="Reach map"):
        reachability_tests.load_reachability_tests(model)
    path.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="Reach map"):
        reachability_tests.load_reachability_tests(model)
    home = [[0, 0.1, 0], [0, -0.1, 0]]
    ReachMap(0.01, {"home_soles": home}).save(path)
    first, info = reachability_tests.load_reachability_tests(model)
    assert info == {"map": str(path)}
    assert reachability_tests.load_reachability_tests(model)[0] is first
    ReachMap(0.01, {"home_soles": home}).save(tmp_path / "regenerated.npz")
    os.replace(tmp_path / "regenerated.npz", path)
    second, _ = reachability_tests.load_reachability_tests(model)
    assert second is not first
    assert reachability_tests.load_reachability_tests(model)[0] is second


def test_zero_step_schedule_comes_first(harness, monkeypatch):
    run, _, _ = harness

    def refine(*args, **kwargs):
        return PlanResult(
            [PlanRow(0, {"q": torch.zeros(2)}, 0.1,
                     {"min_com_margin_m": 0.06, "com_center_distances_m": [.02, .03], 
                      "human_cost": 0., "score": 0., "rank": 0., "joint_effort": .09})],
            torch.ones(1, 2, dtype=torch.bool),
            "model_feasible",
        )

    monkeypatch.setattr(alg, "_load_predictor", lambda config, model: object())
    monkeypatch.setattr(alg, "_refine_step_schedule", refine)
    first_schedules(monkeypatch, 1)
    _, n, m = run()
    assert n == 1 and m["total_steps"] == 0 and m["status"] == "model_feasible"


_HELD = {"block:left": {"reached": 3, "dealt": 1}}
"""A grasp choice record with reached grasps the first pass did not deal, which leaves a plan with no row held."""

_NOT_HELD = [{"adam": {"grasp_choice": {"block:left": {"reached": 3, "dealt": 3},
                                        "block:right": {"reached": 0, "dealt": 5}}}},
             {}, {"adam": {"grasp_choice": {}}}]
"""Diagnostics of plans that are not held: every reached grasp dealt, no Adam diagnostics and no costed pick."""


@pytest.mark.parametrize("case", ["none_accepted", "one_accepted", "deadline_passed", "none_held"])
def test_the_lifted_pass_comes_after_the_search_and_only_without_a_plan(harness, monkeypatch, case):
    # The plans are retried with the cut lifted only if none is accepted, time remains and some plan held grasps back.
    run, _, _ = harness
    clock = [alg.monotonic()]
    monkeypatch.setattr(alg, "monotonic", lambda: clock[0])
    row = PlanRow(1, {}, 0., {"com_center_distances_m": [.02, .03], "human_cost": 0., "score": 0., "rank": 0.,
                              "joint_effort": 0.})
    calls = []

    def refine(proposal, *args, lift_cut=False, **kwargs):
        calls.append((proposal.orders, lift_cut))
        if case == "deadline_passed":
            clock[0] += 100.0
        if case == "one_accepted" and len(calls) == 2:
            return PlanResult([row], None, "model_feasible", diagnostics={"adam": {"grasp_choice": _HELD}})
        if case == "none_held":
            return PlanResult([], None, "unresolved", diagnostics=_NOT_HELD[(len(calls) - 1) % len(_NOT_HELD)])
        return PlanResult([], None, "unresolved", diagnostics={"adam": {"grasp_choice": _HELD}})

    monkeypatch.setattr(alg, "_load_predictor", lambda config, model: object())
    monkeypatch.setattr(alg, "_refine_step_schedule", refine)
    first_schedules(monkeypatch, 3)
    _, n, metrics = run(max_loop_dur=50.0)
    attempts = metrics["step_attempts"]
    assert [(tuple(a["orders"]), a["cut_lifted"]) for a in attempts] == calls
    first = [orders for orders, lifted in calls if not lifted]
    if case == "none_accepted":
        assert len(first) == 3 and any(a["step_count"] for a in attempts)  # plans with steps came first
        assert calls == [(o, False) for o in first] + [(o, True) for o in first]
        assert n == 0 and not metrics["found_solution"]
    else:
        assert calls == [(o, False) for o in first] and len(first) == (1 if case == "deadline_passed" else 3)
        assert (n > 0) == (case == "one_accepted")


from cutamp.tests.conftest import needs_cuda, needs_graspgenx


@needs_cuda
@needs_graspgenx
@pytest.mark.parametrize("with_motion", [False, True])
def test_real_pick_only_checks_bound_configuration_and_returns_its_row(tmp_path, monkeypatch, with_motion):
    from cutamp.tests.conftest import blocks_env, default_checker, default_reducer, left_pick, only_schedule

    env = left_pick(blocks_env())
    cfg = TAMPConfiguration(
        curobo_plan=with_motion,
        num_particles=16,
        num_opt_steps=20,
        enable_visualizer=False,
        cuda_graphs=False,
        experiment_root=str(tmp_path),
    )
    only_schedule(monkeypatch, ("none",), "left")
    first_schedules(monkeypatch, 1)
    torch.manual_seed(1)
    motion, n, metrics = alg.run_cutamp(env, cfg, default_reducer(), default_checker(), experiment_id="standing-pick")
    # A plan without steps predicts no landing.
    assert n > 0 and metrics["total_steps"] == 0
    if with_motion:
        assert motion is not None and metrics["status"] == "model_predicted_motion"
        assert metrics["max_predicted_landing_xy_m"] is None and metrics["max_predicted_landing_yaw_deg"] is None
    else:
        assert motion is None and metrics["status"] == "model_feasible"
    assert metrics["min_com_margin_m"] == min(metrics["com_margins_m"]) > 0
    assert metrics["selected_particle"]["left_q1"] != metrics["selected_particle"]["left_q0"]
    assert metrics["row_index"] < cfg.num_particles and metrics["best_soft_cost"] >= 0
    # The returned row's human cost is its worst pick or place posture's.
    assert metrics["human_cost"] == max(metrics["human_costs"].values()) and metrics["human_cost"] >= 0
    assert metrics["grasp_choice"]
    for record in metrics["grasp_choice"].values():
        assert {"given", "gate", "hand_checks", "reached", "under_cut", "cut_exceeded"} <= set(record)
