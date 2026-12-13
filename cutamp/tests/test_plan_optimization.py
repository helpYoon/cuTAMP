from types import SimpleNamespace

import torch

from cutamp.optimization.objective.balance import SOLE_POS_TOL
from cutamp.optimization.loop.adam_loop import idle_arm_masks
from cutamp.config import TAMPConfiguration
from cutamp.optimization.objective.judging import CostReducer
from cutamp.robots.t1 import T1
from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol


def test_a_retract_locks_only_its_idle_arm():
    op = SimpleNamespace(values=("q_start", "traj", "q_r"),
                         operator=SimpleNamespace(metadata=SimpleNamespace(arm="left", action_type="retract")))
    q = torch.zeros(len(T1.joint_names))
    mask = idle_arm_masks([op], {"q_r": q, "unused": torch.zeros(3)}, T1)
    assert list(mask) == [id(q)] and (mask[id(q)] == 0).nonzero().flatten().tolist() == list(
        range(T1.right_arm.start, T1.right_arm.stop))


def test_a_failed_refresh_test_adds_nothing_to_the_loss():
    cost = {"StepTests": {"type": "constraint", "values": {"refresh_tests": torch.ones(4)}}}
    reducer = CostReducer(default_constraint_to_mult.copy())
    assert (reducer(cost) == 0).all()


import dataclasses
import tempfile
from time import monotonic

import pytest

from cutamp import algorithm as alg
from cutamp.optimization.ik import pose_constraints
from cutamp.algorithm import run_cutamp
from cutamp.optimization.objective.judging import ConstraintChecker
from cutamp.optimization.loop.plan_optimization import PlanOptimization, start_optimization
from cutamp.optimization.loop.plan_result import PlanResult, final_rows
from cutamp.optimization.loop.step_refresh import command_rows
from cutamp.sampling.steps import CandidateStances, NoStartingPath
from cutamp.tests.conftest import as_commanded, first_schedules, needs_cuda, only_schedule
from cutamp.tests.paired_grasp_scene import paired_setup


@pytest.fixture(scope="module")
def stepped_call():
    """What the planner hands the stepped route for the paired floor pick: one left step before the pick, none before
    the place."""
    got = {}

    def capture(proposal, world, config, reducer, checker, **kw):
        got.update(proposal=proposal, world=world, config=config, reducer=reducer, checker=checker, **kw)
        return PlanResult([], None, "unresolved", "captured")

    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as out:
        env = paired_setup("near", mp)
        only_schedule(mp, ("L", "none"), "left")
        first_schedules(mp, 1)
        mp.setattr(alg, "_refine_step_schedule", capture)
        torch.manual_seed(641)
        cfg = TAMPConfiguration(robot="t1", enable_visualizer=False, curobo_plan=False, experiment_root=out,
                                num_particles=16)
        run_cutamp(env, cfg, CostReducer(default_constraint_to_mult.copy()),
                   ConstraintChecker(default_constraint_to_tol.copy()), experiment_id="capture")
    return got


def make_plan(c, **kw):
    torch.manual_seed(0)
    return start_optimization(c["proposal"], c["world"], c["config"], c["predictor"], c["initial_state"], c["checker"],
                              reducer=c["reducer"], **kw)


@needs_cuda
def test_starting_values(stepped_call):
    plan = make_plan(stepped_call)
    p = plan.particles
    assert plan.orders == ("L", "") and plan.command_names == {0: "step_commands_0"}
    u = p["step_commands_0"]
    assert u.shape == (16, 1, 3)
    proposal = stepped_call["proposal"]
    assert len(proposal.targets) == len(proposal.reach) == len(proposal.orders)
    assert proposal.stances is not None
    after, _ = as_commanded(plan.orders, plan.incoming, [u, None])
    assert all((v == 0).all() for v in command_rows(plan.orders, plan.incoming, [u, None], after,
                                                    plan.world.model).values())
    (land,) = plan.landing_confs
    start, commands, prediction, _ = plan.last[0]
    torch.testing.assert_close(p[land], plan.adapter.planner(prediction.steps[-1].terminal.tensors[:6], heading=0.0)[0])
    standin_after, final = plan.local_model.stances(plan.incoming, [u, None])
    torch.testing.assert_close(standin_after[0][:, -1], prediction.steps[-1].achieved, rtol=0, atol=1e-5)
    torch.testing.assert_close(final[1], final[0])
    assert plan.tests_ok.shape == (16,) and plan.tests_ok.dtype == torch.bool
    assert all(torch.isfinite(v).all() for v in plan.start_postures.values()) and len(plan.start_postures) >= 3


@needs_cuda
def test_a_refresh_follows_the_commands(stepped_call):
    plan = make_plan(stepped_call)
    p = plan.particles
    (land,) = plan.landing_confs
    kept, before = p[land], p[land].clone()
    with torch.no_grad():
        p["step_commands_0"][..., 0] += 0.005
    plan.refresh(p)
    assert p[land] is kept and not torch.equal(p[land], before)
    assert torch.equal(plan.local_model.at[0], p["step_commands_0"])


@needs_cuda
def test_an_expired_budget_stops_the_start(stepped_call):
    with pytest.raises(TimeoutError):
        make_plan(stepped_call, deadline=monotonic() - 1.0)


@needs_cuda
def test_a_diverged_row_leaves_its_neighbours_alone(stepped_call):
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    a = make_plan(stepped_call)
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])
    b = make_plan(stepped_call)  # the same draws
    assert all(torch.equal(v, b.particles[k]) for k, v in a.particles.items())
    a.refresh(a.particles)
    state = b._first.state  # the first block's cached hold, reused by every refresh
    state.tensors = tuple(t.clone() for t in state.tensors)  # the observed state's rows are expanded views
    state.tensors[0][3] = state.tensors[4][3] = float("nan")  # body position and joints of row 3
    b.refresh(b.particles)
    others = torch.arange(16, device="cuda") != 3
    assert not b.tests_ok[3] and torch.equal(b.tests_ok[others], a.tests_ok[others])
    assert all(torch.equal(v[others], a.particles[k][others]) for k, v in b.particles.items())
    # Row 3 stands on a pair that is not finite: its postures stay as they were.
    assert all(torch.equal(b.particles[k][3], start[3]) for k, start in b.start_postures.items())


@needs_cuda
def test_the_cost_reads_the_standin(stepped_call):
    plan = make_plan(stepped_call)
    p = plan.particles
    for name in ("step_commands_0", *plan.start_postures):
        p[name].requires_grad_()
    cost = plan(plan.rollout_fn(p), p)
    assert {"StepCommand", "StepTests"} <= set(cost)
    assert not set(cost["FunctionalStability"]["values"]) & plan.landing_confs
    assert cost["KinematicConstraint"]["values"]["retract_sole_pos_err"].shape[0] == 16
    assert torch.equal(cost["StepTests"]["values"]["refresh_tests"] > 0, ~plan.tests_ok)
    stepped_call["reducer"](cost).sum().backward()
    g = p["step_commands_0"].grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


@needs_cuda
def test_the_balance_cost_reads_each_postures_functional_region(stepped_call):
    from cutamp.optimization.objective.balance import COM_INSIDE_MARGIN, functional_region_planes, margin_from_support_planes
    from cutamp.robots.model import hip_height_percent

    plan = make_plan(stepped_call)
    p = plan.particles
    model = stepped_call["world"].model
    with torch.no_grad():
        rollout = plan.rollout_fn(p)
        cost = plan(rollout, p)
        table = plan.stance_table(p)
    values = cost["FunctionalStability"]["values"]
    assert set(rollout["conf_params"]) <= set(values)
    for h, name in enumerate(rollout["conf_params"]):
        planes = functional_region_planes(table[name], model.sole_box, hip_height_percent(model, p[name]))
        outside = -margin_from_support_planes(rollout["com_xy"][:, h], *planes)
        expected = outside.clamp_min(0).square() + (outside + COM_INSIDE_MARGIN).clamp_min(0).square()
        torch.testing.assert_close(values[name], expected, rtol=0, atol=1e-6)


@needs_cuda
def test_the_preferences_in_the_loss(stepped_call):
    from cutamp.optimization.objective.balance import physical_support_centroid
    from cutamp.stepping.stance import UNIT_M, UNIT_RAD
    from cutamp.optimization.objective.plan_costs import forward_lean, joint_effort, plan_rank, plan_score, side_lean
    plan = make_plan(stepped_call)
    p, world = plan.particles, plan.world
    with torch.no_grad():
        rollout = plan.rollout(p)
        cost = plan(rollout, p)
        soft = cost["soft"]
        table = plan.stance_table(p)
        names = rollout["conf_params"]
        q = torch.stack([p[name] for name in names], 1)
        stances = torch.stack([table[name] for name in names], 1)
        lean = side_lean(q, stances, world.model, heading=0.0)
        distance = (rollout["com_xy"] - physical_support_centroid(stances, world.model.sole_box)).norm(dim=-1)
        effort = joint_effort(world, q, heading=0.0)
    assert set(soft["values"]) == {"side_lean", "off_centre", "joint_effort", "comfort"}  # comfort: its own tests
    tilt, bow = lean.abs().asin().amax(1), forward_lean(q, stances, world.model, heading=0.0).abs().amax(1)
    torch.testing.assert_close(soft["score"], plan_score(tilt, distance.amax(1), bow).to(soft["score"]))
    torch.testing.assert_close(soft["values"]["side_lean"], (lean / UNIT_RAD).square().sum(1).to(soft["values"]["side_lean"]))
    torch.testing.assert_close(soft["values"]["off_centre"], (distance / UNIT_M).sum(1).to(soft["values"]["off_centre"]))
    torch.testing.assert_close(soft["values"]["joint_effort"], effort.sum(1).to(soft["values"]["joint_effort"]))
    torch.testing.assert_close(soft["rank"], plan_rank(lean.abs().asin().amax(1), distance.amax(1)).to(soft["rank"]))
    torch.testing.assert_close(soft["effort"], effort.amax(1).to(soft["effort"]))
    # The human posture cost the record of valid plans compares by: the worst of the pick and place postures', each
    # on its own stance, as the rows the motion stage is handed report it.
    human = torch.stack(list(plan.human_costs(p, table).values()), 1)
    assert human.shape == (len(p["left_q0"]), 2) and (human > 0).all()
    torch.testing.assert_close(soft["human"], human.amax(1).to(soft["human"]))
    rows = final_rows(plan, p, stepped_call["reducer"], stepped_call["checker"]).rows
    assert rows and all(row.metrics["human_cost"] == pytest.approx(float(soft["human"][row.index]), rel=1e-6)
                        for row in rows)


@needs_cuda
def test_joint_effort_has_a_slope(stepped_call):
    from cutamp.optimization.objective.plan_costs import joint_effort
    plan = make_plan(stepped_call)
    name = plan.groups[0][1].arg("q")
    q = plan.particles[name].detach()[:2, None].clone().requires_grad_(True)      # [2, 1, dof]
    (grad,) = torch.autograd.grad(joint_effort(plan.world, q, heading=0.0).sum(), q)
    knee = list(plan.world.model.joint_names).index("Left_Knee_Pitch")
    step = torch.zeros_like(q)
    step[..., knee] = 1e-3
    with torch.no_grad():
        measured = (joint_effort(plan.world, q + step, heading=0.0) - joint_effort(plan.world, q - step, heading=0.0)) / 2e-3
    torch.testing.assert_close(grad[..., knee], measured, rtol=1e-3, atol=1e-5)
    assert grad.isfinite().all()


@needs_cuda
def test_result_rows(stepped_call):
    from cutamp.optimization.objective.balance import functional_region_planes, margin_from_support_planes
    from cutamp.optimization.objective.plan_costs import plan_rank
    from cutamp.robots.model import hip_height_percent
    plan = make_plan(stepped_call)
    res = final_rows(plan, plan.particles, stepped_call["reducer"], stepped_call["checker"])
    assert res.endpoint_ok.shape == (16, 2) and res.status in ("model_feasible", "unresolved")
    assert all(row.motion_inputs is not None for row in res.rows)
    assert res.rows
    # Each pick and place posture's margin is its mass centre's distance inside the functional stability region of its
    # stance at its own hip height.
    model, p = plan.world.model, plan.particles
    with torch.no_grad():
        rollout = plan.rollout(p)
        table = plan.stance_table(p)
        inside = torch.stack([margin_from_support_planes(rollout["com_xy"][:, h], *functional_region_planes(
            table[name], model.sole_box, hip_height_percent(model, p[name])))
            for h, name in enumerate(rollout["conf_params"])], 1)
    for row in res.rows:
        m = row.metrics
        torch.testing.assert_close(torch.tensor(m["com_margins_m"]), inside[row.index].cpu(), rtol=0, atol=1e-6)
        assert len(m["com_center_distances_m"]) == len(m["com_margins_m"]) == 2
        assert row.max_center_distance_m == max(m["com_center_distances_m"])
        pick, place = m["gaps"]
        assert pick["order"] == "L" and place["order"] == "none" and pick["achieved"] == place["achieved"]
        assert len(pick["commands"]) == 1 and len(pick["final_xy_error_m"]) == 2
        assert {"score", "rank", "joint_effort", "side_lean_rad", "forward_lean_rad", "joint_efforts"} <= set(m)
        assert len(m["side_lean_rad"]) == len(m["joint_efforts"]) == 2
        assert m["joint_effort"] == max(m["joint_efforts"])
        lean, centre = max(abs(x) for x in m["side_lean_rad"]), max(m["com_center_distances_m"])
        assert m["rank"] == float(plan_rank(torch.tensor(lean), torch.tensor(centre)))


def _tried_in_order(metrics):
    """The row indices ``_validate_motion_rows`` tries, every motion failing, for rows of ``metrics`` (each row its own
    posture, so none is skipped as identical to a failed one)."""
    from cutamp.motion.step_preview import _validate_motion_rows
    from cutamp.optimization.loop.plan_result import PlanRow
    rows = [PlanRow(i, {"left_q1": torch.tensor([float(i)])}, 0.0, {**m, "com_center_distances_m": [0.004]})
            for i, m in enumerate(metrics)]
    tried = []
    def attempt(row):
        tried.append(row.index)
        return None, {"motion_validation": "failed"}
    _validate_motion_rows(rows, attempt, deadline=None, tries=len(rows))
    return tried, rows


def test_valid_rows_go_to_arm_motion_by_human_cost_then_score_then_rank_then_effort():
    # Rows (human_cost, score, rank, effort): A (5.0, 0.1, 0, 1.0), B (2.0, 0.5, 1, 1.0), C (2.0, 0.9, 0, 3.0),
    # D (1.0, 0.9, 5, 1.0). By human cost, then score: D, B, C, A.
    # Score, then human cost gives A, B, D, C; human cost, then rank gives D, C, B, A.
    rows = [(5.0, 0.1, 0.0, 1.0), (2.0, 0.5, 1.0, 1.0), (2.0, 0.9, 0.0, 3.0), (1.0, 0.9, 5.0, 1.0)]
    tried, built = _tried_in_order([{"human_cost": cost, "score": score, "rank": rank, "joint_effort": effort}
                                    for cost, score, rank, effort in rows])
    assert tried == [3, 1, 2, 0]  # D, B, C, A
    assert built[0].order == (5.0, 0.1, 0.0, 1.0)


def test_a_deep_fold_does_not_go_first_on_better_centring():
    # Two valid rows whose score and rank are the planner's own (plan_score, plan_rank): one upright and 12 mm off
    # centre, one folded 117 degrees forward and centred to 1 mm; neither leans to the side, and their human cost and
    # effort are equal. A strict order on balance puts the fold first (rank 0 against 2); the summed score keeps it
    # last (40 against 2), the case plan_score's docstring records (blocks).
    import math

    from cutamp.optimization.objective.plan_costs import plan_rank, plan_score

    def metrics(off_centre, bow):
        lean, off, fold = torch.tensor(0.0), torch.tensor(off_centre), torch.tensor(bow)
        return {"score": float(plan_score(lean, off, fold)), "rank": float(plan_rank(lean, off)),
                "human_cost": 10.0, "joint_effort": 0.2}

    upright, fold = metrics(0.012, 0.0), metrics(0.001, math.radians(117.0))
    assert fold["rank"] < upright["rank"] and upright["score"] < fold["score"]
    tried, _ = _tried_in_order([fold, upright])
    print(f"fold {fold}, upright {upright}, tried {tried}")
    assert tried == [1, 0]  # upright first


def _motion_rows(values):
    """``PlanRow``s whose motion order is their index, row ``i``'s motion inputs built afresh from ``values[i]`` (a
    posture value and a saved-refresh value): rows built from equal values hold equal tensors, never the same ones."""
    from cutamp.optimization.loop.plan_result import PlanRow
    from cutamp.stepping.landing_predictor import LandingState

    def saved(s):
        return {0: (LandingState((torch.tensor([s, 1.0]),), torch.tensor([s]), "nominal"), torch.tensor([[s]]), None)}
    return [PlanRow(i, {"left_q0": torch.zeros(2), "left_q1": torch.tensor([q, 2.0])}, 0.0,
                    {"score": 0.0, "human_cost": float(i), "rank": 0.0, "joint_effort": 0.0},
                    motion_inputs=(None, saved(s)))
            for i, (q, s) in enumerate(values)]


def _try_motion(rows, limit, plans=()):
    """The rows ``_validate_motion_rows`` tries, at ``limit`` tries, the motion of the rows in ``plans`` planning and
    every other failing, and its diagnostics."""
    from cutamp.motion.step_preview import _validate_motion_rows
    tried = []

    def attempt(row):
        tried.append(row.index)
        if row.index in plans:
            return ["a path"], {"motion_validation": "planned"}
        return None, {"motion_validation": "rejected", "reason": "connection failed"}
    report = _validate_motion_rows(rows, attempt, deadline=None, tries=limit)
    return tried, report


def test_rows_are_tried_in_order_up_to_the_limit():
    tried, report = _try_motion(_motion_rows([(0.0, 0.0)] * 2 + [(float(i), 0.0) for i in range(3)]), 3)
    assert tried == [0, 1, 2] and report["motion_plan_attempts"] == 3
    tried, report = _try_motion(_motion_rows([(0.0, 0.0)] * 2), 3, plans={0})
    assert tried == [0] and report["motion_plan_attempts"] == 1


from cutamp.optimization.loop.plan_optimization import optimize_plan


@needs_cuda
def test_expired_budget_is_reported(stepped_call):
    c = stepped_call
    res = optimize_plan(c["proposal"], c["world"], c["config"], c["reducer"], c["checker"], initial_state=c["initial_state"],
                              predictor=c["predictor"], timer=c["timer"], visualizer=c["visualizer"],
                              deadline=monotonic() - 1.0)
    assert res.status == "budget_exhausted" and res.rows == []


def with_pool(c, paths):
    """``c`` with ``paths`` ``[k, 1, 3]`` as the pool of step paths the plan search hands over."""
    pairs = c["proposal"].stances.pairs[:1].expand(len(paths), -1, -1).clone()
    return {**c, "proposal": dataclasses.replace(c["proposal"], stances=CandidateStances(pairs, paths))}


FAR, LEANING, NOWHERE = (0.6, 0.2, 0.0), (0.0, 0.6, 0.0), (0.0, 0.2, 0.0)  # all fail; NOWHERE with no check above zero


def too_far(k, like, command=FAR):
    """``k`` paths of one step the stepping model cannot take: 0.6 m ahead, unless another ``command`` is given."""
    return torch.tensor([[command]], dtype=like.dtype).repeat(k, 1, 1)


@needs_cuda
def test_a_start_where_no_path_passes_the_step_tests_takes_the_pools_next_paths(stepped_call):
    pool = stepped_call["proposal"].stances.paths
    make_plan(stepped_call)  # a process's first plan is solved cold and comes out a little apart
    usual = make_plan(stepped_call)
    assert usual.tests_ok.all()  # the pool's first 16 paths pass
    plan = make_plan(with_pool(stepped_call, torch.cat((too_far(32, pool), pool[:16]))))  # two batches fail first
    assert plan.tests_ok.all()
    for name, value in usual.particles.items():  # the start those 16 paths get when they come first
        torch.testing.assert_close(plan.particles[name], value, rtol=0, atol=1e-5, msg=name)
    torch.testing.assert_close(plan.local_model.slope[0], usual.local_model.slope[0], rtol=0, atol=1e-4)
    for key in ("value", "slope", "weight"):  # nothing of the failed batches is left in the lines the loop reads
        torch.testing.assert_close(plan.checks[0][key], usual.checks[0][key], rtol=0, atol=1e-4, msg=key)


@needs_cuda
@pytest.mark.parametrize("first, later, kept", [(FAR, LEANING, LEANING), (LEANING, FAR, LEANING), (FAR, NOWHERE, FAR)],
                         ids=["a later path nearer passing", "an earlier path nearer passing",
                              "a failing path with no check above zero is the worst"])
def test_a_candidate_none_of_whose_paths_passes_starts_on_the_one_nearest_passing(stepped_call, first, later, kept):
    pool = stepped_call["proposal"].stances.paths
    plan = make_plan(with_pool(stepped_call, torch.cat((too_far(16, pool, first), pool[:8], too_far(8, pool, later)))))
    assert plan.tests_ok.tolist() == [True] * 8 + [False] * 8
    u = plan.particles["step_commands_0"]
    torch.testing.assert_close(u[:8], pool[:8].to(u))
    torch.testing.assert_close(u[8:], too_far(8, pool, kept).to(u))


@needs_cuda
def test_a_plan_whose_pool_passes_the_step_tests_nowhere_fails_its_initialization(stepped_call):
    c = with_pool(stepped_call, too_far(20, stepped_call["proposal"].stances.paths))  # a batch of 16 and a rest
    res = optimize_plan(c["proposal"], c["world"], c["config"], c["reducer"], c["checker"], initial_state=c["initial_state"],
                              predictor=c["predictor"], timer=c["timer"], visualizer=c["visualizer"], deadline=None)
    assert res.status == "initialization_failed" and res.rows == []
    assert res.reason == "none of the plan's 20 step paths passes the step tests"


@needs_cuda
def test_a_missing_predictor_is_reported(stepped_call):
    c = stepped_call
    res = optimize_plan(c["proposal"], c["world"], c["config"], c["reducer"], c["checker"], initial_state=c["initial_state"],
                              predictor=None, timer=c["timer"], visualizer=c["visualizer"], deadline=None)
    assert res.status == "unavailable"


@needs_cuda
def test_a_plan_without_a_starting_path_fails_its_initialization(stepped_call, monkeypatch):
    def refuse(*args, **kwargs):
        raise NoStartingPath("16 of 16 particles found no legal, feet-clear grid path in 1000 rounds")

    monkeypatch.setattr("cutamp.sampling.plan.draw_step_paths", refuse)
    c = stepped_call
    res = optimize_plan(c["proposal"], c["world"], c["config"], c["reducer"], c["checker"], initial_state=c["initial_state"],
                              predictor=c["predictor"], timer=c["timer"], visualizer=c["visualizer"], deadline=None)
    assert res.status == "initialization_failed" and res.rows == []
    assert res.reason == "16 of 16 particles found no legal, feet-clear grid path in 1000 rounds"


@needs_cuda
def test_an_unresolved_result_counts_the_particles_each_requirement_fails(stepped_call):
    plan = make_plan(stepped_call)
    # Grid starts can be feasible; a step 0.5 m forward, beyond the trained 0.33 m, makes every particle fail.
    with torch.no_grad():
        plan.particles["step_commands_0"][..., 0] = 0.5
    res = final_rows(plan, plan.particles, stepped_call["reducer"], stepped_call["checker"])
    assert res.status == "unresolved"
    counts = res.diagnostics["failure_counts"]
    assert set(res.diagnostics["failed_constraints"]) <= set(counts) and all(0 < v <= 16 for v in counts.values())


@needs_cuda
def test_a_refresh_puts_drifted_postures_back_on_the_landing(stepped_call):
    """Adam slid each posture's base 3 cm (as measured in the loop); the refresh puts feet and hand back."""
    plan = make_plan(stepped_call)
    p = plan.particles
    names = list(plan.start_postures)
    kept = {k: p[k] for k in names}
    for k in names:
        p[k].requires_grad_()
    with torch.no_grad():
        for k in names:
            p[k][:, :2] += 0.03  # base x and y
    drifted = plan(plan.rollout_fn(p), p)["KinematicConstraint"]["values"]
    assert drifted["sole_pos_err"].median() > SOLE_POS_TOL
    plan.refresh(p)
    assert all(p[k] is kept[k] and p[k].requires_grad for k in names)
    values = plan(plan.rollout_fn(p), p)["KinematicConstraint"]["values"]
    assert values["sole_pos_err"].median() <= SOLE_POS_TOL
    assert values["retract_sole_pos_err"].median() <= SOLE_POS_TOL
    assert values["pos_err"].median() <= 0.005


@needs_cuda
def test_the_refresh_tests_do_not_compare_the_landing_with_the_command(stepped_call):
    from cutamp.optimization.loop.plan_optimization import landing_constraint_rows
    plan = make_plan(stepped_call)
    start, commands, prediction, _ = plan.last[0]
    feet = plan.predictor.model.feet(start.tensors[:6])[0]
    rows, passed = landing_constraint_rows(plan.predictor, feet, plan.orders[0], commands, prediction,
                                           plan.world.model)
    assert not any(k.endswith(("precision", "deadline_xy", "deadline_yaw")) for k in rows)
    phases = prediction.steps[0].phases
    assert torch.equal(passed, phases.deadline_ok & phases.hold_ok & phases.support_ok)


@needs_cuda
def test_self_collision_slope_scales_with_its_weight(stepped_call):
    from curobo.types import JointState
    from cutamp.optimization.ik.projection import _self_pairs
    world = stepped_call["world"]
    plan = make_plan(stepped_call)
    i, j, _ = _self_pairs(world.kinematics)
    spheres = world.kinematics.compute_kinematics(JointState.from_position(world.q_init[None])).robot_spheres
    spheres = spheres.reshape(1, 1, -1, 4).clone()
    spheres[0, 0, i[0], :3] = spheres[0, 0, j[0], :3]      # one checked pair, centre on centre

    def slope(cost_fn, scale):
        s = spheres.clone().requires_grad_(True)
        cost_fn.self_collision_cost_fn.setup_batch_tensors(1, 1)
        value = cost_fn.self_collision_cost_fn.forward(s)
        assert value.sum() > 0
        return torch.autograd.grad((scale * value).sum(), s)[0].abs().sum()

    assert float(slope(plan.cost_function, 1000.0)) == pytest.approx(1000.0 * float(slope(plan.cost_function, 1.0)), rel=1e-4)


@needs_cuda
def test_a_refresh_puts_postures_back_and_runs_no_starting_solve(stepped_call, monkeypatch):
    plan = make_plan(stepped_call)
    p, calls = plan.particles, []
    monkeypatch.setattr(plan, "_start_postures", lambda *a, **k: pytest.fail("a refresh set a starting posture"))
    run_block, project_constraints = plan._run_block, plan.project_constraints
    monkeypatch.setattr(plan, "_run_block", lambda j, *a: (calls.append(("block", j)), run_block(j, *a))[1])
    def projected(q, blocks=None):
        calls.append(("back", tuple(blocks)))
        return project_constraints(q, blocks)

    monkeypatch.setattr(plan, "project_constraints", projected)
    with torch.no_grad():
        p["step_commands_0"][..., 0] += 0.005
    plan.refresh(p)
    assert calls == [("block", 0), ("back", (0,)), ("back", (1,))]       # each block's postures before the next block


@needs_cuda
def test_the_postures_follow_the_feet(stepped_call):
    plan = make_plan(stepped_call)
    p = plan.particles
    with torch.no_grad():
        table, targets = plan.stance_table(p), plan.hand_targets(p)
        reach = torch.ones(16, dtype=torch.bool, device="cuda")
        # A posture its limits keep off its hand and feet is the checker's to reject, not this test's to measure.
        for name, j in plan.block_of.items():
            op = plan.groups[j][1]
            hand = (targets[j], op.operator.metadata.arm) if name == op.arg("q") else ()
            reach &= pose_constraints.residuals(plan.world, p[name], table[name], *hand, heading=0.0)[0].abs().amax(1) < 5e-3
        p["step_commands_0"][..., 1] += 0.005                           # every stance moves 5 mm
        moved = plan(plan.rollout(p), p)["KinematicConstraint"]["values"]
    assert reach.sum() >= 8
    for row in ("pos_err", "sole_pos_err", "retract_sole_pos_err"):
        assert moved[row][reach].amax() < 1e-3
    assert set(plan.constraint_jac) == set(plan.block_of)


@needs_cuda
def test_every_posture_on_a_stance_hands_on_its_share(stepped_call):
    plan = make_plan(stepped_call)
    p = plan.particles
    for name in ("step_commands_0", *plan.block_of):
        p[name].requires_grad_()
    plan.rollout(p)
    u = p["step_commands_0"]
    shares = []
    for only in (None, *plan.block_of):                                   # every posture, then one at a time
        u.grad = torch.zeros_like(u)
        for name in plan.block_of:
            p[name].grad = torch.ones_like(p[name]) if only in (None, name) else torch.zeros_like(p[name])
        plan.transfer_gradients(p)
        shares.append(u.grad.clone())
        if only is None:
            for name in plan.block_of:
                assert (plan.constraint_jac[name] @ p[name].grad.double()[..., None]).abs().amax() < 1e-4
    torch.testing.assert_close(shares[0], sum(shares[1:]), atol=1e-5, rtol=1e-4)
    assert all(s.isfinite().all() and s.abs().sum() > 0 for s in shares[1:])   # the place has no step of its own


@needs_cuda
def test_the_placements_share_is_the_slope_along_the_held_surface(stepped_call):
    """The place posture's gradient reaches the placement through transfer_gradients as the slope of the cost along the
    held surface, measured by putting the posture back on the hand target of a moved placement: its x, y and z move the
    hand's position rows, its yaw the rotation rows too. Measured only on the rows where neither measuring move clamps a
    joint onto a limit: there the slope is one-sided, and pose_constraints.project's J leaves a joint free until it sits
    on one."""
    from cutamp.stepping.stance import stance_joint_limits
    plan = make_plan(stepped_call)
    p = plan.particles
    op = plan.groups[1][1]
    name, key, arm = op.arg("q"), op.arg("placement"), op.operator.metadata.arm
    for k in ("step_commands_0", key, *plan.block_of):
        p[k].requires_grad_()
    plan.rollout(p)                                                     # every posture projected, its J kept
    w = torch.randn(p[name].shape[1], generator=torch.Generator().manual_seed(3)).cuda()
    for k in ("step_commands_0", key, *plan.block_of):
        p[k].grad = w.expand_as(p[k]).clone() if k == name else torch.zeros_like(p[k])
    plan.transfer_gradients(p)
    share = p[key].grad.clone()
    d = 1e-3
    with torch.no_grad():
        stance, q0 = plan.stance_table(p)[name], p[name].detach().clone()

        def projected_at(c, by):
            moved = {**p, key: p[key].detach().clone()}
            moved[key][:, c] += by
            return pose_constraints.project(plan.world, q0, stance, plan.hand_targets(moved)[1], arm, heading=0.0)[0]

        lower, upper = stance_joint_limits(stance.to(q0), *plan.world.joint_limits.to(q0), plan.world.model, heading=0.0)

        def on_limit(x):
            return (x <= lower + 1e-7) | (x >= upper - 1e-7)

        for c in range(4):
            up, down = projected_at(c, d), projected_at(c, -d)
            measured = ((up - down) @ w) / (2 * d)
            error = (measured - share[:, c]).abs() / (share[:, c].abs() + 1e-3 * w.norm())
            smooth = ~((on_limit(up) | on_limit(down)) & ~on_limit(q0)).any(1)
            assert int(smooth.sum()) >= 4 and error[smooth].median() < 0.05, (c, error, smooth)


@needs_cuda
def test_a_placement_stays_on_its_support(stepped_call):
    from torch.optim import Adam
    from cutamp.utils.placement import project_supported_placement
    plan = make_plan(stepped_call)
    p, world = plan.particles, plan.world
    op = plan.groups[1][1]
    key = op.arg("placement")
    for name in (key, "step_commands_0", *plan.block_of):
        p[name].requires_grad_()
    plan.rollout(p)
    for name in (key, "step_commands_0", *plan.block_of):
        p[name].grad = torch.zeros_like(p[name])
    p[key].grad[:, 2] = 1.0                                             # pushed down, off its support
    params = [p[name] for name in (key, "step_commands_0", *plan.block_of)]
    plan.step(Adam(params, lr=0.05), params, p)
    on = project_supported_placement(p[key].detach(), world.get_collision_spheres(op.arg("obj")),
                                     world.get_aabb(op.arg("surface")))
    torch.testing.assert_close(p[key].detach(), on)


@needs_cuda
def test_the_hand_and_feet_rows_leave_the_loss(stepped_call):
    plan = make_plan(stepped_call)
    p = plan.particles
    with torch.no_grad():
        cost = plan(plan.rollout(p), p)
        before = stepped_call["reducer"](cost)
        for row in cost["KinematicConstraint"]["values"].values():
            row += 1.0
    assert set(cost["KinematicConstraint"]["weights"]) == set(cost["KinematicConstraint"]["values"])
    torch.testing.assert_close(stepped_call["reducer"](cost), before)


@needs_cuda
def test_the_loss_weighs_each_requirement_per_particle(stepped_call):
    from cutamp.stepping.stance import UNIT_M
    plan = make_plan(stepped_call)
    p = plan.particles
    with torch.no_grad():
        cost = plan(plan.rollout(p), p)
    weights = cost["Motion"]["weights"]["self_collision"]
    assert weights.shape == cost["Motion"]["values"]["self_collision"].shape and (weights == 1 / UNIT_M).all()
    assert all((w == 10.0).all() for w in cost["FunctionalStability"]["weights"].values())  # the configured weight
    assert all((w == 0).all() for w in cost["KinematicConstraint"]["weights"].values())
    short = cost["Motion"]["values"]["self_collision"] > 0
    plan.refresh(p)
    with torch.no_grad():
        again = plan(plan.rollout(p), p)["Motion"]["weights"]["self_collision"]
    assert torch.equal(again > 1 / UNIT_M, short)


@needs_cuda
def test_the_cost_at_start_weights_stays_while_the_weights_double(stepped_call):
    """Two refreshes double every violated row's weight while the values stay: the total the countdown reads stays,
    the loss's total rises."""
    from cutamp.optimization.objective.plan_costs import GROWTH
    plan, reducer = make_plan(stepped_call), stepped_call["reducer"]
    p = plan.particles
    with torch.no_grad():
        rollout = plan.rollout(p)
        cost = plan(rollout, p)
        at_start, total = cost["soft"]["cost_at_start_weights"], reducer(cost)
        for _ in range(2):
            plan.weights.grow()
            for line in plan.checks.values():
                line["weight"] = torch.where(line["value"] > 0, line["weight"] * GROWTH, line["weight"])
        again = plan(rollout, p)
        grown = reducer(again)
    # every weight is at its start at the first call; the countdown's total leaves the comfort term out
    torch.testing.assert_close(at_start + cost["soft"]["values"]["comfort"], total, equal_nan=True)
    assert not at_start.requires_grad and at_start.shape == (16,)
    torch.testing.assert_close(again["soft"]["cost_at_start_weights"], at_start, rtol=0, atol=0, equal_nan=True)
    finite = total.isfinite()
    assert (grown[finite] >= total[finite]).all() and (grown[finite] > total[finite]).any()


@needs_cuda
def test_the_checks_are_a_straight_line_in_the_commands(stepped_call):
    plan = make_plan(stepped_call)
    p = plan.particles
    line = plan.checks[0]
    assert line["value"].shape == line["weight"].shape == (16, len(line["names"]))
    assert line["slope"].shape == (16, len(line["names"]), 3) and torch.equal(line["at"], plan.local_model.at[0])
    assert any(name.startswith("geometry_") for name in line["names"])
    assert not any(name.endswith(("travel", "bound", "precision", "deadline_xy")) for name in line["names"])
    u = p["step_commands_0"].requires_grad_()
    cost = plan(plan.rollout(p), p)
    torch.testing.assert_close(cost["StepChecks"]["values"]["lines"],
                               (line["weight"] * line["value"].clamp_min(0)).sum(1).to(u), atol=1e-6, rtol=1e-5)
    k = 0
    line["value"][:], line["slope"][:] = -1.0, 0.0                  # every other check met, with no slope
    line["value"][:, k], line["slope"][:, k] = 1.0, torch.tensor([2.0, 0.0, 0.0], device=u.device)
    cost = plan(plan.rollout(p), p)
    (grad,) = torch.autograd.grad(cost["StepChecks"]["values"]["lines"].sum(), u)
    torch.testing.assert_close(grad[:, 0, 0], 2.0 * line["weight"][:, k].to(grad))


@needs_cuda
def test_a_checks_weight_doubles_while_it_fails(stepped_call, monkeypatch):
    from cutamp.optimization.loop import plan_optimization as step_loop
    from cutamp.optimization.objective.plan_costs import GROWTH, WEIGHT_CAP
    plan = make_plan(stepped_call)
    weight = plan.checks[0]["weight"]
    assert (weight == 1.0).all()
    k, read = 0, step_loop.lines

    def failing(*args):                                             # check k fails on every particle, the rest pass
        value, slope = read(*args)
        value[:], value[:, k] = -1.0, 1.0
        return value, slope

    monkeypatch.setattr(step_loop, "lines", failing)
    weight[0, k], weight[1, k] = WEIGHT_CAP, 3.0
    before = weight.clone()
    plan.refresh(plan.particles)
    after = plan.checks[0]["weight"]
    assert after[0, k] == WEIGHT_CAP and after[1, k] == 3.0 * GROWTH and (after[2:, k] == GROWTH).all()
    others = torch.arange(after.shape[1], device=after.device) != k
    assert torch.equal(after[:, others], before[:, others])


def test_clearances_are_read_on_the_copies_of_violating_particles_only():
    from cutamp.optimization.loop.plan_optimization import _clearances
    n, blocks = 3, 4
    row = torch.arange(blocks * n, dtype=torch.float64)
    table = {"a": 5.0 + row, "b": 100.0 + row}                               # every row of the rollout its own values
    table["a"][:n] = torch.tensor([1e-6, 2e-6, 0.0], dtype=torch.float64)   # the verdict accepts 1e-6: only particle 1
    table["b"][:n] = 0.0
    verdict = torch.tensor([True, False, True] + [False] * (blocks - 1) * n)
    calls = []

    peaks = [torch.tensor([[0, 1], [2, 3], [4, 5]]), torch.tensor([[6, 7], [8, 9], [10, 11]])]   # two steps, two checks

    def check(rows, ticks=None):
        calls.append((rows.tolist(), None if ticks is None else [t.tolist() for t in ticks]))
        return {"valid": verdict[rows], "steps": [], "penetration": {k: v[rows] for k, v in table.items()},
                "load_status": "unloaded", "peak_ticks": [] if ticks is not None else [t[rows] for t in peaks]}

    valid, pen = _clearances(check, n, blocks, "cpu")
    # The own rows at every tick, then particle 1's three copies at the ticks its own row's checks peak at.
    assert calls == [([0, 1, 2], None), ([4, 7, 10], [[[2, 3]] * 3, [[8, 9]] * 3])]
    assert valid.tolist() == [True, False, True]
    assert pen["a"].reshape(blocks, n).tolist() == [[1e-6, 2e-6, 0.0], [1e-6, 9.0, 0.0], [1e-6, 12.0, 0.0],
                                                    [1e-6, 15.0, 0.0]]     # rows 4, 7 and 10 where they belong
    assert pen["b"].reshape(blocks, n).tolist() == [[0.0, 0.0, 0.0], [0.0, 104.0, 0.0], [0.0, 107.0, 0.0],
                                                    [0.0, 110.0, 0.0]]
    table["a"][1] = 0.0
    calls.clear()
    _clearances(check, n, blocks, "cpu")
    assert calls == [([0, 1, 2], None)]                          # nothing violated: the own rows only


@needs_cuda
def test_a_refresh_checks_the_copies_of_violating_particles_only(stepped_call, monkeypatch):
    from cutamp.optimization.loop import plan_optimization as step_loop
    plan = make_plan(stepped_call)
    p, n = plan.particles, 16
    objects, _, held = step_loop.targets_of_values(plan.groups, plan.world, plan.pools, p)
    mark = torch.arange(n, device=p["left_q0"].device) * 1e-4                   # each particle's scene is its own
    scene = {name: pose.clone() for name, pose in objects[0].items()}
    carried = {arm: (name, pose.clone()) for arm, (name, pose) in held[1].items()}   # as if the pick's object is held
    for pose in (*scene.values(), *(pose for _, pose in carried.values())):
        pose[:, 0, 3] += mark
    rollout, calls = {}, []
    refresh_block, geometry = step_loop.refresh_block, step_loop.validate_step_geometry

    def block(*args, **kw):
        out = refresh_block(*args, **kw)
        rollout["all"] = out.copies
        return out

    def check(world, adapter, prediction, *, object_poses, held, ticks=None):
        out = geometry(world, adapter, prediction, object_poses=object_poses, held=held, ticks=ticks)
        if not calls:                                           # particles 2 and 5 violate a clearance, the rest none
            for value in out["penetration"].values():
                value.zero_()
            next(iter(out["penetration"].values()))[[2, 5]] = 1.0
            rollout["peaks"] = out["peak_ticks"]
        else:
            rollout["ticks"] = ticks
        calls.append((prediction.steps[-1].achieved, object_poses, held))
        return out

    monkeypatch.setattr(step_loop, "refresh_block", block)
    monkeypatch.setattr(step_loop, "validate_step_geometry", check)
    plan._run_block(0, p, None, plan.incoming, scene, carried)
    rows = torch.tensor([18, 21, 34, 37, 50, 53], device=mark.device)           # their copies, block by block
    assert [len(intended) for intended, _, _ in calls] == [n, len(rows)]
    for (intended, poses, hand), chosen in zip(calls, (torch.arange(n, device=mark.device), rows)):
        assert torch.equal(intended, rollout["all"].steps[-1].achieved[chosen])
        assert all(torch.equal(poses[name], scene[name][chosen % n]) for name in scene)
        assert all(torch.equal(hand[arm][1], carried[arm][1][chosen % n]) for arm in carried)
    # The copies are checked at the ticks their particle's own row peaks at, not at every tick.
    assert all(torch.equal(asked, own[[2, 5]].repeat(3, 1)) for asked, own in zip(rollout["ticks"], rollout["peaks"]))
    line = plan.checks[0]
    geometry_checks = [k for k, name in enumerate(line["names"]) if name.startswith("geometry_")]
    others = [i for i in range(n) if i not in (2, 5)]
    assert (line["slope"][others][:, geometry_checks] == 0).all()               # no violation, no slope


@needs_cuda
def test_a_particle_the_geometry_check_fails_fails_its_refresh(stepped_call, monkeypatch):
    from cutamp.optimization.loop import plan_optimization as step_loop
    plan = make_plan(stepped_call)
    p, n = plan.particles, 16
    objects, _, held = step_loop.targets_of_values(plan.groups, plan.world, plan.pools, p)
    passed = plan._run_block(0, p, None, plan.incoming, objects[0], held[0])[0]
    assert passed.any()
    row, real = int(passed.nonzero()[0]), step_loop.validate_step_geometry

    def failing(*args, **kw):
        out = real(*args, **kw)
        if len(out["valid"]) == n:                               # the own rows' verdict; a copies call has 3 k rows
            out["valid"][row] = False
        return out

    monkeypatch.setattr(step_loop, "validate_step_geometry", failing)
    again = plan._run_block(0, p, None, plan.incoming, objects[0], held[0])[0]
    others = torch.arange(n, device=passed.device) != row
    assert not again[row] and torch.equal(again[others], passed[others])


@needs_cuda
def test_a_checked_row_reads_what_a_check_of_every_row_reads(stepped_call, monkeypatch):
    """Up to rounding: an overlap is summed over thousands of sphere pairs in float32, and the last bits of a batched
    product follow the size of the batch, so the two cannot agree to the bit."""
    from cutamp.optimization.loop import plan_optimization as step_loop
    plan = make_plan(stepped_call)
    p, n = plan.particles, 16
    objects, _, held = step_loop.targets_of_values(plan.groups, plan.world, plan.pools, p)
    # As if the pick's object is held, pushed 15 cm along one of the six axes of the hand, so that it overlaps the
    # robot's body on some particles.
    axis = torch.cat((torch.eye(3), -torch.eye(3))).to(p["left_q0"])[torch.arange(n) % 6]
    carried = {}
    for arm, (name, pose) in held[1].items():
        carried[arm] = (name, pose.clone())
        carried[arm][1][:, :3, 3] += 0.15 * axis
    assert carried
    rollout, seen = {}, []
    refresh_block, real = step_loop.refresh_block, step_loop.validate_step_geometry

    def block(*args, **kw):
        rollout["all"] = refresh_block(*args, **kw)
        return rollout["all"]

    def recorded(world, adapter, prediction, *, object_poses, held, ticks=None):
        out = real(world, adapter, prediction, object_poses=object_poses, held=held, ticks=ticks)
        seen.append({name: value.clone() for name, value in out["penetration"].items()})
        if len(seen) == 1:                                       # particles 2 and 5 violate a clearance as well
            next(iter(out["penetration"].values()))[[2, 5]] = 1.0
            rollout["peaks"] = out["peak_ticks"]
        return out

    monkeypatch.setattr(step_loop, "refresh_block", block)
    monkeypatch.setattr(step_loop, "validate_step_geometry", recorded)
    plan._run_block(0, p, None, plan.incoming, objects[0], carried)
    copies = rollout["all"].copies
    assert all(part.isfinite().all() for step in copies.steps for part in step.trajectory)   # no row was zeroed
    # Every row, each at the ticks its particle's own row is deepest at: what an own row reads over all its ticks.
    every = real(plan.world, plan.adapter, copies, object_poses={k: v.repeat(4, 1, 1) for k, v in objects[0].items()},
                 held={arm: (name, pose.repeat(4, 1, 1)) for arm, (name, pose) in carried.items()},
                 ticks=[t.repeat(4, 1) for t in rollout["peaks"]])["penetration"]
    own, theirs = seen
    violating = (torch.stack(tuple(own.values()), 1) > 1e-6).any(1)
    violating[[2, 5]] = True
    rows = (torch.arange(1, 4, device=violating.device)[:, None] * n + violating.nonzero().flatten()).flatten()
    assert any((value > 0).any() for name, value in every.items() if name.startswith("payload_robot"))
    for name in every:
        # An own row over all its ticks against the same row at its deepest ticks: a batch of another size, so the
        # GPU's products round differently (9 micrometres on a 2.4 m overlap).
        torch.testing.assert_close(own[name], every[name][:n], rtol=1e-5, atol=2e-5, msg=name)
        torch.testing.assert_close(theirs[name], every[name][rows], rtol=1e-5, atol=1e-7, msg=name)


def refreshed_state(plan) -> dict:
    """By name, the tensors a refresh or an evaluation writes and the cost reads: the local landing model, the checks'
    lines, the tests' verdict, the requirements' weights and their violated flags."""
    tensors = {"tests_ok": plan.tests_ok}
    for j in plan.command_names:
        tensors.update({f"standin_{k}_{j}": getattr(plan.local_model, k)[j] for k in ("relative", "slope", "at")})
        tensors.update({f"check_{k}_{j}": plan.checks[j][k] for k in ("value", "slope", "at", "weight")})
    tensors.update({f"weight_{key}": w for key, w in plan.weights.weight.items()})
    tensors.update({f"violated_{key}": v for key, v in plan.weights.violated.items()})
    return tensors


@needs_cuda
def test_a_refresh_writes_what_the_cost_reads_in_place(stepped_call):
    """A recorded Adam step reads the local landing model, the checks' lines, the tests' verdict and the weights at the
    addresses they had when it was recorded."""
    plan = make_plan(stepped_call)
    p = plan.particles
    plan(plan.rollout(p), p)                                     # the weights exist from the first evaluation on
    before = refreshed_state(plan)
    kept = {name: (tensor, tensor.data_ptr()) for name, tensor in before.items()}
    with torch.no_grad():
        p["step_commands_0"] += 0.01
    plan.refresh(p)
    plan(plan.rollout(p), p)
    after = refreshed_state(plan)
    assert list(after) == list(before)
    moved = [name for name, (tensor, pointer) in kept.items()
             if after[name] is not tensor or tensor.data_ptr() != pointer]
    assert not moved, moved
    torch.testing.assert_close(plan.local_model.at[0], p["step_commands_0"].detach())   # and it holds the new values


def run_loop(c, cuda_graphs: bool, steps: int = 12, viewer: bool = False):
    """``(plan, opt_metrics)``: the stepped plan of ``c`` through ``steps`` Adam steps of the real loop, a refresh every
    5, without the stop rule; with ``viewer`` the loop keeps each step's costs for a viewer that shows nothing."""
    from dataclasses import replace

    from cutamp.optimization.loop.adam_loop import run_adam_loop
    from cutamp.tests.conftest import SpyVis, run_optimizer

    torch.manual_seed(641)                                       # the placements are drawn from the global generator
    plan = make_plan(c)
    config = replace(c["config"], num_opt_steps=steps, refresh_interval=5, early_stop_patience=0,
                     cuda_graphs=cuda_graphs)
    metrics, _ = run_optimizer(
        plan, config, visualizer=SpyVis(config) if viewer else None,
        optimizer=lambda plan, timer, vis: run_adam_loop(plan, config, c["reducer"], c["checker"], timer, vis))
    return plan, metrics


@needs_cuda
def test_a_stepped_plans_recorded_step_equals_the_eager_one(stepped_call, monkeypatch):
    """Every replay of the recorded Adam step against the same step run eagerly on copies of the particles, at
    float32 tolerance, through two refreshes: its scalars, every gradient and, kept for the viewer, every cost row."""
    from cutamp.tests.conftest import install_step_replay_spy
    replays = install_step_replay_spy(monkeypatch)
    _, metrics = run_loop(stepped_call, cuda_graphs=True, viewer=True)
    assert replays == [list(range(12))]


@needs_cuda
def test_the_recordings_guard_covers_what_the_cost_runs_and_reads(stepped_call, monkeypatch):
    """A recording bakes in the address of every tensor it reads and of every buffer a kinematics object writes."""
    from curobo.kinematics import Kinematics
    plan = make_plan(stepped_call)
    p, reducer = plan.particles, stepped_call["reducer"]
    for name in (*plan.block_of, *plan.command_names.values()):
        p[name].requires_grad_()
    plan.project_constraints(p)
    used, run = [], Kinematics.compute_kinematics
    monkeypatch.setattr(Kinematics, "compute_kinematics",
                        lambda self, *a, **k: (used.append(self), run(self, *a, **k))[1])
    reducer(plan(plan.rollout_fn(p), p), consider_types=frozenset(("constraint", "cost"))).mean().backward()
    tensors, kinematics = plan.recorded()
    assert len(used) >= 3 and all(any(kin is ran for kin in kinematics) for ran in used)
    missing = [name for name, tensor in refreshed_state(plan).items() if not any(tensor is t for t in tensors)]
    assert not missing, missing


@needs_cuda
def test_a_moved_address_stops_the_stepped_plans_replay(stepped_call, monkeypatch):
    """The guard reads the plan's own list at every replay: whatever the recorded step reads must be where it was.
    Here a tensor a refresh writes moves."""
    from cutamp.optimization.loop.cuda_graphs import CapturedGraph
    replay, replays = CapturedGraph.replay, []

    def spy(self):
        if self.name != "G_step":
            return replay(self)
        replays.append(self.name)
        if len(replays) == 2:                                    # between the first replay and the second
            self.body.plan.tests_ok = self.body.plan.tests_ok.clone()
        return replay(self)

    monkeypatch.setattr(CapturedGraph, "replay", spy)
    with pytest.raises(AssertionError, match="G_step: guard entries"):
        run_loop(stepped_call, cuda_graphs=True)
    assert replays == ["G_step", "G_step"]


@needs_cuda
@pytest.mark.parametrize("cuda_graphs", [True, False])
def test_the_loops_step_hands_the_gradients_on_before_the_update(stepped_call, monkeypatch, cuda_graphs):
    """When the Adam update runs, each posture's gradient moves neither its hand nor its feet (``J g = 0``): the step
    body handed it on after the backward and the grad masks."""
    update, worst = PlanOptimization.step, []

    def spy(self, optimizer, params, particles):
        for name, jac in self.constraint_jac.items():
            grad = particles[name].grad
            worst.append((jac @ torch.where(grad.isfinite(), grad, 0).double()[..., None]).abs().amax().item())
        return update(self, optimizer, params, particles)

    monkeypatch.setattr(PlanOptimization, "step", spy)
    plan, _ = run_loop(stepped_call, cuda_graphs=cuda_graphs, steps=3)
    assert len(worst) == 3 * len(plan.constraint_jac) and max(worst) < 1e-4


@needs_cuda
def test_a_refresh_without_slopes_reads_the_same_values_on_the_particles_own_rows(stepped_call, monkeypatch):
    """The loop's last refresh (after it no command moves): the same verdict, landings and check values as a full
    refresh, from the particles' own rows only, the slopes left as they were."""
    from cutamp.stepping.landing_predictor import LandingPredictor

    full, plain = make_plan(stepped_call), make_plan(stepped_call)
    for plan in (full, plain):
        with torch.no_grad():
            plan.particles["step_commands_0"][..., 0] += 0.005
    slopes = plain.local_model.slope[0].clone(), plain.checks[0]["slope"].clone()
    sizes, rollout = [], LandingPredictor.rollout
    monkeypatch.setattr(LandingPredictor, "rollout",
                        lambda self, initial, order, commands, **k: (sizes.append(len(commands)),
                                                                     rollout(self, initial, order, commands, **k))[1])
    full.refresh(full.particles)
    n, of_full = len(full.tests_ok), list(sizes)
    sizes.clear()
    plain.refresh(plain.particles, slopes=False)
    assert of_full == [4 * n] and sizes == [n]                    # one left step: 3 perturbed copies per row, or none
    assert torch.equal(plain.tests_ok, full.tests_ok)
    torch.testing.assert_close(plain.local_model.relative[0], full.local_model.relative[0], rtol=0, atol=2e-5)
    assert torch.equal(plain.local_model.at[0], full.local_model.at[0])
    torch.testing.assert_close(plain.checks[0]["value"], full.checks[0]["value"], rtol=0, atol=1e-2)
    assert torch.equal(plain.local_model.slope[0], slopes[0]) and torch.equal(plain.checks[0]["slope"], slopes[1])
    for name in full.landing_confs:
        torch.testing.assert_close(plain.particles[name], full.particles[name], rtol=0, atol=1e-4)


@needs_cuda
def test_the_start_and_each_refresh_project_the_pick_and_place_postures(stepped_call, monkeypatch):
    """A stepped plan's pick and place postures go through the planner's IK projection (balance and feet, the hand, the
    side lean to 0, the CoM to the centre, and last the least human posture cost) at the start, every posture in one
    call, and block by block at each refresh, there with little trunk bow and turn last (``upright_last``; a call of
    another size would re-size the buffers the recorded Adam step replays on), with the scene's objects; not at the
    loop's last refresh, after which nothing is judged again, and not in the Adam step's constraint projection. The
    starting postures on record are the projected ones, retracts included: the constraint projection after the IK
    projection moves those too. The calls are the staging's (``projection.gn_project_staged``), so the spy sits in the
    IK's module."""
    from cutamp.optimization.ik import projection as SL
    from cutamp.optimization.ik.projection import GN_ITERS
    from cutamp.optimization.ik.projection import GN_START_ITERS, GN_START_STAGES

    calls, project = [], SL.gn_project_balanced

    def spy(world, q, target, arm, **k):
        calls.append((k.get("iters"), k.get("stances") is not None, k.get("movables") is not None, len(q),
                      k.get("upright_last")))
        return project(world, q, target, arm, **k)

    monkeypatch.setattr(SL, "gn_project_balanced", spy)
    plan = make_plan(stepped_call)
    p, n = plan.particles, len(plan.tests_ok)
    # The pick's posture and the place's together, the hand led to its target in stages
    assert calls == [(GN_START_ITERS // GN_START_STAGES, True, True, 2 * n, False)] * GN_START_STAGES
    assert set(plan.start_postures) == set(plan.block_of)
    assert all(torch.equal(v, p[k]) for k, v in plan.start_postures.items())
    calls.clear()
    plan.refresh(p)
    assert calls == [(GN_ITERS, True, True, n, True)] * 2         # block by block, at the particles' own row count
    calls.clear()
    plan.refresh(p, slopes=False)
    plan.project_constraints(p)
    plan(plan.rollout(p), p)
    assert calls == []


@needs_cuda
def test_the_starting_projection_leaves_hand_and_feet_in_place(stepped_call):
    # Each pick and place posture starts as the posture the robot stands in; the starting projection takes its hand
    # to the target with the feet on the stance.
    plan = make_plan(stepped_call)
    p, table, targets = plan.particles, plan.stance_table(plan.particles), plan.hand_targets(plan.particles)
    for j, (_, op) in enumerate(plan.groups):
        r, _ = pose_constraints.residuals(plan.world, p[op.arg("q")], table[op.arg("q")], targets[j],
                                          op.operator.metadata.arm, heading=0.0)
        rows = r.isfinite().all(1)
        assert float(r[rows].abs().amax(1).median()) < 1e-4            # metres and radians: on the hand and the feet


@needs_cuda
def test_a_posture_leaning_back_past_the_limit_fails_the_check(stepped_call):
    # The cost's NoLeanBack row is each particle's worst backward lean past GN_LEAN_BACK over its postures, and the
    # checker fails a particle on it: a pick posture tipped 20 degrees back fails, the plan's own postures pass. The
    # posture is tipped after the rollout, whose constraint projection brings it back inside the limit.
    import math

    from cutamp.optimization.ik.projection import GN_LEAN_BACK
    from cutamp.optimization.objective.plan_costs import forward_lean

    plan = make_plan(stepped_call)
    p, model = plan.particles, plan.world.model
    pitch = list(model.joint_names).index("base_j_pitch")
    with torch.no_grad():
        rollout = plan.rollout(p)
        name = rollout["conf_params"][0]
        table = plan.stance_table(p)
        p[name][0, pitch] -= forward_lean(p[name][:1], table[name][:1], model, heading=0.0)[0] + math.radians(20)
        cost = plan(rollout, p)
        q = torch.stack([p[n] for n in rollout["conf_params"]], 1)
        stances = torch.stack([plan.stance_table(p)[n] for n in rollout["conf_params"]], 1)
        want = (-forward_lean(q, stances, model, heading=0.0) - GN_LEAN_BACK).clamp_min(0).amax(1)
    row = cost["NoLeanBack"]["values"]["lean_back"]
    torch.testing.assert_close(row, want.to(row))
    assert float(row[0]) > math.radians(5) and not bool(row[1:].any())
    mask = stepped_call["checker"].get_full_mask(cost)["NoLeanBack"]["lean_back"]
    assert not bool(mask[0]) and bool(mask[1:].all())


# ---- The comfort preference: hand targets inside the comfort region (cutamp.task_planning.comfort) ------------------

def outside_by_hand(plan, p):
    """``[n, blocks]`` metres each pick and place's hand target is outside the comfort region of its stance, computed
    here from the plan's stance table and hand targets."""
    from cutamp.task_planning.comfort import in_stance, outside

    table, targets, region = plan.stance_table(p), plan.hand_targets(p), plan.world.model.comfort
    columns = []
    for (_, op), target in zip(plan.groups, targets):
        stance = table[op.arg("q")]
        target = target.to(stance)
        local = in_stance(stance, target[:, :2, 3], xp=torch)
        columns.append(outside(region, op.operator.metadata.arm, local, target[:, 2, 3], xp=torch))
    return torch.stack(columns, 1)


@needs_cuda
def test_the_cost_has_a_comfort_term_in_units_of_5_mm(stepped_call):
    plan = make_plan(stepped_call)
    p = plan.particles
    with torch.no_grad():
        soft = plan(plan.rollout(p), p)["soft"]
        want = outside_by_hand(plan, p)
    from cutamp.stepping.stance import UNIT_M

    assert want.shape == (16, 2) and want.max() > 0.01  # the floor pick is outside for some candidate
    torch.testing.assert_close(soft["outside"], want.to(soft["outside"]), atol=1e-5, rtol=0)
    units = (want / UNIT_M).sum(1)
    torch.testing.assert_close(soft["values"]["comfort"], units.to(soft["values"]["comfort"]), atol=1e-2, rtol=1e-5)
    assert torch.equal(soft["comfort"], soft["values"]["comfort"].floor()) and not soft["comfort"].requires_grad


@needs_cuda
def test_the_comfort_terms_gradient_reaches_the_step_commands(stepped_call):
    plan = make_plan(stepped_call)
    p = plan.particles
    u = p["step_commands_0"].requires_grad_()
    term = plan(plan.rollout(p), p)["soft"]["values"]["comfort"]
    (grad,) = torch.autograd.grad(term.sum(), u)
    outside_pick = outside_by_hand(plan, p)[:, 0] > 1e-3  # the pick is the block the step is before
    assert outside_pick.any() and grad.isfinite().all()
    assert (grad[outside_pick].abs().amax((1, 2)) > 0).all()  # the feet are pulled where the target is outside


@needs_cuda
def test_a_particle_outside_the_region_is_still_valid(stepped_call):
    plan = make_plan(stepped_call)
    p = plan.particles
    with torch.no_grad():
        cost = plan(plan.rollout(p), p)
        masks = stepped_call["checker"].get_full_mask(cost)
        far = {**cost, "soft": {**cost["soft"], "values": {**cost["soft"]["values"],
                                                           "comfort": cost["soft"]["values"]["comfort"] + 1e6}}}
        again = stepped_call["checker"].get_full_mask(far)
    assert "soft" not in masks  # a preference: the checker reads no soft value
    assert all(torch.equal(mask, again[kind][key]) for kind, items in masks.items() for key, mask in items.items())


@needs_cuda
def test_a_robot_without_a_region_has_a_zero_comfort_term(stepped_call, monkeypatch):
    from dataclasses import replace

    plan = make_plan(stepped_call)
    p = plan.particles
    bare = replace(plan.world.model, comfort=None)
    monkeypatch.setattr(type(plan.world), "model", property(lambda self: bare))
    with torch.no_grad():
        soft = plan(plan.rollout(p), p)["soft"]
    assert soft["outside"].shape == (16, 2) and not soft["outside"].any()
    assert not soft["values"]["comfort"].any() and not soft["comfort"].any()


@needs_cuda
def test_the_cost_at_start_weights_leaves_comfort_out(stepped_call, monkeypatch):
    # The loop's clock before any valid plan reads this total: feet creeping toward comfort are no progress to a plan.
    from dataclasses import replace

    plan = make_plan(stepped_call)
    p = plan.particles
    with torch.no_grad():
        soft = plan(plan.rollout(p), p)["soft"]
        assert soft["values"]["comfort"].max() > 1
        bare = replace(plan.world.model, comfort=None)
        monkeypatch.setattr(type(plan.world), "model", property(lambda self: bare))
        want = plan(plan.rollout(p), p)["soft"]["cost_at_start_weights"]
    torch.testing.assert_close(soft["cost_at_start_weights"], want, rtol=1e-6, atol=1e-4)
