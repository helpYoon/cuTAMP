import torch

from cutamp.stepping.stance import UNIT_M
from cutamp.tests.conftest import default_reducer


def test_a_failed_refresh_test_adds_nothing_to_the_loss():
    from cutamp.optimization.objective.plan_costs import RequirementWeights
    from cutamp.tests.conftest import default_checker
    reducer = default_reducer()
    cost = {"StepTests": {"type": "constraint", "values": {"refresh_tests": torch.ones(4)}}}
    RequirementWeights(reducer, default_checker()).apply(cost)  # the weight the plan's cost carries
    assert (reducer(cost) == 0).all()


import dataclasses
from time import monotonic

import pytest

from cutamp.optimization.ik import pose_constraints
from cutamp.optimization.loop.plan_optimization import PlanOptimization
from cutamp.optimization.loop.plan_result import final_rows
from cutamp.optimization.loop.step_refresh import command_rows
from cutamp.optimization.objective.posture_lookup import likeness_cost
from cutamp.sampling.steps import CandidateStances, NoStartingPath
from cutamp.stepping.chart import chart_key
from cutamp.tests.conftest import as_commanded, make_plan, needs_cuda, zero_step_plan


@needs_cuda
def test_starting_values(stepped_near_call):
    plan = make_plan(stepped_near_call)
    p = plan.particles
    assert plan.orders == ("L", "") and plan.command_names == {0: "step_commands_0"}
    u = p["step_commands_0"]
    assert u.shape == (16, 1, 3)
    proposal = stepped_near_call["proposal"]
    assert len(proposal.reach) == len(proposal.orders)
    assert proposal.stances is not None
    after, _ = as_commanded(plan.orders, plan.incoming, [u, None])
    assert all((v == 0).all() for v in command_rows(plan.orders, plan.incoming, [u, None], after,
                                                    plan.world.model).values())
    (land,) = plan.landing_confs
    _, _, prediction, _ = plan.last[0]
    torch.testing.assert_close(p[land], plan.adapter.planner(prediction.steps[-1].terminal.tensors[:6],
                                                             heading=p[chart_key(land)])[0])
    standin_after, final = plan.local_model.stances(plan.incoming, [u, None])
    torch.testing.assert_close(standin_after[0][:, -1], prediction.steps[-1].achieved, rtol=0, atol=1e-5)
    torch.testing.assert_close(final[1], final[0])
    assert plan.tests_ok.shape == (16,) and plan.tests_ok.dtype == torch.bool
    assert all(torch.isfinite(p[name]).all() for name in plan.block_of) and len(plan.block_of) >= 3


@needs_cuda
def test_a_refresh_follows_the_commands(stepped_near_call):
    plan = make_plan(stepped_near_call)
    p = plan.particles
    (land,) = plan.landing_confs
    kept, before = p[land], p[land].clone()
    with torch.no_grad():
        p["step_commands_0"][..., 0] += 0.005
    plan.refresh(p)
    assert p[land] is kept and not torch.equal(p[land], before)
    assert torch.equal(plan.local_model.at[0], p["step_commands_0"])


@needs_cuda
def test_an_expired_budget_stops_the_start(stepped_near_call):
    with pytest.raises(TimeoutError):
        make_plan(stepped_near_call, deadline=monotonic() - 1.0)


@needs_cuda
def test_a_diverged_row_leaves_its_neighbours_alone(stepped_near_call):
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    a = make_plan(stepped_near_call)
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])
    b = make_plan(stepped_near_call)  # the same draws
    start = {name: b.particles[name].clone() for name in b.block_of}
    assert all(torch.equal(v, b.particles[k]) for k, v in a.particles.items())
    a.refresh(a.particles)
    state = b._first.state  # the first block's cached hold, reused by every refresh
    state.tensors = tuple(t.clone() for t in state.tensors)  # the observed state's rows are expanded views
    state.tensors[0][3] = state.tensors[4][3] = float("nan")  # body position and joints of row 3
    b.refresh(b.particles)
    others = torch.arange(16, device="cuda") != 3
    assert not b.tests_ok[3] and torch.equal(b.tests_ok[others], a.tests_ok[others])
    assert all(torch.equal(v[others], a.particles[k][others]) for k, v in b.particles.items())
    # Row 3's postures stay as they were, since its pair is not finite.
    assert all(torch.equal(b.particles[k][3], start[k][3]) for k in start)


@needs_cuda
def test_the_cost_reads_the_standin(stepped_near_call):
    plan = make_plan(stepped_near_call)
    p = plan.particles
    for name in ("step_commands_0", *plan.block_of):
        p[name].requires_grad_()
    cost = plan(plan.rollout_fn(p), p)
    assert {"StepCommand", "StepTests"} <= set(cost)
    assert not set(cost["FunctionalStability"]["values"]) & plan.landing_confs
    assert cost["KinematicConstraint"]["values"]["retract_sole_pos_err"].shape[0] == 16
    assert torch.equal(cost["StepTests"]["values"]["refresh_tests"] > 0, ~plan.tests_ok)
    stepped_near_call["reducer"](cost).sum().backward()
    g = p["step_commands_0"].grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


@needs_cuda
def test_the_balance_cost_reads_each_postures_functional_region(stepped_near_call):
    from cutamp.optimization.objective.balance import COM_INSIDE_MARGIN, functional_region_planes, margin_from_support_planes
    from cutamp.robots.model import hip_height_percent

    plan = make_plan(stepped_near_call)
    p = plan.particles
    model = stepped_near_call["world"].model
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
def test_the_preferences_in_the_loss(stepped_near_call):
    from cutamp.stepping.stance import UNIT_M, UNIT_RAD
    from cutamp.optimization.objective.plan_costs import forward_lean, joint_effort, plan_rank, plan_score, side_lean
    plan = make_plan(stepped_near_call)
    p, world = plan.particles, plan.world
    with torch.no_grad():
        rollout = plan.rollout(p)
        cost = plan(rollout, p)
        soft = cost["soft"]
        table = plan.stance_table(p)
        names = rollout["conf_params"]
        q = torch.stack([p[name] for name in names], 1)
        stances = torch.stack([table[name] for name in names], 1)
        charts = torch.stack([p[chart_key(name)] for name in names], 1)
        refs = plan.references(p, table)
        ref_q = torch.stack([refs[n].posture for n in names], 1)
        lean = side_lean(q, stances, world.model, heading=charts) - torch.stack([refs[n].lean for n in names], 1)
        distance = (rollout["com_xy"] - torch.stack([refs[n].com for n in names], 1)).norm(dim=-1)
        bow = (forward_lean(q, stances, world.model, heading=charts)
               - forward_lean(ref_q, stances, world.model, heading=charts)).abs().amax(1)
        effort = joint_effort(world, q, heading=charts)
    assert set(soft["values"]) == {"likeness", "off_centre", "comfort"}
    tilt = lean.abs().asin().amax(1)
    torch.testing.assert_close(soft["score"], plan_score(tilt, distance.amax(1), bow).to(soft["score"]))
    # The loss's posture preference is the likeness cost itself, summed over the pick and place postures.
    torch.testing.assert_close(soft["values"]["likeness"], torch.stack(list(soft["human_costs"].values()), 1).sum(1)
                               .to(soft["values"]["likeness"]), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(soft["values"]["off_centre"], (distance / UNIT_M).sum(1).to(soft["values"]["off_centre"]))
    torch.testing.assert_close(soft["rank"], plan_rank(lean.abs().asin().amax(1), distance.amax(1)).to(soft["rank"]))
    torch.testing.assert_close(soft["effort"], effort.amax(1).to(soft["effort"]))
    # The human posture cost is each pick and place posture's likeness to its reference, the worst of them in soft.
    arm = lambda n: plan.groups[plan.block_of[n]][1].operator.metadata.arm
    want = torch.stack([likeness_cost(p[n], refs[n], world.model, arm(n)) for n in refs], 1)
    torch.testing.assert_close(torch.stack(list(plan.human_costs(p, table).values()), 1), want)
    torch.testing.assert_close(soft["bow"], forward_lean(q, stances, world.model, heading=charts).to(soft["bow"]))  # still absolute
    human = torch.stack(list(plan.human_costs(p, table).values()), 1)
    assert human.shape == (len(p["left_q0"]), 2) and (human > 0).all()
    torch.testing.assert_close(soft["human"], human.amax(1).to(soft["human"]))
    # The rows' report is compared on the postures their own rollout leaves.
    rows = final_rows(plan, p, stepped_near_call["reducer"], stepped_near_call["checker"]).rows
    with torch.no_grad():
        human = torch.stack(list(plan.human_costs(p, plan.stance_table(p)).values()), 1).amax(1)
    assert rows and all(row.metrics["human_cost"] == pytest.approx(float(human[row.index]), rel=1e-6)
                        for row in rows)
    from cutamp.stepping.chart import to_room
    for row in rows:
        for name in row.metrics["human_costs"]:
            want = to_room(row.particle[name], row.particle[chart_key(name)])
            assert row.metrics["postures"][name] == pytest.approx(want.tolist())
            assert row.metrics["reference_postures"][name] == pytest.approx(
                to_room(refs[name].posture[row.index], p[chart_key(name)][row.index]).tolist())


@needs_cuda
def test_a_pick_posture_starts_at_its_reference(world, monkeypatch):
    from cutamp.optimization.loop.plan_optimization import PlanOptimization
    monkeypatch.setattr(PlanOptimization, "project", lambda self, particles, blocks, *a, **k: None)
    plan = zero_step_plan(world, num_particles=8); p = plan.particles
    for name, ref in plan.references(p, plan.stance_table(p)).items():
        arm = plan.groups[plan.block_of[name]][1].operator.metadata.arm
        assert likeness_cost(p[name], ref, world.model, arm).max() < 1e-6


@needs_cuda
def test_joint_effort_has_a_slope(stepped_near_call):
    from cutamp.optimization.objective.plan_costs import joint_effort
    plan = make_plan(stepped_near_call)
    name = plan.groups[0][1].arg("q")
    q = plan.particles[name].detach()[:2, None].clone().requires_grad_(True)      # [2, 1, dof]
    heading = plan.particles[chart_key(name)][:2, None]
    (grad,) = torch.autograd.grad(joint_effort(plan.world, q, heading=heading).sum(), q)
    knee = list(plan.world.model.joint_names).index("left_knee_pitch_joint")
    step = torch.zeros_like(q)
    step[..., knee] = 1e-3
    with torch.no_grad():
        measured = (joint_effort(plan.world, q + step, heading=heading)
                    - joint_effort(plan.world, q - step, heading=heading)) / 2e-3
    torch.testing.assert_close(grad[..., knee], measured, rtol=1e-3, atol=1e-5)
    assert grad.isfinite().all()


@needs_cuda
def test_result_rows(stepped_near_call):
    from cutamp.optimization.objective.balance import functional_region_planes, margin_from_support_planes
    from cutamp.optimization.objective.plan_costs import plan_rank
    from cutamp.robots.model import hip_height_percent
    plan = make_plan(stepped_near_call)
    res = final_rows(plan, plan.particles, stepped_near_call["reducer"], stepped_near_call["checker"])
    assert res.endpoint_ok.shape == (16, 2) and res.status in ("model_feasible", "unresolved")
    assert all(row.motion_inputs is not None for row in res.rows)
    assert res.rows
    # Each pick and place posture's margin is its CoM's distance inside its stance's functional stability region.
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
    """Return the row indices ``_validate_motion_rows`` tries if every motion fails, and the rows of ``metrics``."""
    from cutamp.motion.step_preview import _validate_motion_rows
    from cutamp.optimization.loop.plan_result import PlanRow
    rows = [PlanRow(i, {"left_q1": torch.tensor([float(i)])}, 0.0, {**m, "com_center_distances_m": [0.004]})
            for i, m in enumerate(metrics)]
    tried = []
    def attempt(row):
        tried.append(row.index)
        return None, {"motion_validation": "failed"}
    _validate_motion_rows(rows, attempt, deadline=None)
    return tried, rows


def test_valid_rows_go_to_arm_motion_by_human_cost_then_score_then_rank_then_effort():
    # Rows A to D as (human_cost, score, rank, effort), which human cost and then score order D, B, C, A.
    rows = [(5.0, 0.1, 0.0, 1.0), (2.0, 0.5, 1.0, 1.0), (2.0, 0.9, 0.0, 3.0), (1.0, 0.9, 5.0, 1.0)]
    tried, built = _tried_in_order([{"human_cost": cost, "score": score, "rank": rank, "joint_effort": effort}
                                    for cost, score, rank, effort in rows])
    assert tried == [3, 1, 2, 0]  # D, B, C, A
    assert built[0].order == (5.0, 0.1, 0.0, 1.0)


def test_a_deep_fold_does_not_go_first_on_better_centring():
    """A row folded 117 degrees forward but better centred goes to arm motion after an upright row."""
    import math

    from cutamp.optimization.objective.plan_costs import plan_rank, plan_score

    def metrics(off_centre, bow):
        lean, off, fold = torch.tensor(0.0), torch.tensor(off_centre), torch.tensor(bow)
        return {"score": float(plan_score(lean, off, fold)), "rank": float(plan_rank(lean, off)),
                "human_cost": 10.0, "joint_effort": 0.2}

    upright, fold = metrics(0.012, 0.0), metrics(0.001, math.radians(117.0))
    assert fold["rank"] < upright["rank"] and upright["score"] < fold["score"]
    tried, _ = _tried_in_order([fold, upright])
    assert tried == [1, 0]  # upright first


def _motion_rows(values):
    """Return ``PlanRow``s in motion order whose motion inputs are built afresh from ``values``."""
    from cutamp.optimization.loop.plan_result import PlanRow
    from cutamp.stepping.landing_predictor import LandingState

    def saved(s):
        return {0: (LandingState((torch.tensor([s, 1.0]),), torch.tensor([s]), "nominal"), torch.tensor([[s]]), None)}
    return [PlanRow(i, {"left_q0": torch.zeros(2), "left_q1": torch.tensor([q, 2.0])}, 0.0,
                    {"score": 0.0, "human_cost": float(i), "rank": 0.0, "joint_effort": 0.0},
                    motion_inputs=(None, saved(s)))
            for i, (q, s) in enumerate(values)]


def _try_motion(rows, plans=()):
    """Return the rows ``_validate_motion_rows`` tries when only the rows in ``plans`` plan, and its report."""
    from cutamp.motion.step_preview import _validate_motion_rows
    tried = []

    def attempt(row):
        tried.append(row.index)
        if row.index in plans:
            return ["a path"], {"motion_validation": "planned"}
        return None, {"motion_validation": "rejected", "reason": "connection failed"}
    report = _validate_motion_rows(rows, attempt, deadline=None)
    return tried, report


def test_rows_are_tried_in_order_up_to_the_limit(monkeypatch):
    from cutamp.motion import step_preview
    monkeypatch.setattr(step_preview, "MOTION_PLAN_TRIES", 3)
    tried, report = _try_motion(_motion_rows([(0.0, 0.0)] * 2 + [(float(i), 0.0) for i in range(3)]))
    assert tried == [0, 1, 2] and report["motion_plan_attempts"] == 3
    tried, report = _try_motion(_motion_rows([(0.0, 0.0)] * 2), plans={0})
    assert tried == [0] and report["motion_plan_attempts"] == 1


from cutamp.optimization.loop.plan_optimization import optimize_plan


@needs_cuda
def test_expired_budget_is_reported(stepped_near_call):
    c = stepped_near_call
    res = optimize_plan(c["proposal"], c["world"], c["config"], c["reducer"], c["checker"], initial_state=c["initial_state"],
                              predictor=c["predictor"], timer=c["timer"], visualizer=c["visualizer"],
                              deadline=monotonic() - 1.0)
    assert res.status == "budget_exhausted" and res.rows == []


def with_pool(c, paths):
    """Return ``c`` with ``paths`` as the pool of step paths the plan search hands over."""
    pairs = c["proposal"].stances.pairs[:1].expand(len(paths), -1, -1).clone()
    return {**c, "proposal": dataclasses.replace(c["proposal"], stances=CandidateStances(pairs, paths))}


FAR, LEANING, NOWHERE = (0.6, 0.2, 0.0), (0.0, 0.6, 0.0), (0.0, 0.2, 0.0)  # all fail, NOWHERE with no check above zero


def too_far(k, like, command=FAR):
    """Return ``k`` one-step paths of ``command``, by default one the step model cannot take."""
    return torch.tensor([[command]], dtype=like.dtype).repeat(k, 1, 1)


@needs_cuda
def test_a_start_where_no_path_passes_the_step_tests_takes_the_pools_next_paths(stepped_near_call):
    pool = stepped_near_call["proposal"].stances.paths
    make_plan(stepped_near_call)  # a warm-up, since a process's first plan comes out a little apart
    usual = make_plan(stepped_near_call)
    assert usual.tests_ok.all()  # the pool's first 16 paths pass
    plan = make_plan(with_pool(stepped_near_call, torch.cat((too_far(32, pool), pool[:16]))))  # two batches fail first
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
def test_a_candidate_none_of_whose_paths_passes_starts_on_the_one_nearest_passing(stepped_near_call, first, later, kept):
    pool = stepped_near_call["proposal"].stances.paths
    plan = make_plan(with_pool(stepped_near_call, torch.cat((too_far(16, pool, first), pool[:8], too_far(8, pool, later)))))
    assert plan.tests_ok.tolist() == [True] * 8 + [False] * 8
    u = plan.particles["step_commands_0"]
    torch.testing.assert_close(u[:8], pool[:8].to(u))
    torch.testing.assert_close(u[8:], too_far(8, pool, kept).to(u))


@needs_cuda
def test_a_plan_whose_pool_passes_the_step_tests_nowhere_fails_its_initialization(stepped_near_call):
    c = with_pool(stepped_near_call, too_far(20, stepped_near_call["proposal"].stances.paths))  # a batch of 16 and a rest
    res = optimize_plan(c["proposal"], c["world"], c["config"], c["reducer"], c["checker"], initial_state=c["initial_state"],
                              predictor=c["predictor"], timer=c["timer"], visualizer=c["visualizer"], deadline=None)
    assert res.status == "initialization_failed" and res.rows == []
    assert res.reason == "none of the plan's 20 step paths passes the step tests"


@needs_cuda
def test_a_plan_without_a_starting_path_fails_its_initialization(stepped_near_call, monkeypatch):
    def refuse(*args, **kwargs):
        raise NoStartingPath("16 of 16 particles found no legal, feet-clear grid path in 1000 rounds")

    monkeypatch.setattr("cutamp.sampling.plan.draw_step_paths", refuse)
    c = stepped_near_call
    res = optimize_plan(c["proposal"], c["world"], c["config"], c["reducer"], c["checker"], initial_state=c["initial_state"],
                              predictor=c["predictor"], timer=c["timer"], visualizer=c["visualizer"], deadline=None)
    assert res.status == "initialization_failed" and res.rows == []
    assert res.reason == "16 of 16 particles found no legal, feet-clear grid path in 1000 rounds"


@needs_cuda
def test_an_unresolved_result_counts_the_particles_each_requirement_fails(stepped_near_call):
    plan = make_plan(stepped_near_call)
    # A step 0.5 m forward, beyond the trained range, makes every particle fail.
    with torch.no_grad():
        plan.particles["step_commands_0"][..., 0] = 0.5
    res = final_rows(plan, plan.particles, stepped_near_call["reducer"], stepped_near_call["checker"])
    assert res.status == "unresolved"
    counts = res.diagnostics["failure_counts"]
    assert set(res.diagnostics["failed_constraints"]) <= set(counts) and all(0 < v <= 16 for v in counts.values())


@needs_cuda
def test_a_refresh_puts_drifted_postures_back_on_the_landing(stepped_near_call):
    """After each posture's base slides 3 cm, a refresh puts feet and hand back."""
    plan = make_plan(stepped_near_call)
    p = plan.particles
    names = list(plan.block_of)
    kept = {k: p[k] for k in names}
    for k in names:
        p[k].requires_grad_()
    with torch.no_grad():
        for k in names:
            p[k][:, :2] += 0.03  # base x and y
    drifted = plan(plan.rollout_fn(p), p)["KinematicConstraint"]["values"]
    assert drifted["sole_pos_err"].median() > UNIT_M
    plan.refresh(p)
    assert all(p[k] is kept[k] and p[k].requires_grad for k in names)
    values = plan(plan.rollout_fn(p), p)["KinematicConstraint"]["values"]
    assert values["sole_pos_err"].median() <= UNIT_M
    assert values["retract_sole_pos_err"].median() <= UNIT_M
    assert values["pos_err"].median() <= 0.005


@needs_cuda
def test_the_refresh_tests_do_not_compare_the_landing_with_the_command(stepped_near_call):
    from cutamp.optimization.loop.plan_optimization import landing_constraint_rows
    plan = make_plan(stepped_near_call)
    start, commands, prediction, _ = plan.last[0]
    feet = plan.predictor.model.feet(start.tensors[:6])[0]
    rows = landing_constraint_rows(plan.predictor, feet, plan.orders[0], commands, prediction, plan.world.model)
    assert not any(k.endswith(("precision", "deadline_xy", "deadline_yaw")) for k in rows)


@needs_cuda
def test_self_collision_slope_scales_with_its_weight(stepped_near_call):
    from cutamp.optimization.ik.projection import _self_pairs
    from cutamp.optimization.objective.balance import fk_state
    world = stepped_near_call["world"]
    plan = make_plan(stepped_near_call)
    i, j, _ = _self_pairs(world.kinematics)
    spheres = fk_state(world, world.q_init[None], heading=0.0).robot_spheres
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
def test_a_refresh_puts_postures_back_and_runs_no_starting_solve(stepped_near_call, monkeypatch):
    plan = make_plan(stepped_near_call)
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
def test_the_postures_follow_the_feet(stepped_near_call):
    plan = make_plan(stepped_near_call)
    p = plan.particles
    with torch.no_grad():
        table, targets = plan.stance_table(p), plan.hand_targets(p)
        reach = torch.ones(16, dtype=torch.bool, device="cuda")
        # Only rows whose postures reach their hand and feet are measured.
        for name, j in plan.block_of.items():
            op = plan.groups[j][1]
            hand = (targets[j], op.operator.metadata.arm) if name == op.arg("q") else ()
            reach &= pose_constraints.residuals(plan.world, p[name], table[name], *hand,
                                                heading=p[chart_key(name)])[0].abs().amax(1) < 5e-3
        p["step_commands_0"][..., 1] += 0.005                           # every stance moves 5 mm
        moved = plan(plan.rollout(p), p)["KinematicConstraint"]["values"]
    assert reach.sum() >= 8
    for row in ("pos_err", "sole_pos_err", "retract_sole_pos_err"):
        assert moved[row][reach].amax() < 1e-3
    assert set(plan.constraint_jac) == set(plan.block_of)


@needs_cuda
def test_every_posture_on_a_stance_hands_on_its_share(stepped_near_call):
    plan = make_plan(stepped_near_call)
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
def test_the_placements_share_is_the_slope_along_the_held_surface(stepped_near_call):
    """The place posture's gradient reaches the placement as the cost's slope along the held surface."""
    from cutamp.stepping.stance import stance_joint_limits
    plan = make_plan(stepped_near_call)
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
        stance, q0, heading = plan.stance_table(p)[name], p[name].detach().clone(), p[chart_key(name)]

        def projected_at(c, by):
            moved = {**p, key: p[key].detach().clone()}
            moved[key][:, c] += by
            return pose_constraints.project(plan.world, q0, stance, plan.hand_targets(moved)[1], arm,
                                            heading=heading)[0]

        lower, upper = stance_joint_limits(stance.to(q0), *plan.world.joint_limits.to(q0), plan.world.model,
                                           heading=heading)

        def on_limit(x):
            return (x <= lower + 1e-7) | (x >= upper - 1e-7)

        for c in range(4):
            up, down = projected_at(c, d), projected_at(c, -d)
            measured = ((up - down) @ w) / (2 * d)
            error = (measured - share[:, c]).abs() / (share[:, c].abs() + 1e-3 * w.norm())
            smooth = ~((on_limit(up) | on_limit(down)) & ~on_limit(q0)).any(1)
            assert int(smooth.sum()) >= 4 and error[smooth].median() < 0.05, (c, error, smooth)


@needs_cuda
def test_a_placement_stays_on_its_support(stepped_near_call):
    from torch.optim import Adam
    from cutamp.utils.placement import project_supported_placement
    plan = make_plan(stepped_near_call)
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
def test_the_hand_and_feet_rows_leave_the_loss(stepped_near_call):
    plan = make_plan(stepped_near_call)
    p = plan.particles
    with torch.no_grad():
        cost = plan(plan.rollout(p), p)
        before = stepped_near_call["reducer"](cost)
        for row in cost["KinematicConstraint"]["values"].values():
            row += 1.0
    assert set(cost["KinematicConstraint"]["weights"]) == set(cost["KinematicConstraint"]["values"])
    torch.testing.assert_close(stepped_near_call["reducer"](cost), before)


@needs_cuda
def test_the_loss_weighs_each_requirement_per_particle(stepped_near_call):
    from cutamp.stepping.stance import UNIT_M
    plan = make_plan(stepped_near_call)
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
def test_the_cost_at_start_weights_stays_while_the_weights_double(stepped_near_call):
    """Doubling the weights of violated rows leaves the cost at start weights unchanged and raises the loss."""
    from cutamp.optimization.objective.plan_costs import GROWTH
    plan, reducer = make_plan(stepped_near_call), stepped_near_call["reducer"]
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
    # at the first call the loss is the cost at start weights plus the comfort term
    torch.testing.assert_close(at_start + cost["soft"]["values"]["comfort"], total, equal_nan=True)
    assert not at_start.requires_grad and at_start.shape == (16,)
    torch.testing.assert_close(again["soft"]["cost_at_start_weights"], at_start, rtol=0, atol=0, equal_nan=True)
    finite = total.isfinite()
    assert (grown[finite] >= total[finite]).all() and (grown[finite] > total[finite]).any()


@needs_cuda
def test_the_checks_are_a_straight_line_in_the_commands(stepped_near_call):
    plan = make_plan(stepped_near_call)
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
def test_a_checks_weight_doubles_while_it_fails(stepped_near_call, monkeypatch):
    from cutamp.optimization.loop import plan_optimization as step_loop
    from cutamp.optimization.objective.plan_costs import GROWTH, WEIGHT_CAP
    plan = make_plan(stepped_near_call)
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
    table["a"][:n] = torch.tensor([1e-6, 2e-6, 0.0], dtype=torch.float64)   # only particle 1 is past the verdict's 1e-6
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
    assert calls == [([0, 1, 2], None)]                          # nothing violated, so only the own rows


@needs_cuda
def test_a_refresh_checks_the_copies_of_violating_particles_only(stepped_near_call, monkeypatch):
    from cutamp.optimization.loop import plan_optimization as step_loop
    plan = make_plan(stepped_near_call)
    p, n = plan.particles, 16
    objects, _, held = plan.targets(p)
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
def test_a_particle_the_geometry_check_fails_fails_its_refresh(stepped_near_call, monkeypatch):
    from cutamp.optimization.loop import plan_optimization as step_loop
    plan = make_plan(stepped_near_call)
    p, n = plan.particles, 16
    objects, _, held = plan.targets(p)
    passed = plan._run_block(0, p, None, plan.incoming, objects[0], held[0])[0]
    assert passed.any()
    row, real = int(passed.nonzero()[0]), step_loop.validate_step_geometry

    def failing(*args, **kw):
        out = real(*args, **kw)
        if len(out["valid"]) == n:                               # the own rows' verdict, not a copies call
            out["valid"][row] = False
        return out

    monkeypatch.setattr(step_loop, "validate_step_geometry", failing)
    again = plan._run_block(0, p, None, plan.incoming, objects[0], held[0])[0]
    others = torch.arange(n, device=passed.device) != row
    assert not again[row] and torch.equal(again[others], passed[others])


@needs_cuda
def test_a_checked_row_reads_what_a_check_of_every_row_reads(stepped_near_call, monkeypatch):
    """A checked row reads, up to float32 rounding, what a check of every row reads."""
    from cutamp.optimization.loop import plan_optimization as step_loop
    plan = make_plan(stepped_near_call)
    p, n = plan.particles, 16
    objects, _, held = plan.targets(p)
    # The held object is pushed 15 cm along one of the hand's six axes so that it overlaps the body on some particles.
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
    # Every row checked at the ticks its particle's own row is deepest at.
    every = real(plan.world, plan.adapter, copies, object_poses={k: v.repeat(4, 1, 1) for k, v in objects[0].items()},
                 held={arm: (name, pose.repeat(4, 1, 1)) for arm, (name, pose) in carried.items()},
                 ticks=[t.repeat(4, 1) for t in rollout["peaks"]])["penetration"]
    own, theirs = seen
    violating = (torch.stack(tuple(own.values()), 1) > 1e-6).any(1)
    violating[[2, 5]] = True
    rows = (torch.arange(1, 4, device=violating.device)[:, None] * n + violating.nonzero().flatten()).flatten()
    assert any((value > 0).any() for name, value in every.items() if name.startswith("payload_robot"))
    for name in every:
        # A batch of another size rounds the GPU's products differently.
        torch.testing.assert_close(own[name], every[name][:n], rtol=1e-5, atol=2e-5, msg=name)
        torch.testing.assert_close(theirs[name], every[name][rows], rtol=1e-5, atol=1e-7, msg=name)


def refreshed_state(plan) -> dict:
    """Return by name the tensors a refresh or an evaluation writes and the cost reads."""
    tensors = {"tests_ok": plan.tests_ok}
    for j in plan.command_names:
        tensors.update({f"standin_{k}_{j}": getattr(plan.local_model, k)[j] for k in ("relative", "slope", "at")})
        tensors.update({f"check_{k}_{j}": plan.checks[j][k] for k in ("value", "slope", "at", "weight")})
    tensors.update({f"weight_{key}": w for key, w in plan.weights.weight.items()})
    tensors.update({f"violated_{key}": v for key, v in plan.weights.violated.items()})
    for name, found in plan.kept_references.items():
        tensors.update({f"reference_{key}_{name}": value for key, value in zip(found._fields, found)})
    return tensors


@needs_cuda
def test_a_refresh_writes_what_the_cost_reads_in_place(stepped_near_call):
    """A refresh writes every tensor the recorded Adam step reads at the address it had when recorded."""
    plan = make_plan(stepped_near_call)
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


@needs_cuda
@pytest.mark.parametrize("slopes", [True, False])
def test_a_refresh_looks_the_references_up_again(stepped_near_call, slopes):
    """After a refresh, with or without slopes, the references the cost reads are the ones the postures have on their
    stances now, and the cost measures the mass centre from the looked-up place."""
    plan = make_plan(stepped_near_call)
    p = plan.particles
    stale = {name: found.posture.clone() for name, found in plan.kept_references.items()}
    with torch.no_grad():
        p["step_commands_0"][..., 0] += 0.01                        # the stance the step reaches moves
    plan.refresh(p, slopes=slopes)
    with torch.no_grad():
        table = plan.stance_table(p)
        fresh, places = plan.references(p, table), plan.reference_places(table)
        rollout = plan.rollout_fn(p)
        distance = plan(rollout, p)["soft"]["distance"]
    assert set(fresh) == set(plan.kept_references) == set(rollout["conf_params"])
    for name, found in fresh.items():
        kept = plan.kept_references[name]
        assert (stale[name] - found.posture).abs().amax() > 1e-4       # the start's reference is out of date
        for key in ("posture", "spread", "lean"):
            torch.testing.assert_close(getattr(kept, key), getattr(found, key), msg=key)
        # The place is held as a float64 offset in the stance's frame and carried back on the same stance, so it
        # comes back to float64 rounding.
        torch.testing.assert_close(places[name], found.com)
    # The cost reads the place at the mass centre's float32.
    want = torch.stack([fresh[name].com for name in rollout["conf_params"]], 1)
    torch.testing.assert_close(distance, (rollout["com_xy"] - want).norm(dim=-1).to(distance))


@needs_cuda
def test_the_off_centre_terms_gradient_reaches_the_step_commands(stepped_near_call):
    """The reference's mass-centre place rides the stance, so the off-centre term pulls the feet."""
    plan = make_plan(stepped_near_call)
    p = plan.particles
    u = p["step_commands_0"].requires_grad_()
    term = plan(plan.rollout(p), p)["soft"]["values"]["off_centre"]
    (grad,) = torch.autograd.grad(term.sum(), u)
    assert grad.isfinite().all() and (grad.abs().amax((1, 2)) > 0).all()


@needs_cuda
def test_a_stance_moved_without_a_refresh_takes_the_reference_place_with_it(stepped_near_call):
    """Every stance turned and shifted rigidly, with no refresh, turns and shifts the place the cost measures the mass
    centre from."""
    import math

    plan = make_plan(stepped_near_call)
    p = plan.particles
    turn, shift = 0.3, torch.tensor([0.05, -0.02], dtype=torch.float64, device=plan.incoming.device)
    c, s = math.cos(turn), math.sin(turn)
    with torch.no_grad():
        before = plan.reference_places(plan.stance_table(p))
        x, y = plan.incoming[..., 0].clone(), plan.incoming[..., 1].clone()  # every stance follows the first one
        plan.incoming[..., 0], plan.incoming[..., 1] = c * x - s * y, s * x + c * y
        plan.incoming[..., :2] += shift.to(plan.incoming)
        plan.incoming[..., 2] += turn
        rollout = plan.rollout_fn(p)
        distance = plan(rollout, p)["soft"]["distance"]
    rotation = torch.tensor([[c, -s], [s, c]], dtype=torch.float64, device=shift.device)
    want = torch.stack([before[name] @ rotation.T + shift for name in rollout["conf_params"]], 1)
    torch.testing.assert_close(distance, (rollout["com_xy"] - want).norm(dim=-1).to(distance))


def run_loop(c, cuda_graphs: bool, steps: int = 12, viewer: bool = False):
    """Return the plan of ``c`` and its metrics after ``steps`` Adam steps of the real loop without the stop rule."""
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
def test_a_stepped_plans_recorded_step_equals_the_eager_one(stepped_near_call, monkeypatch):
    """Every replay of the recorded Adam step equals the eager step at float32 tolerance through two refreshes."""
    from cutamp.tests.conftest import install_step_replay_spy
    replays = install_step_replay_spy(monkeypatch)
    run_loop(stepped_near_call, cuda_graphs=True, viewer=True)
    assert replays == [list(range(12))]


@needs_cuda
def test_the_recordings_guard_covers_what_the_cost_runs_and_reads(stepped_near_call, monkeypatch):
    """The recording's guard lists every tensor the cost reads and every kinematics object it runs."""
    from curobo.kinematics import Kinematics
    plan = make_plan(stepped_near_call)
    p, reducer = plan.particles, stepped_near_call["reducer"]
    for name in (*plan.block_of, *plan.command_names.values()):
        p[name].requires_grad_()
    plan.project_constraints(p)
    used, run = [], Kinematics.compute_kinematics
    monkeypatch.setattr(Kinematics, "compute_kinematics",
                        lambda self, *a, **k: (used.append(self), run(self, *a, **k))[1])
    reducer(plan(plan.rollout_fn(p), p)).mean().backward()
    tensors, kinematics = plan.recorded()
    assert len(used) >= 3 and all(any(kin is ran for kin in kinematics) for ran in used)
    missing = [name for name, tensor in refreshed_state(plan).items() if not any(tensor is t for t in tensors)]
    assert not missing, missing


@needs_cuda
def test_a_moved_address_stops_the_stepped_plans_replay(stepped_near_call, monkeypatch):
    """A tensor a refresh writes that moves between replays stops the recorded step's replay."""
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
        run_loop(stepped_near_call, cuda_graphs=True)
    assert replays == ["G_step", "G_step"]


@needs_cuda
@pytest.mark.parametrize("cuda_graphs", [True, False])
def test_the_loops_step_hands_the_gradients_on_before_the_update(stepped_near_call, monkeypatch, cuda_graphs):
    """When the Adam update runs, each posture's gradient moves neither its hand nor its feet."""
    update, worst = PlanOptimization.step, []

    def spy(self, optimizer, params, particles):
        for name, jac in self.constraint_jac.items():
            grad = particles[name].grad
            worst.append((jac @ torch.where(grad.isfinite(), grad, 0).double()[..., None]).abs().amax().item())
        return update(self, optimizer, params, particles)

    monkeypatch.setattr(PlanOptimization, "step", spy)
    plan, _ = run_loop(stepped_near_call, cuda_graphs=cuda_graphs, steps=3)
    assert len(worst) == 3 * len(plan.constraint_jac) and max(worst) < 1e-4


@needs_cuda
def test_a_refresh_without_slopes_reads_the_same_values_on_the_particles_own_rows(stepped_near_call, monkeypatch):
    """A refresh without slopes reads a full refresh's verdict, landings and checks from the particles' own rows."""
    from cutamp.stepping.landing_predictor import LandingPredictor

    full, plain = make_plan(stepped_near_call), make_plan(stepped_near_call)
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
    assert of_full == [4 * n] and sizes == [n]                    # one step, with 3 perturbed copies per row or none
    assert torch.equal(plain.tests_ok, full.tests_ok)
    torch.testing.assert_close(plain.local_model.relative[0], full.local_model.relative[0], rtol=0, atol=2e-5)
    assert torch.equal(plain.local_model.at[0], full.local_model.at[0])
    torch.testing.assert_close(plain.checks[0]["value"], full.checks[0]["value"], rtol=0, atol=1e-2)
    assert torch.equal(plain.local_model.slope[0], slopes[0]) and torch.equal(plain.checks[0]["slope"], slopes[1])
    for name in full.landing_confs:
        torch.testing.assert_close(plain.particles[name], full.particles[name], rtol=0, atol=1e-4)


@needs_cuda
def test_the_start_and_each_refresh_project_the_pick_and_place_postures(stepped_near_call, monkeypatch):
    """The start and each refresh run the IK projection on the pick and place postures, and nothing else does."""
    from cutamp.optimization.ik import projection as SL
    from cutamp.optimization.ik.projection import GN_ITERS
    from cutamp.optimization.ik.projection import GN_START_ITERS, GN_START_STAGES

    calls, project = [], SL.gn_project_balanced

    def spy(world, q, target, arm, **k):
        calls.append((k.get("iters"), k.get("stances") is not None, k.get("movables") is not None, len(q)))
        return project(world, q, target, arm, **k)

    monkeypatch.setattr(SL, "gn_project_balanced", spy)
    plan = make_plan(stepped_near_call)
    p, n = plan.particles, len(plan.tests_ok)
    # the pick's and the place's postures together, in stages
    assert calls == [(GN_START_ITERS // GN_START_STAGES, True, True, 2 * n)] * GN_START_STAGES
    calls.clear()
    plan.refresh(p)
    assert calls == [(GN_ITERS, True, True, n)] * 2         # block by block, at the particles' own row count
    calls.clear()
    plan.refresh(p, slopes=False)
    plan.project_constraints(p)
    plan(plan.rollout(p), p)
    assert calls == []


@needs_cuda
def test_the_starting_projection_leaves_most_postures_hands_and_feet_in_place(stepped_near_call):
    """The starting projection puts most pick and place postures' hands on their targets and feet on the stance, by
    the median posture's largest residual."""
    plan = make_plan(stepped_near_call)
    p, table, targets = plan.particles, plan.stance_table(plan.particles), plan.hand_targets(plan.particles)
    for j, (_, op) in enumerate(plan.groups):
        r, _ = pose_constraints.residuals(plan.world, p[op.arg("q")], table[op.arg("q")], targets[j],
                                          op.operator.metadata.arm, heading=p[chart_key(op.arg("q"))])
        rows = r.isfinite().all(1)
        assert float(r[rows].abs().amax(1).median()) < 1e-4            # metres and radians


@needs_cuda
def test_a_posture_leaning_back_past_the_limit_fails_the_check(stepped_near_call):
    """A pick posture tipped 20 degrees back fails the NoLeanBack check, and the plan's own postures pass."""
    # The posture is tipped after the rollout, whose projection would bring it back inside the limit.
    import math

    from cutamp.optimization.ik.projection import GN_LEAN_BACK
    from cutamp.optimization.objective.plan_costs import forward_lean

    plan = make_plan(stepped_near_call)
    p, model = plan.particles, plan.world.model
    pitch = list(model.joint_names).index("base_j_pitch")
    with torch.no_grad():
        rollout = plan.rollout(p)
        name = rollout["conf_params"][0]
        table = plan.stance_table(p)
        p[name][0, pitch] -= (forward_lean(p[name][:1], table[name][:1], model, heading=p[chart_key(name)][:1])[0]
                              + math.radians(20))
        cost = plan(rollout, p)
        q = torch.stack([p[n] for n in rollout["conf_params"]], 1)
        stances = torch.stack([plan.stance_table(p)[n] for n in rollout["conf_params"]], 1)
        charts = torch.stack([p[chart_key(n)] for n in rollout["conf_params"]], 1)
        want = (-forward_lean(q, stances, model, heading=charts) - GN_LEAN_BACK).clamp_min(0).amax(1)
    row = cost["NoLeanBack"]["values"]["lean_back"]
    torch.testing.assert_close(row, want.to(row))
    assert float(row[0]) > math.radians(5) and not bool(row[1:].any())
    mask = stepped_near_call["checker"].get_full_mask(cost)["NoLeanBack"]["lean_back"]
    assert not bool(mask[0]) and bool(mask[1:].all())


# ---- The comfort preference ----------------------------------------------------------------------------------------

def outside_by_hand(plan, p):
    """Return ``[n, blocks]`` metres each pick and place's hand target lies outside its stance's comfort region."""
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
def test_the_cost_has_a_comfort_term_in_units_of_5_mm(stepped_near_call):
    plan = make_plan(stepped_near_call)
    p = plan.particles
    with torch.no_grad():
        soft = plan(plan.rollout(p), p)["soft"]
        want = outside_by_hand(plan, p)
    from cutamp.stepping.stance import UNIT_M

    assert want.shape == (16, 2) and want.max() > 0.01  # the pick from the low table is outside for some candidate
    torch.testing.assert_close(soft["outside"], want.to(soft["outside"]), atol=1e-5, rtol=0)
    units = (want / UNIT_M).sum(1)
    torch.testing.assert_close(soft["values"]["comfort"], units.to(soft["values"]["comfort"]), atol=1e-2, rtol=1e-5)
    assert torch.equal(soft["comfort"], soft["values"]["comfort"].floor()) and not soft["comfort"].requires_grad


@needs_cuda
def test_the_comfort_terms_gradient_reaches_the_step_commands(stepped_near_call):
    plan = make_plan(stepped_near_call)
    p = plan.particles
    u = p["step_commands_0"].requires_grad_()
    term = plan(plan.rollout(p), p)["soft"]["values"]["comfort"]
    (grad,) = torch.autograd.grad(term.sum(), u)
    outside_pick = outside_by_hand(plan, p)[:, 0] > 1e-3  # the pick is the block the step is before
    assert outside_pick.any() and grad.isfinite().all()
    assert (grad[outside_pick].abs().amax((1, 2)) > 0).all()  # the feet are pulled where the target is outside


@needs_cuda
def test_a_particle_outside_the_region_is_still_valid(stepped_near_call):
    plan = make_plan(stepped_near_call)
    p = plan.particles
    with torch.no_grad():
        cost = plan(plan.rollout(p), p)
        masks = stepped_near_call["checker"].get_full_mask(cost)
        far = {**cost, "soft": {**cost["soft"], "values": {**cost["soft"]["values"],
                                                           "comfort": cost["soft"]["values"]["comfort"] + 1e6}}}
        again = stepped_near_call["checker"].get_full_mask(far)
    assert "soft" not in masks  # the checker reads no soft value
    assert all(torch.equal(mask, again[kind][key]) for kind, items in masks.items() for key, mask in items.items())


@needs_cuda
def test_the_cost_at_start_weights_leaves_comfort_out(stepped_near_call, monkeypatch):
    from cutamp.optimization.loop import plan_optimization

    plan = make_plan(stepped_near_call)
    p = plan.particles
    with torch.no_grad():
        rollout = plan.rollout(p)  # one rollout, since a second would move the postures
        soft = plan(rollout, p)["soft"]
        assert soft["values"]["comfort"].max() > 1
        monkeypatch.setattr(plan_optimization, "outside", lambda region, arm, local, z, xp: local.new_zeros(len(local)))
        inside = plan(rollout, p)["soft"]
        assert not inside["values"]["comfort"].any()
        want = inside["cost_at_start_weights"]
    torch.testing.assert_close(soft["cost_at_start_weights"], want, rtol=1e-6, atol=1e-4)


@needs_cuda
def test_the_likeness_term_pulls_each_posture_toward_its_reference_and_not_the_feet(stepped_near_call):
    """The loss's likeness term slopes on every pick and place posture, downhill toward its reference, and has no
    slope on the step commands: the feet are placed by the other terms."""
    plan = make_plan(stepped_near_call)
    p = plan.particles
    torch.manual_seed(0)
    names = list(plan.kept_references)
    for name in names:
        p[name] = (p[name].detach() + 0.01 * torch.randn_like(p[name])).requires_grad_()
    u = p["step_commands_0"].requires_grad_()
    term = plan(plan.rollout(p), p)["soft"]["values"]["likeness"]
    *grads, to_feet = torch.autograd.grad(term.sum(), [*(p[name] for name in names), u], allow_unused=True)
    assert to_feet is None or not to_feet.any()
    refs = plan.kept_references
    for name, grad in zip(names, grads):
        offset = p[name].detach().double() - refs[name].posture
        assert ((grad.double() * offset).sum(1) > 0).all()
