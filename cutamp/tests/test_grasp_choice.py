import copy
import math
from types import SimpleNamespace

import pytest
import torch

from cutamp.tests import t2_scene, test_search_loop
from cutamp.tests.conftest import needs_cuda, needs_graspgenx

# The GPU tests at the end share one T2 world (t2_scene); the run_cutamp test before them builds its own, so it runs
# first, before that world is made: two planning worlds at once run a 24 GiB card out of memory.
_t2_world_slot, t2_world = t2_scene._t2_world_slot, t2_scene.t2_world
harness = test_search_loop.harness  # taken by assignment, as test_standing_route takes it


def test_free_placement_projection_matches_the_final_rotated_footprint_and_support_checks():
    from cutamp.optimization.objective.cost_function import CostFunction
    from cutamp.utils.placement import PLACEMENT_SUPPORT_GAP_M, project_supported_placement
    from cutamp.utils.common import action_4dof_to_mat4x4, transform_spheres

    spheres = torch.tensor([[-.13, 0, .02, .05], [.07, 0, .08, .02]])
    bounds = torch.tensor([[.5, -.06, .05], [.9, .06, .1]])
    poses = torch.tensor([[.45, .1, .15, 0.], [.9, .1, .17, math.pi], [.72, .15, .25, math.pi / 2]])
    projected = project_supported_placement(poses, spheres, bounds)
    moved = transform_spheres(spheres, action_4dof_to_mat4x4(projected))
    cost = SimpleNamespace(surface_to_placements={"pad": [("part", "p")]},
                           surface_to_aabb={"pad": bounds[:, :2]}, surface_to_target_z={"pad": .1 + PLACEMENT_SUPPORT_GAP_M},
                           surface_to_sphere_counts={"pad": (2,)}, surface_to_sphere_idx_map={"pad": torch.zeros(2, dtype=torch.long)})
    rollout = {"num_particles": 3, "action_to_pose_ts": {"p": 0}}
    checked = CostFunction.stable_placement_costs(cost, rollout, {"part": moved[:, None]})["values"]
    assert checked["pad_in_xy"][:2].max() < 1e-6
    assert checked["pad_in_xy"][2] > .07  # rotating the long axis onto the narrow side cannot fit
    assert checked["pad_support"].max() < 1e-6
    torch.testing.assert_close(projected[:, 3], poses[:, 3])


def _gated_world(scores, monkeypatch):
    """A stand-in world for ``TAMPWorld.grasp_candidates`` on the CPU: ``len(scores)`` grasps with these scores, the
    hand's sphere drop stubbed to keep every one of them, and no pad sweeps (so no thumb rule)."""
    from cutamp.problem import tamp_world
    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.sampling.grasps import GraspSet

    n = len(scores)
    grasps = GraspSet(torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]).repeat(n, 1), torch.tensor(scores))
    mesh = SimpleNamespace(bounds=torch.zeros(2, 3).numpy())
    world = SimpleNamespace(
        _grasp_candidates={}, _grasp_counts={}, grasps={"k": grasps}, grasp_key=lambda obj, arm: "k",
        hand_spheres=lambda arm: None, get_collision_spheres=lambda obj: None,
        get_object=lambda obj: SimpleNamespace(get_trimesh_mesh=lambda: mesh),
        tool_from_ee={"tool": torch.eye(4)}, tool_frame_for_arm=lambda arm: "tool",
        model=SimpleNamespace(pad_sweeps=None))
    world.grasp_counts = world._grasp_counts
    monkeypatch.setattr(tamp_world, "drop_grasps", lambda *a, **k: torch.ones(n, dtype=torch.bool))
    return world, TAMPWorld


def test_the_gate_keeps_0_7_and_drops_below(monkeypatch):
    world, cls = _gated_world([0.95, 0.7, 0.69, 0.2], monkeypatch)
    got = cls.grasp_candidates(world, "obj", "left")
    assert got.scores.tolist() == [torch.tensor(0.95).item(), torch.tensor(0.7).item()]
    assert world._grasp_counts[("obj", "left")] == (4, 2, 2, 2)


def test_a_pick_whose_grasps_all_fail_the_gate_names_it(monkeypatch):
    import pytest
    from cutamp.sampling.grasps import NoGraspCandidates, pick_pools

    world, cls = _gated_world([0.5, 0.69], monkeypatch)
    world.grasp_candidates = lambda obj, arm: cls.grasp_candidates(world, obj, arm)
    op = SimpleNamespace(operator=SimpleNamespace(metadata=SimpleNamespace(action_type="pick", arm="left")),
                         values=("obj", "g", None))
    with pytest.raises(NoGraspCandidates, match=r"0\.7.*\(2, 0"):
        pick_pools(world, [op])


# ---- The grasp choice: a standing pick's grasps dealt by human posture cost under the robot's cut ------------------

#: The T2's cut (``RobotModel.posture_cut``, 28.3929), to two places: the deal tests' number, as the design gives it.
T2_CUT = 28.39


def _costs(cost, reached):
    from cutamp.sampling.grasp_choice import GraspCosts

    return GraspCosts(torch.tensor(cost, dtype=torch.float64), torch.tensor(reached))


def _one_pick(pool_size):
    """``(groups, world, pools)``: a left-hand pick of "obj" (grasp parameter "g") on a stand-in world on the CPU,
    the object at the unit pose and the pool ``pool_size`` grasps at the unit pose, scored 0.9 down to 0.7."""
    from cutamp.sampling.grasps import GraspSet

    op = SimpleNamespace(operator=SimpleNamespace(metadata=SimpleNamespace(action_type="pick", arm="left")),
                         arg={"obj": "obj", "grasp": "g"}.get)
    world = SimpleNamespace(q_init=torch.zeros(3), movables=[SimpleNamespace(name="obj")],
                            get_object_pose=lambda obj: torch.eye(4), tool_from_ee={"tool": torch.eye(4)},
                            tool_frame_for_arm=lambda arm: "tool")
    pool = GraspSet(torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]).repeat(pool_size, 1), torch.linspace(0.9, 0.7, pool_size))
    return [([], op)], world, {"g": pool}


def test_deal_under_the_cut_by_cost():
    # The grasps reached and under the cut, by cost; the candidates take them in turn.
    from cutamp.sampling.grasp_choice import deal
    from cutamp.sampling.plan import sample_grasps_and_placements

    costs = _costs([3.0, 1.0, math.inf, 50.0, 2.0], [True, True, False, True, True])
    order, record = deal(costs, torch.full((5,), 0.9), T2_CUT)
    assert order.tolist() == [1, 4, 0]
    assert record == {"reached": 4, "under_cut": 3, "cut_exceeded": False, "dealt": 3, "cut_lifted": False}
    groups, world, pools = _one_pick(5)
    values = sample_grasps_and_placements(groups, world, pools, 5, orders={"g": order})[0]
    assert values["g_idx"].tolist() == [1, 4, 0, 1, 4]


def test_deal_with_none_under_the_cut_takes_the_cheapest():
    # Every reached grasp costs more than the cut: every candidate takes the cheapest, and the record says so.
    from cutamp.sampling.grasp_choice import deal

    order, record = deal(_costs([40.0, 30.0], [True, True]), torch.tensor([0.9, 0.8]), T2_CUT)
    assert order.tolist() == [1]
    assert record == {"reached": 2, "under_cut": 0, "cut_exceeded": True, "dealt": 1, "cut_lifted": False}


def test_deal_with_none_reached_keeps_score_order():
    # No grasp reached: there is no posture to cost, so the costs (here in the other order) are not read and the
    # candidates take today's score order.
    from cutamp.sampling.grasp_choice import deal

    for lifted in (False, True):
        order, record = deal(_costs([1.0, 2.0, 3.0], [False, False, False]), torch.tensor([0.8, 0.9, 0.75]), T2_CUT,
                             lifted=lifted)
        assert order.tolist() == [1, 0, 2]
        assert record == {"reached": 0, "under_cut": 0, "cut_exceeded": False, "dealt": 3, "cut_lifted": False}


# ---- The cut lifted last (the user's ruling, 2026-11-30): natural grasp, then step, then awkward grasp ---------------

def test_deal_lifted_takes_the_grasps_the_cut_left_out():
    # Lifted, a pick deals exactly the reached grasps the cut left out, cheapest first; the first pass is unchanged.
    from cutamp.sampling.grasp_choice import deal

    costs, scores = _costs([3.0, 1.0, math.inf, 50.0, 2.0], [True, True, False, True, True]), torch.full((5,), 0.9)
    order, record = deal(costs, scores, T2_CUT, lifted=True)
    assert order.tolist() == [3] and record["cut_lifted"] and record["dealt"] == 1
    order, record = deal(costs, scores, T2_CUT)
    assert order.tolist() == [1, 4, 0] and record["dealt"] == 3 and not record["cut_lifted"]


def test_deal_lifted_after_the_cheapest_alone():
    # None under the cut: the first pass deals the cheapest reached alone; lifted, the others.
    from cutamp.sampling.grasp_choice import deal

    costs, scores = _costs([40.0, 30.0], [True, True]), torch.tensor([0.9, 0.8])
    order, record = deal(costs, scores, T2_CUT)
    assert order.tolist() == [1] and record["cut_exceeded"] and record["dealt"] == 1
    order, record = deal(costs, scores, T2_CUT, lifted=True)
    assert order.tolist() == [0] and record["cut_lifted"]


def test_deal_lifted_with_nothing_left_out_is_the_first_pass():
    # Every reached grasp was dealt already: lifted, the pick deals as in the first pass, and the record says the cut
    # was not lifted.
    from cutamp.sampling.grasp_choice import deal

    costs, scores = _costs([3.0, 1.0], [True, True]), torch.tensor([0.9, 0.8])
    order, record = deal(costs, scores, T2_CUT, lifted=True)
    assert order.tolist() == [1, 0] and not record["cut_lifted"]
    assert (order.tolist(), record) == (lambda o, r: (o.tolist(), r))(*deal(costs, scores, T2_CUT))


# ---- Picks after steps: costed per stance, on each candidate's turn path ------------------------------------------

#: Standing soles (x, y, yaw) for the CPU tests: 0.2 m apart, facing x.
SOLES = torch.tensor([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]], dtype=torch.float64)


def test_path_stances_without_steps_are_the_standing_soles():
    from cutamp.sampling.steps import path_stances

    ends = path_stances(torch.empty(3, 0, 3, dtype=torch.float64), ("", ""), SOLES)
    assert len(ends) == 2 and all(torch.equal(end, SOLES.expand(3, 2, 3)) for end in ends)


def test_path_stances_follow_the_legal_step():
    # One left step 0.25 m forward in the second of three gaps: the first gap ends on the standing soles, the second
    # and third on the pair the draw's own step lands.
    from cutamp.sampling.steps import _legal_step, path_stances

    cmd = torch.tensor([[0.25, 0.0, 0.0]], dtype=torch.float64)
    ends = path_stances(cmd[None], ("", "L", ""), SOLES)
    landed = _legal_step(SOLES[None], 0, cmd)[1][0]
    assert torch.equal(ends[0][0], SOLES) and torch.equal(ends[1][0], landed) and torch.equal(ends[2][0], landed)
    assert not torch.equal(landed, SOLES)


def test_the_cost_key_holds_the_tolerances():
    # ``reached`` is judged by the tolerances, so costs made under one pair of them are not served under another.
    from cutamp.sampling.grasp_choice import cost_key

    tol = _tol()
    assert cost_key("obj", "left", SOLES, tol) != cost_key("obj", "left", SOLES, tol._replace(pos=tol.pos / 2))
    assert cost_key("obj", "left", SOLES, tol) != cost_key("obj", "left", SOLES, tol._replace(rot=tol.rot / 2))


def test_keyed_deal_takes_each_keys_order_at_the_candidates_rank():
    # Three keys: all reached under the cut (order 1, 2, 0), none reached (score order 1, 0, 2), and none under the
    # cut (the cheapest reached, 1, alone). Each candidate takes its key's order at its rank among that key's
    # candidates. The record sums the keys; its ``dealt`` counts the reached grasps dealt, so the key none reached
    # (whose three grasps are dealt by score) does not hide the grasp the third key left out: reached > dealt holds.
    from cutamp.sampling.grasp_choice import deal_by_key

    costs = [_costs([3.0, 1.0, 2.0], [True, True, True]), _costs([1.0, 2.0, 3.0], [False, False, False]),
             _costs([40.0, 30.0, 1.0], [True, True, False])]
    of, scores = torch.tensor([0, 1, 0, 2, 0, 2]), torch.tensor([0.8, 0.9, 0.75])
    choice, record = deal_by_key(costs, of, scores, T2_CUT)
    assert choice.tolist() == [1, 1, 2, 1, 0, 1]
    assert record == {"keys": 3, "unreached": 1, "reached": 5, "under_cut": 3, "cut_exceeded": 1, "dealt": 4,
                      "cut_lifted": 0}
    assert record["reached"] > record["dealt"]  # the planner holds this plan for the lifted try
    # Lifted, each key as deal(lifted=True) deals it: the first key has nothing left out, the third its grasp 0.
    choice, record = deal_by_key(costs, of, scores, T2_CUT, lifted=True)
    assert choice.tolist() == [1, 1, 2, 0, 0, 0] and record["cut_lifted"] == 1


def test_the_batched_costings_rows_are_pinned_to_their_stance_and_grasp(monkeypatch):
    # keyed_costs solves the keys not yet costed in one cost_grasps call: each grasp against each key's start posture
    # and stance, then reads the rows back by key. The stand-in's cost of a row is built from that row's own start
    # posture (hundreds), stance (tens) and grasp (units), so a row read back under the wrong key or grasp is caught.
    # Key "b" is already costed: only "a" and "c" are solved, and "b" is served from the world as it was.
    from cutamp.sampling import grasp_choice
    from cutamp.sampling.grasp_choice import GraspCosts, keyed_costs

    def stand_in(world, obj_pose, arm, grasps, q0, stance, tol):
        assert obj_pose.shape == (len(grasps), 4, 4) and len(q0) == len(stance) == len(grasps)
        cost = 100 * q0[:, 0] + 10 * stance[:, 0, 0] + grasps[:, 0]
        return GraspCosts(cost.to(torch.float64), cost > 0)

    monkeypatch.setattr(grasp_choice, "cost_grasps", stand_in)
    kept = _costs([-1.0, -1.0, -1.0, -1.0], [False] * 4)
    world = SimpleNamespace(_grasp_costs={"b": kept})
    grasps = torch.tensor([[float(j + 1), 0, 0, 0, 0, 0, 1] for j in range(4)])
    q0 = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    stances = torch.zeros(3, 2, 3)
    stances[:, 0, 0] = torch.tensor([4.0, 5.0, 6.0])
    costs = keyed_costs(world, "left", grasps, ["a", "b", "c"], torch.eye(4), q0, stances, _tol())
    assert costs[0].cost.tolist() == [141.0, 142.0, 143.0, 144.0] and costs[0].reached.all()
    assert costs[1] is kept
    assert costs[2].cost.tolist() == [361.0, 362.0, 363.0, 364.0] and costs[2].reached.all()
    assert world._grasp_costs["a"] is costs[0] and world._grasp_costs["c"] is costs[2]


_HELD ={"block:left": {"reached": 3, "dealt": 1}}
"""A grasp choice record with reached grasps the first pass did not deal: what makes a plan with no row held."""

_NOT_HELD = [{"adam": {"grasp_choice": {"block:left": {"reached": 3, "dealt": 3},
                                        "block:right": {"reached": 0, "dealt": 5}}}},
             {}, {"adam": {"grasp_choice": {}}}]
"""Diagnostics of plans that are not held: every reached grasp dealt (or none reached, so every grasp dealt by score),
no Adam diagnostics, and no costed pick."""


@pytest.mark.parametrize("case", ["none_accepted", "one_accepted", "deadline_passed", "none_held"])
def test_the_lifted_pass_comes_after_the_search_and_only_without_a_plan(harness, monkeypatch, case):
    # The planner's loop on the search harness (test_search_loop), three plans of its search (the first standing, the
    # rest with steps), each optimized by a stand-in whose plans have held grasps. With no plan accepted, the plans
    # are tried again, in the same order, with the cut lifted, after every plan the search gave; the run ends without
    # a plan when those fail too, its attempts showing both tries. With a plan accepted, or the deadline passed, no
    # plan is tried again. With no plan held (none_held: each plan dealt every reached grasp, or has no record), no
    # plan is tried again either.
    import cutamp.algorithm as alg
    from cutamp.optimization.loop.plan_result import PlanResult, PlanRow
    from cutamp.tests.conftest import first_schedules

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

    monkeypatch.setattr(alg, "_load_predictor", lambda config: object())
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


@needs_cuda
@needs_graspgenx
def test_with_a_cut_of_zero_every_candidate_takes_the_cheapest(tmp_path, monkeypatch):
    # The T2's left-hand pick of block3, standing (test_t2_planning's pick-only run, its settings), on a model whose
    # cut is 0 (replaced as test_t2_balance's test_a_replaced_models_weights_are_used replaces the weights): no grasp
    # is under it, so every candidate holds the cheapest grasp reached, and the plan's metrics say the cut was
    # exceeded. The grasps are made at the planner's default particle count (128), as t2_scene makes them: at 16 the
    # hand reaches one grasp of two, and the cheapest of one would hold whatever the deal did.
    import dataclasses

    import cutamp.algorithm as alg
    from cutamp.config import TAMPConfiguration
    from cutamp.optimization.loop import plan_optimization
    from cutamp.optimization.objective.judging import ConstraintChecker, CostReducer
    from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
    from cutamp.task_planning import landing_options
    from cutamp.tests.conftest import first_schedules
    from cutamp.tests.test_t2_planning import _left_pick

    load, make = alg.load_model, alg.grasp_sets
    monkeypatch.setattr(alg, "load_model", lambda robot: dataclasses.replace(load(robot), posture_cut=0.0))
    monkeypatch.setattr(alg, "grasp_sets", lambda objs, device, **kw: make(objs, device, **{**kw, "max_grasps": 128}))
    sampled, sample = [], plan_optimization.sample_plan

    def spy(proposal, world, n, **kw):
        sampled.append((proposal, world, sample(proposal, world, n, **kw)))
        return sampled[-1][-1]

    monkeypatch.setattr(plan_optimization, "sample_plan", spy)
    monkeypatch.setattr(alg, "_load_predictor", t2_scene._boom)
    monkeypatch.setattr(landing_options, "load_landing_options", t2_scene._boom)
    first_schedules(monkeypatch, 1)
    env = _left_pick(t2_scene.t2_blocks_env())
    cfg = TAMPConfiguration(robot="t2", curobo_plan=False, num_particles=16, num_opt_steps=20,
                            enable_visualizer=False, cuda_graphs=False, experiment_root=str(tmp_path))
    torch.manual_seed(1)
    _, n, metrics = alg.run_cutamp(env, cfg, CostReducer(default_constraint_to_mult),
                                   ConstraintChecker(default_constraint_to_tol), experiment_id="t2-cut-zero")
    (proposal, world, plan), = sampled
    assert world.model.posture_cut == 0.0
    (pick,) = [op for op in proposal.skeleton if op.operator.metadata.action_type == "pick"]
    (costs,) = world._grasp_costs.values()
    cheapest = torch.where(costs.reached, costs.cost, math.inf).argmin()
    print(f"block3, left hand: cost {costs.cost.tolist()}, reached {costs.reached.tolist()}, cheapest {int(cheapest)}")
    assert costs.reached.sum() > 1 and (plan.values[pick.arg("grasp") + "_idx"] == cheapest).all()
    assert n > 0
    record = metrics["grasp_choice"]["block3:left"]
    assert record["cut_exceeded"] and record["under_cut"] == 0 and record["reached"] >= 1


def _left_pick_t1():
    """blocks_t1 at its own height (real_world's scene) with its goal narrowed to the left hand holding block3."""
    import os

    from cutamp.domain.t1_domain import all_t1_fluents
    from cutamp.problem.utils import get_env_dir, load_env

    env = load_env(os.path.join(get_env_dir(), "blocks_t1.yml"))
    env.goal_state = frozenset([next(f for f in all_t1_fluents if f.name == "LeftHolding").ground("block3")])
    return env


@needs_cuda
@needs_graspgenx
def test_the_planner_lifts_the_cut_only_after_its_plans_are_out(tmp_path, monkeypatch):
    # test_standing_route's T1 pick through the planner: the T1 marked unable to step (as t2_scene.no_step_world marks
    # it), so its search offers plans without steps only, and of those the first only (first_schedules, as the
    # pick-only tests bound theirs): the pick of block3 with the left hand alone. (Its later plans move block2 first,
    # and the fourth plans with the cut.) real_world's scene, its grasps made at 128 as real_world's are, 64
    # particles, seed 0. Only grasp 3 (13.53) is under the T1's cut (13.75), and its approach has no motion, so the
    # plan fails with the cut; the search has no other plan, and the same plan with the cut lifted (the reached grasps
    # the cut left out, 5, 2, 4, 0) plans. Three rows' motions a try (a test setting, as test_search_loop's): each
    # failed motion check of grasp 3 takes about 6 s.
    # With one plan and three motion tries this proves the name for a one-plan search only: that the lifted tries come
    # after every plan of a search of several is proven by the CPU loop test above
    # (test_the_lifted_pass_comes_after_the_search_and_only_without_a_plan).
    import dataclasses

    import cutamp.algorithm as alg
    from cutamp.config import TAMPConfiguration
    from cutamp.optimization.objective.judging import ConstraintChecker, CostReducer
    from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
    from cutamp.task_planning import landing_options
    from cutamp.tests.conftest import first_schedules

    load, make = alg.load_model, alg.grasp_sets
    first_schedules(monkeypatch, 1)
    monkeypatch.setattr(alg, "load_model", lambda robot: dataclasses.replace(load(robot), can_step=False))
    monkeypatch.setattr(alg, "grasp_sets", lambda objs, device, **kw: make(objs, device, **{**kw, "max_grasps": 128}))
    monkeypatch.setattr(alg, "_load_predictor", t2_scene._boom)
    monkeypatch.setattr(landing_options, "load_landing_options", t2_scene._boom)
    cfg = TAMPConfiguration(curobo_plan=True, num_particles=64, motion_plan_max_retries=3, enable_visualizer=False,
                            experiment_root=str(tmp_path))
    torch.manual_seed(0)
    motion, n, metrics = alg.run_cutamp(_left_pick_t1(), cfg, CostReducer(default_constraint_to_mult),
                                        ConstraintChecker(default_constraint_to_tol), experiment_id="t1-lifted")
    attempts = metrics["step_attempts"]
    print([(a["cut_lifted"], a["accepted_rows"], a["diagnostics"]["adam"]["grasp_choice"]) for a in attempts])
    lifted = [a["cut_lifted"] for a in attempts]
    assert lifted == sorted(lifted)  # no lifted try before a try with the cut
    first, last = attempts[0], attempts[-1]
    assert [a["skeleton"] for a in attempts].count(first["skeleton"]) == 2 and last["skeleton"] == first["skeleton"]
    assert not first["cut_lifted"] and first["accepted_rows"] == 0
    assert last["cut_lifted"] and last["accepted_rows"] > 0
    assert motion is not None and n > 0 and metrics["grasp_choice"]["block3:left"]["cut_lifted"]


@needs_cuda
@needs_graspgenx
def test_no_plan_is_lifted_when_one_was_accepted(tmp_path, monkeypatch):
    # The T2's left-hand pick of block3 with the motion check (test_t2_planning's pick-only run, its settings) plans
    # on its first plan: no plan is tried with the cut lifted.
    import cutamp.algorithm as alg
    from cutamp.config import TAMPConfiguration
    from cutamp.optimization.objective.judging import ConstraintChecker, CostReducer
    from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
    from cutamp.task_planning import landing_options
    from cutamp.tests.conftest import first_schedules
    from cutamp.tests.test_t2_planning import _left_pick

    monkeypatch.setattr(alg, "_load_predictor", t2_scene._boom)
    monkeypatch.setattr(landing_options, "load_landing_options", t2_scene._boom)
    first_schedules(monkeypatch, 1)
    cfg = TAMPConfiguration(robot="t2", curobo_plan=True, num_particles=16, num_opt_steps=20,
                            enable_visualizer=False, cuda_graphs=False, experiment_root=str(tmp_path))
    torch.manual_seed(1)
    env = _left_pick(t2_scene.t2_blocks_env())
    motion, n, metrics = alg.run_cutamp(env, cfg, CostReducer(default_constraint_to_mult),
                                        ConstraintChecker(default_constraint_to_tol), experiment_id="t2-not-lifted")
    assert motion is not None and n > 0
    assert metrics["step_attempts"] and not any(a["cut_lifted"] for a in metrics["step_attempts"])
    assert not metrics["grasp_choice"]["block3:left"]["cut_lifted"]


@needs_cuda
@needs_graspgenx
def test_t1_stepped_pick_is_costed_on_its_turn_paths_stance(tmp_path, monkeypatch):
    # two_steps_floor_transfer's first plan (the left hand picks the part after a left and a right step) at 16
    # candidates and the scene's demo seed: what the planner hands the stepped route (captured as test_plan_
    # optimization's stepped_call captures it), then its starting values as start_optimization makes them. The pick
    # after the steps is costed on each candidate's turn path's stance: path i % m of the search's own set, replayed
    # from the standing soles. Each candidate holds its stance's order at its rank among the candidates of that
    # stance: where a grasp is reached, one under the cut, or the cheapest reached where none is under it
    # (cut_exceeded); where none is, the score order (deal's rule). The draw records the seconds of the grasp choice.
    # The grasps are made at the planner's default particle count (128), as the demo run makes them: at 16, one grasp
    # of the part passes the hand checks, and a choice of one grasp would hold whatever the deal did.
    import cutamp.algorithm as alg
    from cutamp.config import TAMPConfiguration
    from cutamp.optimization.loop import plan_optimization
    from cutamp.optimization.loop.plan_result import PlanResult
    from cutamp.optimization.objective.judging import ConstraintChecker, CostReducer, IKTol
    from cutamp.problem.utils import load_env, resolve_env_path
    from cutamp.sampling.grasp_choice import cost_keys, deal
    from cutamp.sampling.plan import reaching_set
    from cutamp.sampling.steps import path_stances
    from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
    from cutamp.stepping.stance import planar
    from cutamp.stepping.step_validation import foot_half_extents
    from cutamp.tests.conftest import first_schedules
    from cutamp.utils.plan_structure import action_groups, foot_orders

    got, sampled, sample = {}, [], plan_optimization.sample_plan

    def capture(proposal, world, config, reducer, checker, **kw):
        got.update(proposal=proposal, world=world, config=config, reducer=reducer, checker=checker, **kw)
        return PlanResult([], None, "unresolved", "captured")

    def spy(proposal, world, n, **kw):
        sampled.append(sample(proposal, world, n, **kw))
        return sampled[-1]

    make = alg.grasp_sets
    monkeypatch.setattr(alg, "grasp_sets", lambda objs, device, **kw: make(objs, device, **{**kw, "max_grasps": 128}))
    monkeypatch.setattr(alg, "_refine_step_schedule", capture)
    monkeypatch.setattr(plan_optimization, "sample_plan", spy)
    first_schedules(monkeypatch, 1)
    env = load_env(resolve_env_path("two_steps_floor_transfer"))
    cfg = TAMPConfiguration(enable_visualizer=False, curobo_plan=False, experiment_root=str(tmp_path), num_particles=16)
    torch.manual_seed(env.demo_seed)
    alg.run_cutamp(env, cfg, CostReducer(default_constraint_to_mult.copy()),
                   ConstraintChecker(default_constraint_to_tol.copy()), experiment_id="t1-stepped-choice")
    proposal, world = got["proposal"], got["world"]
    torch.manual_seed(0)
    plan_optimization.start_optimization(proposal, world, got["config"], got["predictor"], got["inputs"],
                                         got["checker"], reducer=got["reducer"])
    (plan,) = sampled
    groups, n = action_groups(proposal.skeleton), 16
    (j, op), = [(j, op) for j, (_, op) in enumerate(groups) if op.operator.metadata.action_type == "pick"]
    assert proposal.orders[0] == "LR" and groups[j][0]  # the pick comes after the steps
    obj, arm, grasp = op.arg("obj"), op.operator.metadata.arm, op.arg("grasp")
    record, cut = plan.grasp_choice[f"{obj}:{arm}"], world.model.posture_cut
    stance_set = reaching_set(proposal, world, torch.tensor(foot_half_extents(world.model), dtype=torch.float64))
    paths = stance_set.paths[:n]
    ends = path_stances(paths, foot_orders(proposal.orders), planar(world.stance_soles))
    assert torch.equal(ends[-1], stance_set.pairs[:n])  # the replay ends on the set's own pairs
    stances = ends[j][torch.arange(n) % len(paths)]
    keys, of = cost_keys(obj, arm, stances, IKTol.from_checker(got["checker"]))
    scores, dealt = plan.pools[grasp].scores.cpu(), plan.values[grasp + "_idx"].cpu()
    print(f"{obj}:{arm} {record}; draw {plan.draw}")
    assert record["keys"] == len(keys) and plan.draw["grasp_choice_seconds"] >= record["seconds"] > 0
    assert 0 <= plan.draw["turn_kept"] <= n and record["hand_checks"] == len(scores) > 1
    for k, key in enumerate(keys):
        costs = world._grasp_costs[key]  # made by sample_plan on this candidate's turn stance (a KeyError if not)
        order, by_key = deal(costs, scores, cut)
        took = dealt[of == k]
        print(f"key {k}: candidates {len(took)}, took {took.tolist()}, {by_key}, "
              f"cost {[round(c, 2) for c in costs.cost.tolist()]}, reached {costs.reached.int().tolist()}")
        assert torch.equal(took, order[torch.arange(len(took)) % len(order)])  # its key's order, at its rank
        if by_key["reached"]:
            assert costs.reached[took].all() and ((costs.cost[took] <= cut).all() or by_key["cut_exceeded"])
    assert record["unreached"] < record["keys"]  # some stance reaches a grasp: the check above is not empty


def _fresh(world):
    """A shallow copy of ``world`` with no grasp costs made yet."""
    fresh = copy.copy(world)
    fresh._grasp_costs = {}
    return fresh


def _blocks_proposal(world):
    """blocks_t1's plan without steps through ``BLOCKS_T1_ACTIONS`` (the left hand's pick of block3, the right's of
    block2, then their places), as the plan search hands it on, and its picks."""
    from cutamp.task_planning.plan_search import RankedPlan
    from cutamp.tests.conftest import BLOCKS_T1_ACTIONS, skeleton_through

    skeleton = skeleton_through(world.initial_state, world.goal_state, *BLOCKS_T1_ACTIONS)
    picks = [op for op in skeleton if op.operator.metadata.action_type == "pick"]
    return RankedPlan(skeleton, ("none",) * len(BLOCKS_T1_ACTIONS), 0.0), picks


def _tol():
    from cutamp.optimization.objective.judging import ConstraintChecker, IKTol
    from cutamp.scripts.utils import default_constraint_to_tol

    return IKTol.from_checker(ConstraintChecker(default_constraint_to_tol))


def _sample(proposal, world, tol, n=16):
    """``sample_plan`` on ``proposal`` for ``n`` candidates, as ``start_optimization`` calls it (no steps, so nothing
    settles)."""
    from cutamp.sampling.plan import sample_plan
    from cutamp.stepping.landing_predictor import prediction_precision

    with torch.no_grad(), prediction_precision():
        return sample_plan(proposal, world, n, settle=lambda *a: None, tol=tol)


@needs_cuda
@needs_graspgenx
def test_t2_picks_deal_only_grasps_under_the_cut(t2_world):
    # The T2 on blocks_t1 at 0.75 m: both picks are made standing, so both are costed, and every candidate holds a
    # grasp the hand reaches whose pick posture costs no more than the T2's cut.
    from cutamp.sampling.grasp_choice import standing_costs
    from cutamp.stepping.landing_predictor import prediction_precision

    world = _fresh(t2_world)
    (proposal, picks), tol = _blocks_proposal(world), _tol()
    sampled = _sample(proposal, world, tol)
    cut = world.model.posture_cut
    assert sorted(sampled.grasp_choice) == sorted(f"{op.arg('obj')}:{op.operator.metadata.arm}" for op in picks)
    for op in picks:
        obj, arm, grasp = op.arg("obj"), op.operator.metadata.arm, op.arg("grasp")
        with torch.no_grad(), prediction_precision():
            costs = standing_costs(world, obj, arm, sampled.pools[grasp].grasps, tol)  # sample_plan's: no new solve
        dealt, record = sampled.values[grasp + "_idx"], sampled.grasp_choice[f"{obj}:{arm}"]
        print(f"{obj}:{arm} {record}: cost {[round(c, 2) for c in costs.cost.tolist()]}, "
              f"reached {costs.reached.int().tolist()}, dealt {dealt.tolist()}")
        assert costs.reached[dealt].all() and (costs.cost[dealt] <= cut).all()
        assert (record["given"] >= record["gate"] >= record["hand_checks"] >= record["reached"] >= record["under_cut"]
                >= 1)
        assert not record["cut_exceeded"] and record["hand_checks"] == len(sampled.pools[grasp].grasps)


@needs_cuda
@needs_graspgenx
def test_grasp_costs_are_solved_once_per_world(t2_world, monkeypatch):
    # Two plans on one world: each standing pick's grasps are solved once, by the first, and the second deals the same.
    from cutamp.sampling import grasp_choice

    world = _fresh(t2_world)
    (proposal, picks), tol = _blocks_proposal(world), _tol()
    solved, settle = [], grasp_choice.settled_posture

    def spy(world, q, *args, **kwargs):
        solved.append(len(q))
        return settle(world, q, *args, **kwargs)

    monkeypatch.setattr(grasp_choice, "settled_posture", spy)
    first, second = (_sample(proposal, world, tol) for _ in range(2))
    assert solved == [len(first.pools[op.arg("grasp")].grasps) for op in picks]
    for op in picks:
        name = op.arg("grasp") + "_idx"
        assert torch.equal(first.values[name], second.values[name])
