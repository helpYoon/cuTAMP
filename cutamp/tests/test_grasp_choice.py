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
    hand's sphere drop stubbed to keep every one of them, an empty scene, and no pad sweeps (so no thumb rule)."""
    from cutamp.problem import tamp_world
    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.sampling.grasps import GraspSet

    n = len(scores)
    grasps = GraspSet(torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]).repeat(n, 1), torch.tensor(scores))
    mesh = SimpleNamespace(bounds=torch.zeros(2, 3).numpy())
    world = SimpleNamespace(
        _grasp_candidates={}, _grasp_counts={}, grasps={"k": grasps}, grasp_key=lambda obj, arm: "k",
        hand_spheres=lambda arm: torch.tensor([[0.0, 0, 0, 0.01]]), get_collision_spheres=lambda obj: None,
        get_object=lambda obj: SimpleNamespace(get_trimesh_mesh=lambda: mesh),
        get_object_pose=lambda obj: torch.eye(4), collision_fn=lambda spheres: spheres.new_zeros(spheres.shape[:2]),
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


def test_a_grasp_whose_hand_touches_the_scene_is_dropped(monkeypatch):
    # Grasps at object x = 0, 1, 2, 3; the object yawed 90 degrees at world (10, 0, 0), so they sit at world y = 0 to
    # 3; the tool 0.5 m along the grasp's z. A made-up box at world (10, 1, 0.5) meets grasp 1's hand alone.
    from cutamp.sampling.grasps import GraspSet

    world, cls = _gated_world([0.9, 0.9, 0.9, 0.5], monkeypatch)
    grasps = torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]).repeat(4, 1)
    grasps[:, 0] = torch.arange(4.0)
    world.grasps = {"k": GraspSet(grasps, world.grasps["k"].scores)}
    pose, tool = torch.eye(4), torch.eye(4)
    pose[:3, :3] = torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    pose[0, 3], tool[2, 3] = 10.0, 0.5
    world.get_object_pose, world.tool_from_ee = lambda obj: pose, {"tool": tool}
    world.hand_spheres = lambda arm: torch.tensor([[0.0, 0, 0, 0.1]])
    seen = []

    def box(spheres):  # [K, 1, S, 4] -> [K, 1]: the summed depth into the box of half-size 0.2 at (10, 1, 0.5)
        seen.append((tuple(spheres.shape), spheres.dtype))
        gap = (spheres[..., :3] - torch.tensor([10.0, 1, 0.5])).abs().max(-1).values - 0.2
        return torch.relu(spheres[..., 3] - gap).sum(-1)

    world.collision_fn = box
    got = cls.grasp_candidates(world, "obj", "left")
    assert got.grasps[:, 0].tolist() == [0.0, 2.0]
    assert world._grasp_counts[("obj", "left")] == (4, 3, 2, 2)  # given, over the gate, by the spheres, kept
    assert seen == [((4, 1, 1, 4), torch.float32)]  # one call for every grasp, in cuRobo's float32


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

#: The deal tests' cut, a test setting: the T2's own (``RobotModel.posture_cut``) when the design was written.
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


def test_deal_with_none_under_the_cut_takes_every_reached_grasp():
    # Every reached grasp costs more than the cut: the candidates share all of them, cheapest first, and the record
    # says so. Nothing is left out, so a try with the cut lifted deals the same.
    from cutamp.sampling.grasp_choice import deal

    costs, scores = _costs([40.0, 30.0, 35.0, math.inf], [True, True, True, False]), torch.full((4,), 0.9)
    for lifted in (False, True):
        order, record = deal(costs, scores, T2_CUT, lifted=lifted)
        assert order.tolist() == [1, 2, 0]
        assert record == {"reached": 3, "under_cut": 0, "cut_exceeded": True, "dealt": 3, "cut_lifted": False}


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


def test_deal_lifted_with_nothing_left_out_is_the_first_pass():
    # Every reached grasp was dealt already: lifted, the pick deals as in the first pass, and the record says the cut
    # was not lifted.
    from cutamp.sampling.grasp_choice import deal

    costs, scores = _costs([3.0, 1.0], [True, True]), torch.tensor([0.9, 0.8])
    order, record = deal(costs, scores, T2_CUT, lifted=True)
    assert order.tolist() == [1, 0] and not record["cut_lifted"]
    assert (order.tolist(), record) == (lambda o, r: (o.tolist(), r))(*deal(costs, scores, T2_CUT))


# ---- The standing cost cache's key ------------------------------------------------------------------------------

#: Standing soles (x, y, yaw) for the CPU tests: 0.2 m apart, facing x.
SOLES = torch.tensor([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]], dtype=torch.float64)


def test_the_cost_key_holds_the_tolerances():
    # ``reached`` is judged by the tolerances, so costs made under one pair of them are not served under another.
    from cutamp.sampling.grasp_choice import cost_key

    tol, w = _tol(), (1.0, 2.0)
    assert cost_key("obj", "left", SOLES, tol, w) != cost_key("obj", "left", SOLES, tol._replace(pos=tol.pos / 2), w)
    assert cost_key("obj", "left", SOLES, tol, w) != cost_key("obj", "left", SOLES, tol._replace(rot=tol.rot / 2), w)


def test_a_world_copied_with_another_model_is_not_served_the_first_models_costs(monkeypatch):
    # A shallow copy of a world shares its cost cache (as fit_posture_weights.with_model's copies do); on a model of
    # other posture weights its standing pick is costed again, not served the first model's costs. The same model is
    # served from the cache.
    from cutamp.sampling import grasp_choice

    solved = []

    def stand_in(world, picks, q0, stance, tol):
        solved.append(world.model.posture_weights)
        return [_costs([float(len(solved))], [True])]

    monkeypatch.setattr(grasp_choice, "cost_grasps", stand_in)
    soles = torch.eye(4).repeat(2, 1, 1)
    soles[:, 1, 3] = torch.tensor([0.1, -0.1])
    world = SimpleNamespace(_grasp_costs={}, stance_soles=soles, q_init=torch.zeros(3),
                            get_object_pose=lambda obj: torch.eye(4), model=SimpleNamespace(posture_weights=(1.0, 2.0)))
    grasps, tol = torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]), _tol()
    picks = [("obj", "left", grasps)]
    first, = grasp_choice.standing_costs(world, picks, tol)
    other = copy.copy(world)
    other.model = SimpleNamespace(posture_weights=(1.0, 3.0))
    again, = grasp_choice.standing_costs(other, picks, tol)
    assert solved == [(1.0, 2.0), (1.0, 3.0)] and first.cost.tolist() == [1.0] and again.cost.tolist() == [2.0]
    assert grasp_choice.standing_costs(world, picks, tol)[0] is first


_HELD = {"block:left": {"reached": 3, "dealt": 1}}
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


@needs_cuda
@needs_graspgenx
def test_with_a_cut_of_zero_the_candidates_share_the_reached_grasps(tmp_path, monkeypatch):
    # The T2's left-hand pick of block3 (test_t2_planning's pick-only run, its settings), on a model whose
    # cut is 0 (replaced as test_t2_balance's test_a_replaced_models_weights_are_used replaces the weights): no grasp
    # is under it, so the candidates take the reached grasps in turn, cheapest first, and the plan's metrics say the
    # cut was exceeded. The grasps are made at 128, as t2_scene makes them.
    import dataclasses

    import cutamp.algorithm as alg
    from cutamp.config import TAMPConfiguration
    from cutamp.optimization.loop import plan_optimization
    from cutamp.optimization.objective.judging import ConstraintChecker, CostReducer
    from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
    from cutamp.tests.conftest import first_schedules, only_schedule
    from cutamp.tests.test_t2_planning import _left_pick

    load, make = alg.load_model, alg.grasp_sets
    monkeypatch.setattr(alg, "load_model", lambda robot: dataclasses.replace(load(robot), posture_cut=0.0))
    only_schedule(monkeypatch, ("none",), "left")  # the standing pick: the search's first plan steps up to the table
    monkeypatch.setattr(alg, "grasp_sets", lambda objs, device, **kw: make(objs, device, **{**kw, "max_grasps": 128}))
    sampled, sample = [], plan_optimization.sample_plan

    def spy(proposal, world, n, **kw):
        sampled.append((proposal, world, sample(proposal, world, n, **kw)))
        return sampled[-1][-1]

    monkeypatch.setattr(plan_optimization, "sample_plan", spy)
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
    by_cost = [i for i in costs.cost.argsort(stable=True).tolist() if costs.reached[i]]
    print(f"block3, left hand: cost {costs.cost.tolist()}, reached {costs.reached.tolist()}")
    assert len(by_cost) > 1
    assert plan.values[pick.arg("grasp") + "_idx"].tolist() == [by_cost[i % len(by_cost)] for i in range(16)]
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
@pytest.mark.slow
def test_the_planner_lifts_the_cut_only_after_its_plans_are_out(tmp_path, monkeypatch):
    # test_standing_route's T1 pick through the planner: the T1 marked unable to step (as t2_scene.no_step_world marks
    # it), so its search offers plans without steps only, and of those the first only (first_schedules, as the
    # pick-only tests bound theirs): the pick of block3 with the left hand alone. (Its later plans move block2 first,
    # and the fourth plans with the cut.) real_world's scene, its grasps made at 128 as real_world's are, 64
    # particles, seed 0. The cut is set to 13.0, a test setting (the T1's own is 19.55 since 2026-12-02, under which
    # this plans at once): only grasp 2 (12.48) is under it, and its approach is given no motion, so the plan fails
    # with the cut; the search has no other plan, and the same plan with the cut lifted (the reached grasps the cut
    # left out, 3, 5, 4) plans. Until the IK's lean-back limit (2026-12-04) the setting was 13.75 with grasp 3 (13.53)
    # alone under it: with the limit grasp 2 settles cheaper (14.89 to 12.48) and grasp 0 (20.42) is not reached.
    # The missing motion is a test setting since 2026-12-03: until then grasp 3's pre and
    # post postures were solved with the IK's collision row off and ended in contact, so cuRobo found no motion; with
    # the row on they are clear and it plans. The approach of the grasp dealt first (the one under the cut) is
    # made to raise here instead. Three rows' motions a try (a test setting, as test_search_loop's).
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

    from cutamp.motion.step_preview import PredictedSteppedMotion

    load, make, approach = alg.load_model, alg.grasp_sets, PredictedSteppedMotion.approach
    under_cut = []  # the grasp of the first approach asked for: the with-cut try's, dealt to every row

    def no_motion_under_the_cut(self, op, particle, ik_tol):
        grasp = particle[op.arg("grasp")]
        if not under_cut:
            under_cut.append(grasp.clone())
        if torch.equal(grasp, under_cut[0]):
            raise ValueError("a test setting: the grasp under the cut has no motion")
        return approach(self, op, particle, ik_tol)

    monkeypatch.setattr(PredictedSteppedMotion, "approach", no_motion_under_the_cut)
    first_schedules(monkeypatch, 1)
    monkeypatch.setattr(alg, "load_model",
                        lambda robot: dataclasses.replace(load(robot), step=None, posture_cut=13.0))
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
            costs, = standing_costs(world, [(obj, arm, sampled.pools[grasp].grasps)], tol)  # sample_plan's: no new solve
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
    # Two plans on one world: the standing picks' grasps are solved once, all in one call (a block of rows per pick,
    # each as long as the longest), by the first plan, and the second deals the same.
    from cutamp.sampling import grasp_choice

    world = _fresh(t2_world)
    (proposal, picks), tol = _blocks_proposal(world), _tol()
    solved, settle = [], grasp_choice.settled_posture

    def spy(world, q, *args, **kwargs):
        solved.append(len(q))
        return settle(world, q, *args, **kwargs)

    monkeypatch.setattr(grasp_choice, "settled_posture", spy)
    first, second = (_sample(proposal, world, tol) for _ in range(2))
    assert solved == [len(picks) * max(len(first.pools[op.arg("grasp")].grasps) for op in picks)]
    for op in picks:
        name = op.arg("grasp") + "_idx"
        assert torch.equal(first.values[name], second.values[name])


@needs_cuda
@needs_graspgenx
def test_picks_costed_together_cost_what_each_costs_alone(t2_world):
    # Both picks in one solve, the second with fewer grasps (its block is filled with copies, which are dropped): each
    # grasp is reached where its pick solved alone reaches it, and costs the same to rounding. Measured 2026-12-01: the
    # left pick's 16 costs equal bit for bit, one of the right's 16 differs by 9.6e-6 of its value. The bound of 1e-4
    # is a choice, ten times that.
    from cutamp.sampling.grasp_choice import cost_grasps
    from cutamp.stepping.landing_predictor import prediction_precision
    from cutamp.stepping.stance import planar

    world = _fresh(t2_world)
    (proposal, picks), tol = _blocks_proposal(world), _tol()
    pools = _sample(proposal, world, tol).pools
    each = [(world.get_object_pose(op.arg("obj")), op.operator.metadata.arm, pools[op.arg("grasp")].grasps)
            for op in picks]
    each[1] = (*each[1][:2], each[1][2][:min(len(each[0][2]), len(each[1][2])) - 1])
    stance = planar(world.stance_soles)
    with torch.no_grad(), prediction_precision():
        together = cost_grasps(world, each, world.q_init, stance, tol)
        alone = [cost_grasps(world, [pick], world.q_init, stance, tol)[0] for pick in each]
    assert [len(c.cost) for c in together] == [len(grasps) for _, _, grasps in each]
    for (_, arm, _), a, b in zip(each, together, alone):
        print(f"{arm}: largest cost difference {(a.cost - b.cost).abs().max().item():.3g} of {b.cost.max().item():.3g}")
        assert torch.equal(a.reached, b.reached)
        torch.testing.assert_close(a.cost, b.cost, rtol=1e-4, atol=0)
