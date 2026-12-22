import copy
import math
from types import SimpleNamespace

import pytest
import torch

from cutamp.tests.conftest import needs_cuda, needs_graspgenx

# The run_cutamp test builds its own world, so it comes before the tests that share conftest's world.


def test_free_placement_projection_matches_the_final_rotated_footprint_and_support_checks():
    from cutamp.optimization.objective.cost_function import CostFunction
    from cutamp.utils.placement import PLACEMENT_SUPPORT_GAP_M, project_supported_placement
    from cutamp.utils.common import action_4dof_to_mat4x4

    spheres = torch.tensor([[-.13, 0, .02, .05], [.07, 0, .08, .02]])
    bounds = torch.tensor([[.5, -.06, .05], [.9, .06, .1]])
    poses = torch.tensor([[.45, .1, .15, 0.], [.9, .1, .17, math.pi], [.72, .15, .25, math.pi / 2]])
    projected = project_supported_placement(poses, spheres, bounds)
    cost = SimpleNamespace(world=SimpleNamespace(get_collision_spheres=lambda obj: spheres),
                           surface_to_placements={"pad": [("part", "p")]}, surface_to_aabb={"pad": bounds[:, :2]},
                           surface_to_target_z={"pad": .1 + PLACEMENT_SUPPORT_GAP_M},
                           surface_to_sphere_counts={"pad": (2,)})
    rollout = {"action_to_pose_ts": {"p": 0}, "obj_to_pose": {"part": action_4dof_to_mat4x4(projected)[:, None]}}
    checked = CostFunction.stable_placement_costs(cost, rollout)["values"]
    assert checked["pad_in_xy"][:2].max() < 1e-6
    assert checked["pad_in_xy"][2] > .07  # rotating the long axis onto the narrow side cannot fit
    assert checked["pad_support"].max() < 1e-6
    torch.testing.assert_close(projected[:, 3], poses[:, 3])


def _gated_world(scores, monkeypatch):
    """Return a CPU stand-in world for ``TAMPWorld.grasp_candidates`` with grasps scored ``scores``."""
    from cutamp.problem import tamp_world
    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.sampling.grasps import GraspSet

    n = len(scores)
    grasps = GraspSet(torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]).repeat(n, 1), torch.tensor(scores))
    mesh = SimpleNamespace(bounds=torch.zeros(2, 3).numpy())
    world = SimpleNamespace(
        _grasp_candidates={}, grasp_counts={}, grasps={("obj", "left"): grasps},
        hand_spheres=lambda arm: torch.tensor([[0.0, 0, 0, 0.01]]), get_collision_spheres=lambda obj: None,
        get_object=lambda obj: SimpleNamespace(get_trimesh_mesh=lambda: mesh),
        get_object_pose=lambda obj: torch.eye(4), collision_fn=lambda spheres: spheres.new_zeros(spheres.shape[:2]),
        tool_from_ee={"tool": torch.eye(4)}, tool_frame_for_arm=lambda arm: "tool",
        model=SimpleNamespace(pad_sweeps={"left": ()}, sweep_volume={"left": None}))
    monkeypatch.setattr(tamp_world, "load_sweep_volume", lambda path: {"fingertip_depth": 0.0})  # no push
    monkeypatch.setattr(tamp_world, "drop_grasps", lambda grasps, *a, **k: torch.ones(len(grasps), dtype=torch.bool))
    monkeypatch.setattr(tamp_world, "pads_touch", lambda obj_from_G, *a: torch.ones(len(obj_from_G), dtype=torch.bool))
    return world, TAMPWorld


def test_the_gate_keeps_0_7_and_drops_below(monkeypatch):
    world, cls = _gated_world([0.95, 0.7, 0.69, 0.2], monkeypatch)
    got = cls.grasp_candidates(world, "obj", "left")
    assert got.scores.tolist() == [torch.tensor(0.95).item(), torch.tensor(0.7).item()]
    assert world.grasp_counts[("obj", "left")] == (4, 2, 2, 2)


def test_a_grasp_whose_hand_touches_the_scene_is_dropped(monkeypatch):
    # Four grasps along the object's x, yawed onto the world's y, of which only grasp 1's hand meets the box.
    from cutamp.sampling.grasps import GraspSet

    world, cls = _gated_world([0.9, 0.9, 0.9, 0.5], monkeypatch)
    grasps = torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]).repeat(4, 1)
    grasps[:, 0] = torch.arange(4.0)
    world.grasps = {("obj", "left"): GraspSet(grasps, world.grasps[("obj", "left")].scores)}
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
    assert world.grasp_counts[("obj", "left")] == (4, 3, 2, 2)  # given, over the gate, by the spheres, kept
    assert seen == [((4, 1, 1, 4), torch.float32)]  # one call for every grasp, in cuRobo's float32


def test_a_pick_whose_grasps_all_fail_the_gate_names_it(monkeypatch):
    from cutamp.sampling.grasps import NoGraspCandidates, pick_pools

    world, cls = _gated_world([0.5, 0.69], monkeypatch)
    world.grasp_candidates = lambda obj, arm: cls.grasp_candidates(world, obj, arm)
    op = SimpleNamespace(operator=SimpleNamespace(metadata=SimpleNamespace(action_type="pick", arm="left")),
                         values=("obj", "g", None))
    with pytest.raises(NoGraspCandidates, match=r"0\.7.*\(2, 0"):
        pick_pools(world, [op])


# ---- Grasps dealt by likeness cost under the robot's cut -----------------------------------------------------------

#: The likeness cost cut the deal tests use.
T2_CUT = 28.39


def _costs(cost, reached):
    from cutamp.sampling.grasp_choice import GraspCosts

    return GraspCosts(torch.tensor(cost, dtype=torch.float64), torch.tensor(reached))


def _one_pick(pool_size):
    """Return ``(groups, world, pools)`` for a left-hand pick of "obj" with ``pool_size`` grasps on the CPU."""
    from cutamp.sampling.grasps import GraspSet

    op = SimpleNamespace(operator=SimpleNamespace(metadata=SimpleNamespace(action_type="pick", arm="left")),
                         arg={"obj": "obj", "grasp": "g"}.get)
    world = SimpleNamespace(q_init=torch.zeros(6), movables=[SimpleNamespace(name="obj")],
                            get_object_pose=lambda obj: torch.eye(4), tool_from_ee={"tool": torch.eye(4)},
                            tool_frame_for_arm=lambda arm: "tool",
                            stance_soles=torch.eye(4).expand(2, 4, 4))  # the start is charted on its stance
    pool = GraspSet(torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]).repeat(pool_size, 1), torch.linspace(0.9, 0.7, pool_size))
    return [([], op)], world, {"g": pool}


def test_deal_under_the_cut_by_cost():
    """The candidates take the reached grasps under the cut in turn, cheapest first."""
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
    """With every reached grasp over the cut, the candidates share all of them cheapest first, lifted or not."""
    from cutamp.sampling.grasp_choice import deal

    costs, scores = _costs([40.0, 30.0, 35.0, math.inf], [True, True, True, False]), torch.full((4,), 0.9)
    for lifted in (False, True):
        order, record = deal(costs, scores, T2_CUT, lifted=lifted)
        assert order.tolist() == [1, 2, 0]
        assert record == {"reached": 3, "under_cut": 0, "cut_exceeded": True, "dealt": 3, "cut_lifted": False}


def test_deal_with_none_reached_keeps_score_order():
    """With no grasp reached, the costs are not read and the candidates take the score order."""
    from cutamp.sampling.grasp_choice import deal

    for lifted in (False, True):
        order, record = deal(_costs([1.0, 2.0, 3.0], [False, False, False]), torch.tensor([0.8, 0.9, 0.75]), T2_CUT,
                             lifted=lifted)
        assert order.tolist() == [1, 0, 2]
        assert record == {"reached": 0, "under_cut": 0, "cut_exceeded": False, "dealt": 3, "cut_lifted": False}


# ---- The cut lifted ----------------------------------------------------------------------------------------------

def test_deal_lifted_takes_the_grasps_the_cut_left_out():
    """Lifted, a pick deals exactly the reached grasps the cut left out, cheapest first."""
    from cutamp.sampling.grasp_choice import deal

    costs, scores = _costs([3.0, 1.0, math.inf, 50.0, 2.0], [True, True, False, True, True]), torch.full((5,), 0.9)
    order, record = deal(costs, scores, T2_CUT, lifted=True)
    assert order.tolist() == [3] and record["cut_lifted"] and record["dealt"] == 1
    order, record = deal(costs, scores, T2_CUT)
    assert order.tolist() == [1, 4, 0] and record["dealt"] == 3 and not record["cut_lifted"]


def test_deal_lifted_with_nothing_left_out_is_the_first_pass():
    """With every reached grasp already dealt, a lifted pick deals as the first pass and records no lift."""
    from cutamp.sampling.grasp_choice import deal

    costs, scores = _costs([3.0, 1.0], [True, True]), torch.tensor([0.9, 0.8])
    order, record = deal(costs, scores, T2_CUT, lifted=True)
    assert order.tolist() == [1, 0] and not record["cut_lifted"]
    assert (order.tolist(), record) == (lambda o, r: (o.tolist(), r))(*deal(costs, scores, T2_CUT))


# ---- The standing cost cache's key ------------------------------------------------------------------------------

#: Standing soles (x, y, yaw) 0.2 m apart and facing x.
SOLES = torch.tensor([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]], dtype=torch.float64)


def test_the_cost_key_holds_the_tolerances():
    """Costs made under one pair of tolerances are not served under another."""
    from cutamp.sampling.grasp_choice import cost_key

    tol = _tol()
    assert cost_key("obj", "left", SOLES, tol) != cost_key("obj", "left", SOLES, tol._replace(pos=tol.pos / 2))
    assert cost_key("obj", "left", SOLES, tol) != cost_key("obj", "left", SOLES, tol._replace(rot=tol.rot / 2))


@needs_cuda
@needs_graspgenx
def test_a_grasp_costs_its_settled_postures_distance_from_peoples(world, monkeypatch):
    from cutamp.optimization.objective.posture_lookup import likeness_cost, posture_reference
    from cutamp.sampling import grasp_choice
    from cutamp.sampling.grasp_choice import cost_grasps
    from cutamp.stepping.chart import chart_heading, from_room
    from cutamp.stepping.landing_predictor import prediction_precision
    from cutamp.stepping.stance import planar

    world = _fresh(world); (proposal, picks), tol = _blocks_proposal(world), _tol()
    pools = _sample(proposal, world, tol).pools; op = picks[0]
    pick = (world.get_object_pose(op.arg("obj")), op.operator.metadata.arm, pools[op.arg("grasp")].grasps)
    seen, settle = [], grasp_choice.settled_posture

    def spy(world, q, targets, arms, stances, **kwargs):
        seen.append((q, targets, arms, stances, kwargs["heading"], settle(world, q, targets, arms, stances, **kwargs)))
        return seen[-1][-1]

    monkeypatch.setattr(grasp_choice, "settled_posture", spy)
    stance = planar(world.stance_soles)
    with torch.no_grad(), prediction_precision():
        costs, = cost_grasps(world, [pick], world.q_init, stance, tol)
        (aimed, targets, arms, stances, heading, q), = seen
        start = from_room(world.q_init, heading[0]).expand(len(targets), -1).contiguous()
        # (a) the IK aims at people's posture for the start's hand pose
        torch.testing.assert_close(
            aimed, posture_reference(world, start, targets, arms, stances, heading=heading).posture.to(aimed),
            rtol=0, atol=0)
        # (b) the cost is the likeness of the settled posture to a fresh lookup at that posture
        fresh = likeness_cost(q, posture_reference(world, q, targets, arms, stances, heading=heading),
                              world.model, arms)
    print(f"largest difference from a fresh lookup: {(costs.cost - fresh).abs().max().item():.3g}")
    torch.testing.assert_close(costs.cost, fresh[:len(costs.cost)])
    assert torch.isfinite(costs.cost).all() and (costs.cost >= 0).all() and costs.reached.any()


def test_the_grasp_choice_refuses_a_stale_cut_before_it_costs(tmp_path, monkeypatch):
    """A model whose reach table no longer matches its cut record is refused before any grasp is costed."""
    import dataclasses
    import shutil

    from cutamp.robots import load_t2
    from cutamp.sampling import grasp_choice
    from cutamp.sampling.grasps import GraspSet

    model = load_t2()
    reaches = tmp_path / "human_reaches.npz"
    shutil.copy(model.reaches, reaches)
    shutil.copy(model.reaches.with_name("human_reaches_cut.json"), tmp_path)
    reaches.write_bytes(reaches.read_bytes() + b"0")
    monkeypatch.setattr(grasp_choice, "cost_grasps", lambda *a, **k: pytest.fail("costed before the cut was read"))
    op = SimpleNamespace(operator=SimpleNamespace(metadata=SimpleNamespace(action_type="pick", arm="left")),
                         arg={"obj": "obj", "grasp": "g"}.get)
    world = SimpleNamespace(model=dataclasses.replace(model, reaches=reaches, posture_cut=None), _grasp_costs={})
    pools = {"g": GraspSet(torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]), torch.tensor([0.9]))}
    with pytest.raises(ValueError, match="builders.posture_lookup.build cut"):
        grasp_choice.choose_grasps([([], op)], world, pools, SimpleNamespace(pos=1e-3, rot=1e-2))


@needs_cuda
@needs_graspgenx
def test_with_a_cut_of_zero_the_candidates_share_the_reached_grasps(tmp_path, monkeypatch):
    """With a cut of 0, the candidates take the reached grasps in turn and the metrics say the cut was exceeded."""
    import dataclasses

    import cutamp.algorithm as alg
    from cutamp.config import TAMPConfiguration
    from cutamp.optimization.loop import plan_optimization
    from cutamp.tests.conftest import (blocks_env, default_checker, default_reducer, first_schedules, left_pick,
                                       only_schedule)

    load, make = alg.load_t2, alg.grasp_sets
    monkeypatch.setattr(alg, "load_t2", lambda: dataclasses.replace(load(), posture_cut=0.0))
    only_schedule(monkeypatch, ("none",), "left")  # only the standing pick
    monkeypatch.setattr(alg, "grasp_sets", lambda objs, device, **kw: make(objs, device, **{**kw, "max_grasps": 128}))
    sampled, sample = [], plan_optimization.sample_particles

    def spy(proposal, world, n, **kw):
        sampled.append((proposal, world, sample(proposal, world, n, **kw)))
        return sampled[-1][-1]

    monkeypatch.setattr(plan_optimization, "sample_particles", spy)
    first_schedules(monkeypatch, 1)
    env = left_pick(blocks_env())
    cfg = TAMPConfiguration(curobo_plan=False, num_particles=16, num_opt_steps=20,
                            enable_visualizer=False, cuda_graphs=False, experiment_root=str(tmp_path))
    torch.manual_seed(1)
    _, n, metrics = alg.run_cutamp(env, cfg, default_reducer(), default_checker(), experiment_id="t2-cut-zero")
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


def _fresh(world):
    """A shallow copy of ``world`` with no grasp costs made yet."""
    fresh = copy.copy(world)
    fresh._grasp_costs = {}
    return fresh


def _blocks_proposal(world):
    """Return the blocks scene's plan without steps and its picks."""
    from cutamp.task_planning.plan_search import RankedPlan
    from cutamp.tests.conftest import BLOCKS_ACTIONS, skeleton_through

    skeleton = skeleton_through(world.initial_state, world.goal_state, *BLOCKS_ACTIONS)
    picks = [op for op in skeleton if op.operator.metadata.action_type == "pick"]
    return RankedPlan(skeleton, ("none",) * len(BLOCKS_ACTIONS), 0.0), picks


def _tol():
    from cutamp.optimization.objective.judging import IKTol
    from cutamp.tests.conftest import default_checker

    return IKTol.from_checker(default_checker())


def _sample(proposal, world, tol, n=16):
    """Run ``sample_particles`` on ``proposal`` for ``n`` particles as ``start_optimization`` calls it."""
    from cutamp.sampling.plan import sample_particles
    from cutamp.stepping.landing_predictor import prediction_precision

    with torch.no_grad(), prediction_precision():
        return sample_particles(proposal, world, n, tol=tol)


@needs_cuda
@needs_graspgenx
def test_t2_picks_deal_only_grasps_under_the_cut(world):
    """Every candidate holds a reached grasp whose standing pick posture costs no more than the T2's cut."""
    from cutamp.sampling.grasp_choice import standing_costs
    from cutamp.stepping.landing_predictor import prediction_precision

    world = _fresh(world)
    (proposal, picks), tol = _blocks_proposal(world), _tol()
    sampled = _sample(proposal, world, tol)
    cut = world.model.posture_cut
    assert sorted(sampled.grasp_choice) == sorted(f"{op.arg('obj')}:{op.operator.metadata.arm}" for op in picks)
    for op in picks:
        obj, arm, grasp = op.arg("obj"), op.operator.metadata.arm, op.arg("grasp")
        with torch.no_grad(), prediction_precision():
            # served from sample_particles's cache
            costs, = standing_costs(world, [(obj, arm, sampled.pools[grasp].grasps)], tol)
        dealt, record = sampled.values[grasp + "_idx"], sampled.grasp_choice[f"{obj}:{arm}"]
        print(f"{obj}:{arm} {record}: cost {[round(c, 2) for c in costs.cost.tolist()]}, "
              f"reached {costs.reached.int().tolist()}, dealt {dealt.tolist()}")
        assert costs.reached[dealt].all() and (costs.cost[dealt] <= cut).all()
        assert (record["given"] >= record["gate"] >= record["hand_checks"] >= record["reached"] >= record["under_cut"]
                >= 1)
        assert not record["cut_exceeded"] and record["hand_checks"] == len(sampled.pools[grasp].grasps)


@needs_cuda
@needs_graspgenx
def test_grasp_costs_are_solved_once_per_world(world, monkeypatch):
    """Two plans on one world solve the standing picks' grasps once, in one call, and deal the same."""
    from cutamp.sampling import grasp_choice

    world = _fresh(world)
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
def test_picks_costed_together_cost_what_each_costs_alone(world):
    """Picks costed in one solve reach and cost the same as each pick solved alone."""
    from cutamp.sampling.grasp_choice import cost_grasps
    from cutamp.stepping.landing_predictor import prediction_precision
    from cutamp.stepping.stance import planar

    world = _fresh(world)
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
        torch.testing.assert_close(a.cost, b.cost, rtol=2.2e-3, atol=0)
