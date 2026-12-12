"""Candidate stances: the sole pairs a plan's steps could have produced, drawn by the plan search and handed to the
sampler."""

import dataclasses
from math import cos, degrees, pi, radians, sin
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cutamp.sampling import steps
from cutamp.sampling.steps import STANCE_DRAWS, CandidateStances, entering, step_draws, stepped
from cutamp.stepping.landing_predictor import intended_pair
from cutamp.robots.t1 import T1
from cutamp.stepping.stance import rel_pose
from cutamp.task_planning.reachability_tests import reach_distance
from cutamp.stepping.step_bound import planner_step_bound, travel
from cutamp.stepping.step_set import rho
from cutamp.task_planning.step_task import StepTask

F64 = torch.float64
STEP = T1.step
HOME = torch.tensor([[[0.0, 0.10, 0.0], [0.0, -0.10, 0.0]]], dtype=F64)
FOOT_HALF = torch.tensor([0.112434, 0.05, 0.02183], dtype=F64)
NEAR, FAR, STILL = (0.12, 0.20, 0.0), (0.24, 0.20, 0.0), (0.0, 0.20, 0.0)  # STILL moves the sole 0 m: not a legal step


@pytest.fixture(autouse=True)
def no_body(monkeypatch):
    """The searches here run on a stand-in world without kinematics: no body test unless a test hands one in."""
    monkeypatch.setattr(StepTask, "body", None)


def fixed(commands, picks=None):
    """A local landing model for ``step_draws``: these commands, each from the pair its number in ``picks`` chooses
    (default 0)."""
    c = torch.tensor(commands, dtype=F64).reshape(-1, 3)
    p = torch.zeros(len(c), dtype=F64) if picks is None else torch.tensor(picks, dtype=F64)
    return lambda seed, index, facts: (c, p)


def pad(xy, half=(0.03, 0.03)):
    """A scene of one 1 cm tall pad on the floor centred at ``xy``."""
    box = torch.eye(4, dtype=F64)
    box[:2, 3] = torch.tensor(xy, dtype=F64)
    box[2, 3] = 0.005
    return box[None, None], torch.tensor([[*half, 0.005]], dtype=F64)


def test_a_steps_draws_follow_the_seed_and_the_steps_number_alone():
    torch.manual_seed(7)
    commands, picks = step_draws(11, 3, STEP)
    after = torch.rand(4)  # torch's own stream, which the draw must not touch
    assert (commands.shape == (STANCE_DRAWS, 3) and picks.shape == (STANCE_DRAWS,)
            and commands.dtype == picks.dtype == F64)
    lo = torch.tensor([-STEP.x_max, STEP.y_range[0], STEP.yaw_range[0]], dtype=F64)
    hi = torch.tensor([STEP.x_max, STEP.y_range[1], STEP.yaw_range[1]], dtype=F64)
    assert ((commands >= lo) & (commands <= hi)).all() and ((picks >= 0) & (picks < 1)).all()
    torch.manual_seed(99)  # a reseed in between changes nothing
    assert torch.equal(step_draws(11, 3, STEP)[0], commands) and torch.equal(step_draws(11, 3, STEP)[1], picks)
    assert not torch.equal(step_draws(11, 4, STEP)[0], commands)
    assert not torch.equal(step_draws(12, 3, STEP)[0], commands)
    torch.manual_seed(7)
    assert torch.equal(torch.rand(4), after)


def test_a_steps_foot_angle_is_drawn_as_peoples_feet_point():
    """The angle between the feet follows people's quantiles inside the robot's range; x and y stay uniform."""
    wide = dataclasses.replace(STEP, yaw_range=(radians(-20.0), radians(100.0)))
    commands, _ = step_draws(11, 3, wide)
    g = torch.Generator().manual_seed(int(np.random.SeedSequence([11, 3]).generate_state(1, np.uint64)[0]))
    u = torch.rand(STANCE_DRAWS, 3, generator=g, dtype=F64)
    lo = torch.tensor([-wide.x_max, wide.y_range[0]], dtype=F64)
    hi = torch.tensor([wide.x_max, wide.y_range[1]], dtype=F64)
    assert torch.equal(commands[:, :2], lo + u[:, :2] * (hi - lo))  # x and y: to the bit as before
    q = steps.FOOT_ANGLE_QUANTILES
    assert q.shape == (101,) and q.dtype == F64 and (q[1:] >= q[:-1]).all()
    yaw = commands[:, 2]
    assert (yaw >= wide.yaw_range[0]).all() and (yaw <= wide.yaw_range[1]).all()
    assert abs(degrees(float(yaw.median())) - 24.5) < 2.0
    assert float((yaw < 0).double().mean()) < 0.03  # people's toes point in in about 1% of reaches
    assert float((yaw > radians(60.0)).double().mean()) < 0.10  # and are over 60 degrees apart in about 6%
    order = torch.argsort(u[:, 2])
    assert (yaw[order][1:] >= yaw[order][:-1]).all()  # the same random number, read off the quantiles
    assert torch.equal(step_draws(11, 3, wide)[0], commands)


def test_a_narrow_range_cuts_peoples_foot_angles_without_piling_them_on_a_bound():
    assert STEP.yaw_range[1] < float(steps.FOOT_ANGLE_QUANTILES[-1])  # the T1's range ends inside people's spread
    yaw = step_draws(11, 3, STEP)[0][:, 2]
    assert (yaw >= STEP.yaw_range[0]).all() and (yaw <= STEP.yaw_range[1]).all()
    assert float((yaw == STEP.yaw_range[1]).double().mean()) < 0.001  # cut, not clamped: none sits on the bound
    assert 20.0 < degrees(float(yaw.median())) < 24.5  # people's median, a little lower for the angles cut off


def test_a_step_keeps_the_legal_draws_and_records_their_commands(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, STILL, FAR]))
    out = stepped(CandidateStances.start(HOME), "L", 0, 0, None, FOOT_HALF, T1)
    assert len(out) == 2 and out.paths.tolist() == [[list(NEAR)], [list(FAR)]]
    assert torch.allclose(out.pairs[:, 0], torch.tensor([[0.12, 0.10, 0.0], [0.24, 0.10, 0.0]], dtype=F64))
    assert torch.equal(out.pairs[:, 1], HOME[:, 1].expand(2, -1))  # the planted sole stays


def test_a_right_step_is_the_mirror_image_and_extends_the_path(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR]))
    one = stepped(CandidateStances.start(HOME), "L", 0, 0, None, FOOT_HALF, T1)
    both = stepped(one, "R", 0, 1, None, FOOT_HALF, T1)
    assert both.paths.tolist() == [[list(NEAR), list(NEAR)]]  # both in the left-swing convention
    assert torch.allclose(both.pairs[0, 1], torch.tensor([0.24, -0.10, 0.0], dtype=F64))


def test_each_draw_takes_the_pair_its_number_picks(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, FAR]))
    two = stepped(CandidateStances.start(HOME), "L", 0, 0, None, FOOT_HALF, T1)  # pair 0 came by NEAR, pair 1 by FAR
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, NEAR, NEAR], picks=[0.0, 0.49, 0.5]))
    out = stepped(two, "R", 0, 1, None, FOOT_HALF, T1)
    assert out.paths[:, 0].tolist() == [list(NEAR), list(NEAR), list(FAR)]  # floor(pick x 2): 0, 0, 1


def test_a_landing_on_an_object_is_dropped(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, FAR]))
    out = stepped(CandidateStances.start(HOME), "L", 0, 0, pad((0.30, 0.10)), FOOT_HALF, T1)  # under FAR's sole only
    assert out.paths.tolist() == [[list(NEAR)]]


def test_pairs_entering_a_gap_must_be_clear_of_its_scene():
    ahead = HOME + torch.tensor([0.5, 0.0, 0.0], dtype=F64)
    stances = CandidateStances.start(torch.cat((HOME, ahead)))
    out = entering(stances, pad((0.5, 0.10)), FOOT_HALF)  # under the second pair's left sole
    assert len(out) == 1 and torch.equal(out.pairs, HOME) and len(entering(stances, None, FOOT_HALF)) == 2


def test_an_empty_set_stays_empty(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([STILL]))
    none = stepped(CandidateStances.start(HOME), "L", 0, 0, None, FOOT_HALF, T1)
    assert len(none) == 0 and none.paths.shape == (0, 1, 3)
    assert len(stepped(none, "R", 0, 1, None, FOOT_HALF, T1)) == 0
    assert len(entering(none, pad((0, 0)), FOOT_HALF)) == 0


def test_the_real_draw_gives_only_legal_landings():
    out = stepped(CandidateStances.start(HOME), "L", 5, 0, None, FOOT_HALF, T1)
    bound, c = planner_step_bound(T1, torch.device("cpu"), F64), out.paths[:, 0]
    moved = travel(rel_pose(HOME[:, 1], HOME[:, 0]).expand(len(c), -1), c, rho(T1))
    assert 0 < len(out) < STANCE_DRAWS
    assert ((bound.g(c, torch.ones(len(c), dtype=torch.bool)) <= 0) & (moved >= STEP.travel[0])
            & (moved <= STEP.travel[1])).all()
    assert torch.equal(out.pairs, intended_pair(HOME.expand(len(c), -1, -1), 0, c))


def test_the_scene_leaves_out_the_objects_named():
    block = SimpleNamespace(name="block", dims=(0.1, 0.1, 0.1))
    table = SimpleNamespace(name="pad", dims=(0.2, 0.2, 0.02))
    world = SimpleNamespace(movables=[block], statics=[table], get_object_pose=lambda obj: torch.eye(4, dtype=F64))
    assert steps.foot_scene(world, {}, {}, 1)[0].shape == (1, 2, 4, 4)
    boxes, halves = steps.foot_scene(world, {}, {}, 1, skip=("block",))
    assert boxes.shape == (1, 1, 4, 4) and halves.tolist() == [[0.1, 0.1, 0.01]]


def test_the_search_keeps_every_landing_that_reaches_not_only_those_inside_the_comfort_region():
    from cutamp.task_planning.astar import astar
    from cutamp.tests.test_step_task import make

    scene = dict(block=(0.45, 0.0, 0.55), seed=2)
    everything = next(astar(make(**scene)))
    task = make(**scene, comfort=0.30)  # some of the landings that reach are beyond the region
    plan = next(astar(task))
    assert plan.foot_orders() == everything.foot_orders() and len(plan.stances) == len(everything.stances) > 1
    assert plan.long_reaches == 0
    pairs, one = plan.stances.pairs.numpy(), np.array([True])
    reaches = [reach_distance(pairs[i:i + 1], plan.targets()[-1], one, task.world.model.comfort) for i in range(len(pairs))]
    assert min(reaches) <= 0.30 < max(reaches)


def test_a_new_set_carries_no_charge_and_keep_keeps_each_stances_charge():
    stances = CandidateStances.start(torch.zeros(3, 2, 3, dtype=F64))
    assert torch.equal(stances.charge, torch.zeros(3, dtype=F64))
    charged = stances.charged(torch.tensor([0.3, 0.1, 0.2]))
    assert charged.charge.dtype == F64 and charged.charge.tolist() == pytest.approx([0.3, 0.1, 0.2])
    assert charged.keep(torch.tensor([True, False, True])).charge.tolist() == pytest.approx([0.3, 0.2])
    assert charged.charged(np.array([0.1, 0.1, 0.1])).charge.tolist() == pytest.approx([0.4, 0.2, 0.3])


def test_a_landing_carries_the_charge_of_the_stance_it_stepped_from(monkeypatch):
    """Two pairs 1 m apart with charges 0.5 and 0.2; the draws pick the second pair, then the first."""
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, NEAR], picks=[0.9, 0.1]))
    ahead = HOME + torch.tensor([1.0, 0.0, 0.0], dtype=F64)
    stances = CandidateStances.start(torch.cat((HOME, ahead))).charged(torch.tensor([0.5, 0.2]))
    out = stepped(stances, "L", 0, 0, None, FOOT_HALF, T1)
    assert len(out) == 2 and out.charge.tolist() == pytest.approx([0.2, 0.5])


def test_cheapest_first_sorts_by_charge_and_keeps_the_draw_order_of_ties():
    pairs = torch.arange(4, dtype=F64).reshape(4, 1, 1).expand(4, 2, 3).clone()
    paths = torch.arange(4, dtype=F64).reshape(4, 1, 1).expand(4, 1, 3).clone()
    out = CandidateStances(pairs, paths).charged(torch.tensor([0.2, 0.0, 0.2, 0.0])).cheapest_first()
    assert out.pairs[:, 0, 0].tolist() == [1.0, 3.0, 0.0, 2.0] and out.paths[:, 0, 0].tolist() == [1.0, 3.0, 0.0, 2.0]
    assert out.charge.tolist() == pytest.approx([0.0, 0.0, 0.2, 0.2])
    assert torch.equal(CandidateStances(pairs, paths).cheapest_first().pairs, pairs)  # equal charges: the draw order


BODY = torch.tensor([[0.0, 0.0, 0.60, 0.15]], dtype=F64)  # one trunk sphere over the stance's middle


def slab(center, half, yaw=0.0):
    """A scene of one box, turned ``yaw`` about the vertical."""
    box = torch.eye(4, dtype=F64)
    box[:3, 3] = torch.tensor(center, dtype=F64)
    box[:2, :2] = torch.tensor([[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]], dtype=F64)
    return box[None, None], torch.tensor([half], dtype=F64)


def scene_world(center, half, yaw=0.0, blocks=None):
    """A stand-in world for :func:`cutamp.sampling.steps.body_clear`: its static scene, in cuRobo, is the one box of
    :func:`slab`; its movables are ``blocks`` (name -> (spheres ``[k, 4]`` in the object's frame, its pose x, y, z,
    yaw))."""
    from curobo.scene import Cuboid, Scene
    from curobo.types import DeviceCfg

    from cutamp.utils.collision import WorldCollisionCost

    scene, cfg, blocks = Scene(), DeviceCfg(), blocks or {}
    scene.add_obstacle(Cuboid(name="slab", pose=[*center, cos(yaw / 2), 0.0, 0.0, sin(yaw / 2)],
                              dims=[2 * h for h in half]))

    def pose(obj):
        x, y, z, turn = blocks[obj.name][1]
        return torch.tensor([[cos(turn), -sin(turn), 0, x], [sin(turn), cos(turn), 0, y], [0, 0, 1, z], [0, 0, 0, 1]],
                            dtype=F64)

    return SimpleNamespace(collision_fn=WorldCollisionCost(scene, cfg),
                           movables=[SimpleNamespace(name=name) for name in blocks],
                           get_collision_spheres=lambda obj: cfg.to_device(blocks[obj.name][0]), get_object_pose=pose)


def test_a_pair_is_body_clear_only_where_no_sphere_touches_the_scene():
    from cutamp.sampling.steps import body_clear

    home = HOME[0]
    near, far, turned = home.clone(), home.clone(), home.clone()
    near[:, 0] += 0.20
    far[:, 0] -= 0.10
    turned[:, 0] += 0.20
    turned[:, 2] = 3.14159  # the body is a sphere on the axis: a turn changes nothing
    table = (0.41, 0.0, 0.60), (0.10, 0.30, 0.02)  # its edge at x = 0.31: 0.16 m clear of home, 0.11 of near
    clear = body_clear(torch.stack((home, near, far, turned)), BODY, scene_world(*table))
    assert clear.tolist() == [True, False, True, False] and clear.device.type == "cuda"  # cuRobo's device


def test_the_body_keeps_clear_of_a_movable_unless_it_is_skipped():
    from cutamp.sampling.steps import body_clear

    away = (5.0, 0.0, 0.60), (0.10, 0.10, 0.02)
    ball = [[0.10, 0.0, 0.0, 0.06]]  # 0.10 m ahead of its object's origin
    # The block, a quarter turn to the left at (0.20, -0.10): its sphere is at (0.20, 0), 0.01 m into the body.
    world = scene_world(*away, blocks={"block": (ball, (0.20, -0.10, 0.60, pi / 2)), "junk": (ball, (9.0, 0, 0.60, 0))})
    assert body_clear(HOME, BODY, world).tolist() == [False]
    assert body_clear(HOME, BODY, world, skip={"block"}).tolist() == [True]  # a picked object is not there
    unturned = scene_world(*away, blocks={"block": (ball, (0.20, -0.10, 0.60, 0.0))})  # its sphere at (0.30, -0.10)
    assert body_clear(HOME, BODY, unturned).tolist() == [True]


def test_the_body_stands_half_way_between_soles_turned_either_side_of_a_half_turn():
    from cutamp.sampling.steps import body_clear

    ahead = torch.tensor([[0.20, 0.0, 0.60, 0.05]], dtype=F64)
    pair = torch.tensor([[[0.0, -0.10, 3.0], [0.0, 0.10, -3.0]]], dtype=F64)  # half-way is a half turn, not 0
    small = (0.03, 0.03, 0.02)
    assert body_clear(pair, ahead, scene_world((-0.20, 0.0, 0.60), small)).tolist() == [False]  # the sphere is behind
    assert body_clear(pair, ahead, scene_world((0.20, 0.0, 0.60), small)).tolist() == [True]


def test_the_body_turns_with_its_stance_and_a_box_with_its_own_yaw():
    from cutamp.sampling.steps import body_clear

    ahead = torch.tensor([[0.20, 0.0, 0.60, 0.05]], dtype=F64)  # a sphere 0.20 m ahead of the stance's middle
    turned = torch.tensor([[[-0.10, 0.0, pi / 2], [0.10, 0.0, pi / 2]]], dtype=F64)  # HOME a quarter turn to the left
    small = (0.03, 0.03, 0.02)

    def clear(center, half, yaw=0.0):
        return body_clear(turned, ahead, scene_world(center, half, yaw)).tolist()

    assert clear((0.0, 0.20, 0.60), small) == [False]  # the sphere is at (0, 0.20)
    assert clear((0.20, 0.0, 0.60), small) == [True]  # where it was before the turn
    assert clear((0.0, -0.20, 0.60), small) == [True]  # a turn the other way
    bar = (0.30, 0.02, 0.02)  # centred at (0.15, 0.35): turned 45 degrees it lies along y = x + 0.20, through the sphere
    assert clear((0.15, 0.35, 0.60), bar, yaw=pi / 4) == [False]
    assert clear((0.15, 0.35, 0.60), bar, yaw=-pi / 4) == [True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_set_tested_on_the_gpu_is_the_set_tested_on_the_cpu(monkeypatch):
    start = CandidateStances.start(HOME)
    box = (0.36, 0.0, 0.60), (0.10, 0.30, 0.02)  # the body fits at some of the 8,192 draws' landings only
    table, body = slab(*box), (BODY, scene_world(*box))
    everything = stepped(start, "L", 0, 0, None, FOOT_HALF, T1, body=body)
    cpu = stepped(start, "L", 0, 0, table, FOOT_HALF, T1, body=body)
    where, feet = [], steps.feet_clear
    monkeypatch.setattr(steps, "feet_clear", lambda *a: where.append(a[0].device.type) or feet(*a))
    gpu = stepped(start, "L", 0, 0, table, FOOT_HALF, T1, body=body, device="cuda")
    assert where == ["cuda"]  # the feet's test ran there (the body's is cuRobo's, on its own device)
    assert 0 < len(cpu) < len(everything)
    assert gpu.pairs.device.type == "cpu" and torch.equal(gpu.pairs, cpu.pairs) and torch.equal(gpu.paths, cpu.paths)


def test_a_landing_with_its_body_in_a_box_is_dropped_and_no_scene_keeps_all(monkeypatch):
    monkeypatch.setattr(steps, "step_draws", fixed([NEAR, FAR]))  # the stance frame lands 0.06 and 0.12 m ahead
    start = CandidateStances.start(HOME)
    box = (0.36, 0.0, 0.60), (0.10, 0.30, 0.02)  # edge at 0.26: the body (r 0.15) fits at 0.06, not at 0.12
    table, body = slab(*box), (BODY, scene_world(*box))
    assert len(stepped(start, "L", 0, 0, table, FOOT_HALF, T1)) == 2  # the feet are clear of a slab at 0.60 m
    assert len(stepped(start, "L", 0, 0, table, FOOT_HALF, T1, body=body)) == 1
    assert len(stepped(start, "L", 0, 0, None, FOOT_HALF, T1, body=body)) == 2
    wall = (0.0, 0.0, 0.60), (2.0, 2.0, 0.02)  # every landing's body is in it
    none = stepped(start, "L", 0, 0, slab(*wall), FOOT_HALF, T1, body=(BODY, scene_world(*wall)))
    assert len(none) == 0 and none.paths.shape[1:] == (1, 3)


def test_the_t2s_standing_body_is_its_legs_and_trunk_without_arms_ankles_or_feet():
    from curobo.config_io import load_yaml

    from cutamp.robots.curobo import get_kinematics
    from cutamp.robots.t2 import load_t2
    from cutamp.stepping.step_validation import standing_body

    model = load_t2()
    y = float(load_yaml(str(model.cfg_path))["cutamp"]["sole_y"])
    home = torch.tensor([[0.0, y, 0.0], [0.0, -y, 0.0]], dtype=F64)
    kinematics = get_kinematics(model, unlock_heading=True)  # the world's: the body stands in its pair's chart
    body = standing_body(model, kinematics, home)
    assert body.shape == (47, 4) and body.dtype == F64 and body.device.type == "cpu"
    assert (body[:, 3] > 0).all() and (body[:, 2] - body[:, 3] > 0).all()  # nothing at or under the floor
    assert body[:, 2].max() > 1.0  # the trunk is in it
    turned = home.clone()  # the same stance turned 1 rad about the origin
    turned[:, 2] += 1.0
    turned[:, :2] = home[:, :2] @ torch.tensor([[0.5403, 0.8415], [-0.8415, 0.5403]], dtype=F64)
    # It is in the stance's frame and stands in the stance's chart: the same body whichever way the pair faces. (In
    # room coordinates the standing posture's tilt was turned to first order, 0.6 mm off at the head.)
    assert torch.allclose(standing_body(model, kinematics, turned), body, atol=1e-5)
    quarter = torch.stack((-home[:, 1], home[:, 0], home[:, 2] + pi / 2), 1)  # turned 90 degrees
    assert torch.allclose(standing_body(model, kinematics, quarter), body, atol=1e-5)
    with pytest.raises(ValueError, match="locked"):  # kinematics locked at heading 0 cannot stand in another chart
        standing_body(model, get_kinematics(model), turned)


def test_the_search_hands_the_sampler_the_set_it_ended_on():
    """End to end through ``plan_search``, with plans whose steps fall in two blocks."""
    from itertools import islice

    from cutamp.domain import domain
    from cutamp.task_planning.astar import astar
    from cutamp.task_planning.plan_search import plan_search
    from cutamp.tests.test_step_task import make

    seed, scene = 5, dict(block=(0.45, 0.0, 0.55), table=(0.25, 0.40, 0.55))
    task = make(**scene, seed=seed, comfort=0.10)  # a comfort region, so the stances carry different charges
    plans = list(islice(plan_search(task.options, task.world, domain.ARM_OPERATORS, HOME[0], seed=seed), 3))
    nodes = list(islice(astar(make(**scene, seed=seed, comfort=0.10)), len(plans)))  # the search's own nodes, in order
    assert any(sum(order != "none" for order in plan.orders) == 2 for plan in plans)
    for plan, node in zip(plans, nodes):
        assert [op.name for op in plan.skeleton] == [op.name for op in node.extract_solution()]
        assert len(plan.stances) == plan.pairs[-1]
        first = node.stances.cheapest_first()  # the sampler's candidates start on the first paths
        assert torch.equal(plan.stances.pairs, first.pairs) and torch.equal(plan.stances.paths, first.paths)
        assert plan.stances.charge.unique().numel() > 1
        assert (plan.stances.charge[1:] >= plan.stances.charge[:-1]).all()


def test_the_t2s_step_set_holds_its_home_stance_and_its_step_range_partly():
    """The T2's step set loads (built from the tree's model files) and holds the T2's home stance at least
    ``STEP_KIN_MARGIN`` inside for a swing of either foot, as the step bound reads it; home is inside the step range
    too. The share of the step range the bound allows is printed, not asserted."""
    from cutamp.robots.t2 import load_t2
    from cutamp.stepping.step_bound import StepBound, sole_half, step_range
    from curobo.config_io import load_yaml

    from cutamp.stepping.step_set import load_step_set

    model = load_t2()
    facts = model.step
    bound = StepBound(load_step_set(model), model, torch.device("cpu"), F64)
    home = torch.tensor([[0.0, 2.0 * float(load_yaml(str(model.cfg_path))["cutamp"]["sole_y"]), 0.0]], dtype=F64)
    left = torch.ones(1, dtype=torch.bool)
    assert bound.g(home, left).item() <= 0 and step_range(home, facts, sole_half(model), rho(model)).item() <= 0
    axes = (torch.linspace(-facts.x_max, facts.x_max, 44, dtype=F64),
            torch.linspace(*facts.y_range, 24, dtype=F64), torch.linspace(*facts.yaw_range, 15, dtype=F64))
    box = torch.cartesian_prod(*axes)
    box = box[step_range(box, facts, sole_half(model), rho(model)) <= 0]
    allowed = bound.g(box, torch.ones(len(box), dtype=torch.bool)) <= 0
    print(f"T2: the step bound allows {allowed.double().mean().item():.1%} of {len(box)} step-range commands")
