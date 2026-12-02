import math
from time import monotonic

import numpy as np
import torch

from cutamp.stepping.stance import abs_pose, rel_pose
from cutamp.optimization.loop.step_refresh import StandIn

N = 3


def incoming():
    return torch.tensor([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]]).repeat(N, 1, 1)  # left sole, right sole


def standin():
    torch.manual_seed(0)
    s = StandIn(("L", "", "RL"), [None] * 3, [None] * 3, [None] * 3)
    s.relative[0] = torch.tensor([[[0.2, 0.2, 0.1], [0.0, 0.0, 0.0]]]).repeat(N, 1, 1, 1)
    s.slope[0] = torch.zeros(N, 1, 2, 3, 3)
    s.slope[0][:, 0, 0] = torch.eye(3)  # the swung sole follows its command exactly
    s.at[0] = torch.tensor([[[0.2, 0.2, 0.1]]]).repeat(N, 1, 1)
    s.relative[2] = torch.randn(N, 2, 2, 3) * 0.05
    s.slope[2] = torch.randn(N, 2, 2, 3, 6) * 0.5
    s.at[2] = torch.randn(N, 2, 3) * 0.05
    return s


def test_equal_to_the_refresh_at_the_refresh_commands():
    s, inc = standin(), incoming()
    after, final = s.stances(inc, [s.at[0], None, s.at[2]])
    for sole in range(2):
        torch.testing.assert_close(after[0][:, 0, sole], abs_pose(inc[:, 1], s.relative[0][:, 0, sole]))
        for k in range(2):  # gap 2 swings the right foot first: its anchor is the left sole it starts on
            torch.testing.assert_close(after[2][:, k, sole], abs_pose(final[1][:, 0], s.relative[2][:, k, sole]))
    torch.testing.assert_close(final[0], after[0][:, -1])
    torch.testing.assert_close(final[2], after[2][:, -1])


def test_gap_without_steps_stands_on_the_stance_before_it():
    s, inc = standin(), incoming()
    after, final = s.stances(inc, [s.at[0], None, s.at[2]])
    assert after[1] is None
    torch.testing.assert_close(final[1], final[0])


def test_later_gap_rides_on_the_earlier_gap():
    s, inc = standin(), incoming()
    _, base = s.stances(inc, [s.at[0], None, s.at[2]])
    moved_command = s.at[0] + torch.tensor([0.03, -0.02, 0.05])
    after, final = s.stances(inc, [moved_command, None, s.at[2]])
    assert not torch.allclose(final[2], base[2])
    for sole in range(2):  # seen from the moved left sole, the later gap's landing is where the refresh had it
        torch.testing.assert_close(rel_pose(final[0][:, 0], final[2][:, sole]), s.relative[2][:, -1, sole], atol=1e-6, rtol=0)


def test_gradient_reaches_every_gaps_commands():
    s, inc = standin(), incoming()
    first, third = s.at[0].clone().requires_grad_(), s.at[2].clone().requires_grad_()
    _, final = s.stances(inc, [first, None, third])
    g_first, g_third = torch.autograd.grad(final[2].sum(), (first, third))
    assert g_first.abs().sum() > 0 and g_third.abs().sum() > 0


from cutamp.optimization.loop.step_refresh import command_rows
from cutamp.robots.t1 import REAL_LEGS
from cutamp.stepping.step_set import rho
from cutamp.tests.conftest import as_commanded


def test_rows_rise_outside_the_set_and_have_a_slope():
    inc = incoming()[:1]
    u = torch.tensor([[[0.50, 0.25, 0.0]]], requires_grad=True)  # x beyond the trained 0.33 m
    after, _ = as_commanded(("L",), inc, [u])
    rows = command_rows(("L",), inc, [u], after, REAL_LEGS)
    assert rows["gap0_step1_command_bound"].item() > 0
    (g,) = torch.autograd.grad(rows["gap0_step1_command_bound"].sum(), u)
    assert g.abs().sum() > 0
    far = torch.tensor([[[0.50, 0.60, 0.0]]])  # 0.64 m from where the foot stands, against 0.60 m
    after, _ = as_commanded(("L",), inc, [far])
    assert command_rows(("L",), inc, [far], after, REAL_LEGS)["gap0_step1_max_travel"].item() > 0
    from cutamp.stepping.stance import UNIT_M, rel_pose
    from cutamp.stepping.step_bound import travel
    t = travel(rel_pose(inc[:, 1], inc[:, 0]), far[:, 0], rho(REAL_LEGS))
    torch.testing.assert_close(command_rows(("L",), inc, [far], after, REAL_LEGS)["gap0_step1_max_travel"],
                               (t - REAL_LEGS.step.travel[1]) / UNIT_M)


def test_the_rows_do_not_compare_the_landing_with_the_command():
    inc = incoming()[:1]
    u = torch.tensor([[[0.15, 0.22, 0.0]]])
    after, _ = as_commanded(("L",), inc, [u])
    after[0][:, 0, 0, 0] += 0.03      # the swung sole lands 3 cm from its command
    rows = command_rows(("L",), inc, [u], after, REAL_LEGS)
    assert not any("precision" in key for key in rows) and all((v == 0).all() for v in rows.values())


from cutamp.sampling.steps import feet_clear


def test_feet_clear_follows_the_refresh_rule():
    fh = torch.tensor([0.1124, 0.05, 0.0218], dtype=torch.float64)
    def box(x, y, z, hx, hy, hz):
        T = torch.eye(4, dtype=torch.float64); T[:3, 3] = torch.tensor([x, y, z]); return T, [hx, hy, hz]
    cases = [  # (foot (x, y, yaw), box, clear)
        ((0.30, 0.0, 0.0), box(0.30, 0.0, 0.005, 0.2, 0.2, 0.005), False),          # on a 1 cm pad
        ((-0.25, 0.0, 0.0), box(0.30, 0.0, 0.005, 0.2, 0.2, 0.005), True),          # beside it
        ((0.30, 0.0, 0.0), box(0.30, 0.0, -0.005, 0.2, 0.2, 0.005), True),          # flush pad, top at 0: ignored
        ((0.05, 0.0, 0.0), box(0.15, 0.0, 0.025, 0.025, 0.025, 0.025), False),      # toe in a movable cube
        ((0.0, 0.0, 0.0), box(0.1374 - 5e-7, 0.0, 0.025, 0.025, 0.025, 0.025), True),   # 5e-7 m overlap: tolerated
        ((0.0, 0.0, 0.0), box(0.1374 - 2e-6, 0.0, 0.025, 0.025, 0.025, 0.025), False),  # 2e-6 m: not
        ((0.0, 0.15, math.pi / 2), box(0.0, 0.25, 0.025, 0.025, 0.025, 0.025), False),  # a turned sole reaches it
        ((0.0, 0.15, 0.0), box(0.0, 0.25, 0.025, 0.025, 0.025, 0.025), True),           # a straight one does not
    ]
    feet = torch.tensor([[f] for f, _, _ in cases], dtype=torch.float64)          # [8, 1, 3]
    boxes = torch.stack([T for _, (T, _), _ in cases])[:, None]                   # [8, 1, 4, 4]
    for i, (_, (_, h), clear) in enumerate(cases):
        got = feet_clear(feet[i:i + 1], boxes[i:i + 1], torch.tensor([h], dtype=torch.float64), fh)
        assert got.tolist() == [clear], i


import pytest

from cutamp.stepping.landing_predictor import intended_pair
from cutamp.stepping.step_bound import planner_step_bound, travel
from cutamp.sampling.steps import NoStartingPath, draw_step_paths, plan_stances

FOOT_HALF = torch.tensor([0.1124, 0.05, 0.0218], dtype=torch.float64)
STEP = REAL_LEGS.step


def pad_at(n, xy, half):
    """``(boxes [n, 1, 4, 4], halves [1, 3])`` float64: a 1 cm tall pad on the floor centred at ``xy``, half extents
    ``half`` in x and y."""
    T = torch.eye(4, dtype=torch.float64)
    T[:2, 3] = torch.tensor(xy, dtype=torch.float64)
    T[2, 3] = 0.005
    return T.expand(n, 1, 4, 4).clone(), torch.tensor([[*half, 0.005]], dtype=torch.float64)


def legal64(orders, inc, draws):
    """Every step inside the step limit (``g <= 0``) and its travel within ``STEP.travel``, in float64, each step from
    the intended pair of the steps before it."""
    bound, before, ok = planner_step_bound(REAL_LEGS, torch.device("cpu"), torch.float64), inc.double(), True
    for order, u in zip(orders, draws):
        for k, foot in enumerate(order):
            side, c = "LR".index(foot), u[:, k].double()
            t = travel(rel_pose(before[:, 1 - side], before[:, side]), c, rho(REAL_LEGS))
            left = torch.full((len(c),), side == 0)
            ok &= bool(((bound.g(c, left) <= 0) & (t >= STEP.travel[0]) & (t <= STEP.travel[1])).all())
            before = intended_pair(before, side, c)
    return ok


def end_pairs(orders, inc, draws):
    """Per gap the ``[n, 2, 3]`` float64 pair at its end, as numpy."""
    _, final = as_commanded(orders, inc.double(), [None if u is None else u.double() for u in draws])
    return [f.numpy() for f in final]


def landings(orders, inc, draws):
    """``[n, k, 3]`` float64: every landed sole of every gap, in step order."""
    after, _ = as_commanded(orders, inc.double(), [None if u is None else u.double() for u in draws])
    return torch.stack([after[j][:, k, "LR".index(f)] for j, order in enumerate(orders) for k, f in enumerate(order)], 1)


def in_trained_range(draws):
    """Every command, as its left-swing equivalent (a right swing's y is negative), inside the controller's trained
    range on every axis."""
    u = torch.cat([d.reshape(-1, 3) for d in draws if d is not None]).double()
    u = torch.where(u[:, 1:2] < 0, u * torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64), u)
    lo = torch.tensor([-STEP.x_max, STEP.y_range[0], STEP.yaw_range[0]], dtype=torch.float64) - 1e-6
    hi = torch.tensor([STEP.x_max, STEP.y_range[1], STEP.yaw_range[1]], dtype=torch.float64) + 1e-6
    return bool(((u >= lo) & (u <= hi)).all())


def shared(scene):
    """A candidate's scene as the one scene every pair is tested in."""
    return scene[0][:1], scene[1]


def test_candidates_take_surviving_paths_that_pass_their_own_tests():
    orders, inc = ("LR", "", "R"), incoming().repeat(22, 1, 1)[:64].double()
    pad = pad_at(64, (0.25, 0.35), (0.06, 0.06))
    reach = [lambda p: p[:, :, 0].mean(1) > 0.05, None, lambda p: p[:, :, 0].mean(1) > 0.10]
    pool = plan_stances(inc[:1], orders, reach, [shared(pad), None, shared(pad)], FOOT_HALF, 0, REAL_LEGS).paths
    draws, info = draw_step_paths(orders, inc, reach, [pad, None, pad], FOOT_HALF, pool, REAL_LEGS)
    assert draws[1] is None and draws[0].shape == (64, 2, 3) and draws[2].shape == (64, 1, 3)
    assert draws[0].dtype == torch.float32 and info == {"paths": len(pool), "own": 64} and len(pool) >= 64
    assert (draws[0][:, 0, 1] > 0).all() and (draws[0][:, 1, 1] < 0).all()  # a right swing is the mirror image
    assert legal64(orders, inc, draws) and in_trained_range(draws)
    ends = end_pairs(orders, inc, draws)
    assert reach[0](ends[0]).all() and reach[2](ends[2]).all()
    assert feet_clear(landings(orders, inc, draws), pad[0], pad[1], FOOT_HALF).all()
    again, _ = draw_step_paths(orders, inc, reach, [pad, None, pad], FOOT_HALF, pool, REAL_LEGS,
                               deadline=monotonic() + 3600.0)
    assert all(torch.equal(a, b) for a, b in zip(draws, again) if a is not None)
    whole = torch.cat([d.reshape(64, -1) for d in draws if d is not None], 1)
    assert len({tuple(row) for row in whole.tolist()}) == 64  # the pool has a whole path for each candidate


def test_a_small_pool_is_shared_by_turns():
    inc = incoming()[:1].repeat(16, 1, 1).double()
    pool = torch.tensor([[[0.12, 0.20, 0.0]], [[0.24, 0.20, 0.0]], [[0.18, 0.28, 0.2618]]], dtype=torch.float64)
    draws, info = draw_step_paths(("L",), inc, [None], [None], FOOT_HALF, pool, REAL_LEGS)
    assert info == {"paths": 3, "own": 16}
    assert torch.allclose(draws[0][:, 0].double(), pool[torch.arange(16) % 3, 0], atol=1e-6)


def test_a_candidate_skips_a_path_that_fails_its_own_scene():
    inc = incoming()[:1].repeat(16, 1, 1).double()
    # The far landing, then the near.
    pool = torch.tensor([[[0.24, 0.20, 0.0]], [[0.12, 0.20, 0.0]]], dtype=torch.float64)
    scene = pad_at(16, (5.0, 5.0), (0.03, 0.03))
    # Under the far landing, for candidates 8-15.
    scene[0][8:, 0, :2, 3] = torch.tensor([0.30, 0.10], dtype=torch.float64)
    draws, info = draw_step_paths(("L",), inc, [None], [scene], FOOT_HALF, pool, REAL_LEGS)
    assert info == {"paths": 2, "own": 16}
    assert torch.allclose(draws[0][8:, 0, 0].double(), torch.full((8,), 0.12, dtype=torch.float64), atol=1e-6)
    assert sorted({round(float(x), 2) for x in draws[0][:8, 0, 0]}) == [0.12, 0.24]  # the others keep their turn
    assert feet_clear(landings(("L",), inc, draws), *scene, FOOT_HALF).all()


def test_a_candidate_with_no_passing_path_takes_the_one_at_its_turn():
    inc = incoming()[:1].repeat(4, 1, 1).double()
    pool = torch.tensor([[[0.12, 0.20, 0.0]], [[0.24, 0.20, 0.0]]], dtype=torch.float64)
    draws, info = draw_step_paths(("L",), inc, [lambda p: np.zeros(len(p), bool)], [None], FOOT_HALF, pool, REAL_LEGS)
    assert info == {"paths": 2, "own": 0}
    assert torch.allclose(draws[0][:, 0].double(), pool[torch.arange(4) % 2, 0], atol=1e-6)


def test_an_empty_pool_raises_and_a_passed_deadline_stops_the_draw():
    inc = incoming()[:1].repeat(4, 1, 1).double()
    with pytest.raises(NoStartingPath):
        draw_step_paths(("L",), inc, [None], [None], FOOT_HALF, torch.zeros(0, 1, 3, dtype=torch.float64), REAL_LEGS)
    one = torch.tensor([[[0.12, 0.20, 0.0]]], dtype=torch.float64)
    with pytest.raises(TimeoutError):
        draw_step_paths(("L",), inc, [None], [None], FOOT_HALF, one, REAL_LEGS, deadline=monotonic() - 1.0)


def test_a_later_gaps_incoming_pair_is_feet_tested_for_each_candidate():
    orders, inc = ("L", "", "R"), incoming()[:1].repeat(32, 1, 1).double()
    pad = pad_at(32, (0.22, 0.3), (0.08, 0.08))  # where gap 0's left sole often lands; in gap 2's scene only
    pool = plan_stances(inc[:1], orders, [None] * 3, [None] * 3, FOOT_HALF, 0, REAL_LEGS).paths
    turns = pool[torch.arange(32) % min(len(pool), 32)]  # the path at each candidate's turn
    landed = torch.from_numpy(end_pairs(orders[:1], inc, [turns[:, :1]])[0][:, :1])  # gap 0's left sole
    assert not feet_clear(landed, *pad, FOOT_HALF).all()  # some candidate's turn lands it on the pad
    draws, info = draw_step_paths(orders, inc, [None] * 3, [None, None, pad], FOOT_HALF, pool, REAL_LEGS)
    assert info["own"] == 32 and feet_clear(torch.from_numpy(end_pairs(orders, inc, draws)[0]), *pad, FOOT_HALF).all()


def test_the_start_pair_is_not_feet_tested():
    under_start = pad_at(8, (0.0, 0.0), (0.15, 0.16))  # under both starting soles, clear of the far landings
    inc = incoming()[:1].repeat(8, 1, 1).double()
    pool = plan_stances(inc[:1], ("L",), [None], [shared(under_start)], FOOT_HALF, 0, REAL_LEGS).paths
    draws, info = draw_step_paths(("L",), inc, [None], [under_start], FOOT_HALF, pool, REAL_LEGS)
    assert len(pool) > 0 and info["own"] == 8
    assert feet_clear(landings(("L",), inc, draws), *under_start, FOOT_HALF).all()
