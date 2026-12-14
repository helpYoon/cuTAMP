import math
from time import monotonic

import pytest
import torch

from cutamp.optimization.loop.step_refresh import LocalLandingModel, command_rows
from cutamp.robots import load_t2
from cutamp.sampling.steps import CandidateStances, NoStartingPath, draw_step_paths, entering, feet_clear, stepped
from cutamp.stepping.landing_predictor import intended_pair
from cutamp.stepping.stance import UNIT_M, abs_pose, rel_pose
from cutamp.stepping.step_bound import MIRROR, planner_step_bound, travel
from cutamp.stepping.step_set import rho
from cutamp.stepping.step_validation import foot_half_extents
from cutamp.tests.conftest import as_commanded

N = 3
MODEL = load_t2()
STEP = MODEL.step
FOOT_HALF = torch.tensor(foot_half_extents(MODEL), dtype=torch.float64)


def incoming():
    return torch.tensor([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]]).repeat(N, 1, 1)  # left sole, right sole


def local_model():
    torch.manual_seed(0)
    s = LocalLandingModel(("L", "", "RL"), [None] * 3, [None] * 3, [None] * 3)
    s.relative[0] = torch.tensor([[[0.2, 0.2, 0.1], [0.0, 0.0, 0.0]]]).repeat(N, 1, 1, 1)
    s.slope[0] = torch.zeros(N, 1, 2, 3, 3)
    s.slope[0][:, 0, 0] = torch.eye(3)  # the swung sole follows its command exactly
    s.at[0] = torch.tensor([[[0.2, 0.2, 0.1]]]).repeat(N, 1, 1)
    s.relative[2] = torch.randn(N, 2, 2, 3) * 0.05
    s.slope[2] = torch.randn(N, 2, 2, 3, 6) * 0.5
    s.at[2] = torch.randn(N, 2, 3) * 0.05
    return s


def test_equal_to_the_refresh_at_the_refresh_commands():
    s, inc = local_model(), incoming()
    after, final = s.stances(inc, [s.at[0], None, s.at[2]])
    for sole in range(2):
        torch.testing.assert_close(after[0][:, 0, sole], abs_pose(inc[:, 1], s.relative[0][:, 0, sole]))
        for k in range(2):  # block 2 swings the right foot first, so its anchor is the left sole
            torch.testing.assert_close(after[2][:, k, sole], abs_pose(final[1][:, 0], s.relative[2][:, k, sole]))
    torch.testing.assert_close(final[0], after[0][:, -1])
    torch.testing.assert_close(final[2], after[2][:, -1])


def test_gap_without_steps_stands_on_the_stance_before_it():
    s, inc = local_model(), incoming()
    after, final = s.stances(inc, [s.at[0], None, s.at[2]])
    assert after[1] is None
    torch.testing.assert_close(final[1], final[0])


def test_later_gap_rides_on_the_earlier_gap():
    s, inc = local_model(), incoming()
    _, base = s.stances(inc, [s.at[0], None, s.at[2]])
    moved_command = s.at[0] + torch.tensor([0.03, -0.02, 0.05])
    _, final = s.stances(inc, [moved_command, None, s.at[2]])
    assert not torch.allclose(final[2], base[2])
    for sole in range(2):  # seen from the moved left sole, the later block's landing is where the refresh had it
        torch.testing.assert_close(rel_pose(final[0][:, 0], final[2][:, sole]), s.relative[2][:, -1, sole], atol=1e-6, rtol=0)


def test_gradient_reaches_every_gaps_commands():
    s, inc = local_model(), incoming()
    first, third = s.at[0].clone().requires_grad_(), s.at[2].clone().requires_grad_()
    _, final = s.stances(inc, [first, None, third])
    g_first, g_third = torch.autograd.grad(final[2].sum(), (first, third))
    assert g_first.abs().sum() > 0 and g_third.abs().sum() > 0


def test_rows_rise_outside_the_set_and_have_a_slope():
    inc = incoming()[:1]
    u = torch.tensor([[[0.50, 0.25, 0.0]]], requires_grad=True)  # x beyond the trained STEP.x_max
    after, _ = as_commanded(("L",), inc, [u])
    rows = command_rows(("L",), inc, [u], after, MODEL)
    assert rows["block0_step1_command_bound"].item() > 0
    (g,) = torch.autograd.grad(rows["block0_step1_command_bound"].sum(), u)
    assert g.abs().sum() > 0
    far = torch.tensor([[[0.70, 0.70, 0.0]]])  # farther from where the foot stands than STEP.travel allows
    after, _ = as_commanded(("L",), inc, [far])
    assert command_rows(("L",), inc, [far], after, MODEL)["block0_step1_max_travel"].item() > 0
    t = travel(rel_pose(inc[:, 1], inc[:, 0]), far[:, 0], rho(MODEL))
    torch.testing.assert_close(command_rows(("L",), inc, [far], after, MODEL)["block0_step1_max_travel"],
                               (t - STEP.travel[1]) / UNIT_M)


def test_the_rows_do_not_compare_the_landing_with_the_command():
    inc = incoming()[:1]
    u = torch.tensor([[[0.15, 0.22, 0.0]]])
    after, _ = as_commanded(("L",), inc, [u])
    after[0][:, 0, 0, 0] += 0.03      # the swung sole lands 3 cm from its command
    rows = command_rows(("L",), inc, [u], after, MODEL)
    assert not any("precision" in key for key in rows) and all((v == 0).all() for v in rows.values())


def test_feet_clear_follows_the_refresh_rule():
    fh, toe = FOOT_HALF, float(FOOT_HALF[0]) + 0.025  # where the toe meets the near face of a cube 5 cm wide at x
    def box(x, y, z, hx, hy, hz):
        T = torch.eye(4, dtype=torch.float64); T[:3, 3] = torch.tensor([x, y, z]); return T, [hx, hy, hz]
    cases = [  # (foot (x, y, yaw), box, clear)
        ((0.30, 0.0, 0.0), box(0.30, 0.0, 0.005, 0.2, 0.2, 0.005), False),          # on a 1 cm pad
        ((-0.25, 0.0, 0.0), box(0.30, 0.0, 0.005, 0.2, 0.2, 0.005), True),          # beside it
        ((0.30, 0.0, 0.0), box(0.30, 0.0, -0.005, 0.2, 0.2, 0.005), True),          # flush pad, top at 0: ignored
        ((0.05, 0.0, 0.0), box(0.15, 0.0, 0.025, 0.025, 0.025, 0.025), False),      # toe in a movable cube
        ((0.0, 0.0, 0.0), box(toe - 5e-7, 0.0, 0.025, 0.025, 0.025, 0.025), True),   # 5e-7 m overlap: tolerated
        ((0.0, 0.0, 0.0), box(toe - 2e-6, 0.0, 0.025, 0.025, 0.025, 0.025), False),  # 2e-6 m: not
        ((0.0, 0.15, math.pi / 2), box(0.0, 0.25, 0.025, 0.025, 0.025, 0.025), False),  # a turned sole reaches it
        ((0.0, 0.15, 0.0), box(0.0, 0.25, 0.025, 0.025, 0.025, 0.025), True),           # a straight one does not
    ]
    feet = torch.tensor([[f] for f, _, _ in cases], dtype=torch.float64)          # [8, 1, 3]
    boxes = torch.stack([T for _, (T, _), _ in cases])[:, None]                   # [8, 1, 4, 4]
    for i, (_, (_, h), clear) in enumerate(cases):
        got = feet_clear(feet[i:i + 1], boxes[i:i + 1], torch.tensor([h], dtype=torch.float64), fh)
        assert got.tolist() == [clear], i



def pad_at(n, xy, half):
    """Return the boxes and half extents of a 1 cm tall floor pad centred at ``xy`` with half extents ``half``."""
    T = torch.eye(4, dtype=torch.float64)
    T[:2, 3] = torch.tensor(xy, dtype=torch.float64)
    T[2, 3] = 0.005
    return T.expand(n, 1, 4, 4).clone(), torch.tensor([[*half, 0.005]], dtype=torch.float64)


def legal64(orders, inc, draws):
    """Return whether every step is inside the step limit with its travel within ``STEP.travel``, in float64."""
    bound, before, ok = planner_step_bound(MODEL, torch.device("cpu"), torch.float64), inc.double(), True
    for order, u in zip(orders, draws):
        for k, foot in enumerate(order):
            side, c = "LR".index(foot), u[:, k].double()
            t = travel(rel_pose(before[:, 1 - side], before[:, side]), c, rho(MODEL))
            left = torch.full((len(c),), side == 0)
            ok &= bool(((bound.g(c, left) <= 0) & (t >= STEP.travel[0]) & (t <= STEP.travel[1])).all())
            before = intended_pair(before, side, c)
    return ok


def end_pairs(orders, inc, draws):
    """Return each block's final sole pair in float64 as numpy."""
    _, final = as_commanded(orders, inc.double(), [None if u is None else u.double() for u in draws])
    return [f.numpy() for f in final]


def landings(orders, inc, draws):
    """Return every landed sole of every block in step order as ``[n, k, 3]`` float64."""
    after, _ = as_commanded(orders, inc.double(), [None if u is None else u.double() for u in draws])
    return torch.stack([after[j][:, k, "LR".index(f)] for j, order in enumerate(orders) for k, f in enumerate(order)], 1)


def in_trained_range(draws):
    """Return whether every command, mirrored to a left swing, is inside the controller's trained range."""
    u = torch.cat([d.reshape(-1, 3) for d in draws if d is not None]).double()
    u = torch.where(u[:, 1:2] < 0, u * MIRROR, u)
    lo = torch.tensor([-STEP.x_max, STEP.y_range[0], STEP.yaw_range[0]], dtype=torch.float64) - 1e-6
    hi = torch.tensor([STEP.x_max, STEP.y_range[1], STEP.yaw_range[1]], dtype=torch.float64) + 1e-6
    return bool(((u >= lo) & (u <= hi)).all())


def shared(scene):
    """Return a candidate's scene as the one scene every pair is tested in."""
    return scene[0][:1], scene[1]


def test_candidates_take_the_surviving_paths_in_turn():
    orders, inc = ("LR", "", "R"), incoming().repeat(22, 1, 1)[:64].double()
    pad = pad_at(64, (0.25, 0.35), (0.06, 0.06))
    reach = [lambda p: p[:, :, 0].mean(1) > 0.05, None, lambda p: p[:, :, 0].mean(1) > 0.10]
    scene = shared(pad)  # the plan search's set: two steps, a pick, one more step and a place
    stances = CandidateStances.start(inc[:1])
    for number, foot in enumerate("LR"):
        stances = stepped(stances, foot, 0, number, scene, MODEL)
    stances = stances.keep(reach[0](stances.pairs.numpy()))
    stances = stepped(entering(stances, scene, MODEL), "R", 0, 2, scene, MODEL)
    pool = stances.keep(reach[2](stances.pairs.numpy())).paths
    draws = draw_step_paths(orders, pool, 64, torch.device("cpu"))
    assert draws[1] is None and draws[0].shape == (64, 2, 3) and draws[2].shape == (64, 1, 3)
    assert draws[0].dtype == torch.float32 and len(pool) >= 64
    assert (draws[0][:, 0, 1] > 0).all() and (draws[0][:, 1, 1] < 0).all()  # a right swing is the mirror image
    assert legal64(orders, inc, draws) and in_trained_range(draws)
    ends = end_pairs(orders, inc, draws)
    assert reach[0](ends[0]).all() and reach[2](ends[2]).all()
    assert feet_clear(landings(orders, inc, draws), pad[0], pad[1], FOOT_HALF).all()
    whole = torch.cat([d.reshape(64, -1) for d in draws if d is not None], 1)
    assert len({tuple(row) for row in whole.tolist()}) == 64  # the pool has a whole path for each candidate


def test_a_small_pool_is_shared_by_turns():
    pool = torch.tensor([[[0.12, 0.20, 0.0]], [[0.24, 0.20, 0.0]], [[0.18, 0.28, 0.2618]]], dtype=torch.float64)
    draws = draw_step_paths(("L",), pool, 16, torch.device("cpu"))
    assert torch.allclose(draws[0][:, 0].double(), pool[torch.arange(16) % 3, 0], atol=1e-6)


def test_a_draw_can_start_further_down_the_pool():
    pool = torch.tensor([[[0.12, 0.20, 0.0]], [[0.24, 0.20, 0.0]], [[0.18, 0.28, 0.2618]]], dtype=torch.float64)
    draws = draw_step_paths(("L",), pool, 2, torch.device("cpu"), first=2)
    assert torch.allclose(draws[0][:, 0].double(), pool[[2, 0], 0], atol=1e-6)  # past the end it starts over


def test_an_empty_pool_raises_and_a_passed_deadline_stops_the_draw():
    cpu = torch.device("cpu")
    with pytest.raises(NoStartingPath):
        draw_step_paths(("L",), torch.zeros(0, 1, 3, dtype=torch.float64), 4, cpu)
    one = torch.tensor([[[0.12, 0.20, 0.0]]], dtype=torch.float64)
    with pytest.raises(TimeoutError):
        draw_step_paths(("L",), one, 4, cpu, deadline=monotonic() - 1.0)
