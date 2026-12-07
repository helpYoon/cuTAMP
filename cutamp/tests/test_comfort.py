"""The comfort measure: horizontal metres from a hand target to the comfort region of a stance."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from cutamp.robots.model import ComfortReach
from cutamp.task_planning.comfort import centre_distance, in_stance, outside
from cutamp.task_planning.reachability import stance_frame, yaw_rotation

R = ComfortReach({"left": (0.0, 0.1, 1.0), "right": (0.0, -0.1, 1.0)}, 0.5, ankle_x=-0.04, low_top=0.62,
                 spots=((0.10, 0.40, 0.12, 0.10), (0.60, 0.46, 0.09, 0.08)))
TURNED = replace(R, turn=math.radians(20.0))
HEIGHTS = (1.0, 0.75, 0.55, 0.35, 1.6)  # the shoulder's, a slice, the band with both parts, the low part only, above


def one(region, arm, xy, z):
    return float(outside(region, arm, np.array([xy], dtype=float), z)[0])


def targets(k=400, seed=0):
    return np.random.default_rng(seed).uniform(-1.0, 1.0, (k, 2))


# ---- The arm-alone part ---------------------------------------------------------------------------------------------

def test_inside_the_front_the_measure_is_zero():
    assert one(R, "left", (0.3, 0.2), 1.0) == 0.0


def test_behind_the_shoulder_line_is_outside():
    assert one(R, "left", (-0.2, 0.05), 1.0) == pytest.approx(0.2, abs=1e-5)


def test_across_the_midline_is_outside():
    assert one(R, "left", (0.2, -0.15), 1.0) == pytest.approx(0.15, abs=1e-5)


def test_past_45_degrees_to_the_reaching_side_is_outside():
    assert one(R, "left", (0.1, 0.5), 1.0) == pytest.approx(0.3 / math.sqrt(2), abs=1e-5)


def test_beyond_the_slice_the_measure_is_the_gap_to_the_arc():
    assert one(R, "left", (0.8, 0.2), 1.0) == pytest.approx(math.hypot(0.8, 0.1) - 0.5, abs=1e-5)


def test_the_right_arm_is_the_left_mirrored():
    for region in (R, TURNED):
        for z in HEIGHTS:
            p = targets()
            assert outside(region, "right", p * [1.0, -1.0], z) == pytest.approx(outside(region, "left", p, z))


@pytest.mark.parametrize("region", [R, TURNED])
def test_above_the_sphere_the_measure_is_the_distance_to_the_shoulder(region):
    assert one(R, "left", (0.3, 0.5), 1.6) == pytest.approx(math.hypot(0.3, 0.4), abs=1e-5)
    assert one(region, "left", (0.0, 0.1), 1.6) == pytest.approx(0.0, abs=1e-5)


# ---- The low part ---------------------------------------------------------------------------------------------------

def test_below_the_sphere_the_low_spot_is_the_region():
    assert one(R, "left", (0.40, 0.15), 0.10) == 0.0  # within 0.10 of (-0.04 + 0.40, 0.12)
    assert one(R, "left", (0.0, 0.1), 0.10) == pytest.approx(math.hypot(0.36, 0.02) - 0.10, abs=1e-5)  # the shoulder's
    assert one(R, "right", (0.36, -0.42), 0.10) == pytest.approx(0.20, abs=1e-5)  # the right arm's is mirrored


def test_between_the_two_tasks_the_spot_is_interpolated():
    assert one(R, "left", (0.39 + 0.09 + 0.05, 0.105), 0.35) == pytest.approx(0.05, abs=1e-5)  # half-way: 0.39, 0.105, 0.09
    assert one(R, "left", (0.39, 0.105 + 0.08), 0.35) == 0.0


def test_in_the_band_both_parts_count_the_nearer_wins():
    slice_radius = math.sqrt(0.5 ** 2 - 0.45 ** 2)  # about 0.218
    assert one(R, "left", (0.1, 0.1), 0.55) == 0.0  # in the slice, not in the spot
    assert one(R, "left", (0.42, 0.093), 0.55) == 0.0  # in the spot (0.414, 0.093, radius 0.082), not in the slice
    assert one(R, "left", (0.30, 0.1), 0.55) == pytest.approx(  # between them: the nearer of the two
        min(0.30 - slice_radius, math.hypot(0.414 - 0.30, 0.007) - 0.082), abs=1e-5)


def test_above_the_low_parts_top_only_the_slice_counts():
    gap = math.hypot(0.42, 0.01) - math.sqrt(0.5 ** 2 - 0.37 ** 2)  # in the spot's place, but above low_top 0.62
    assert one(R, "left", (0.42, 0.09), 0.63) == pytest.approx(gap, abs=1e-5)
    assert one(R, "left", (0.42, 0.09), 0.62) == 0.0


def test_a_region_without_spots_has_no_low_part():
    bare = ComfortReach(R.shoulders, R.radius)
    assert one(bare, "left", (0.36, 0.12), 0.10) == pytest.approx(math.hypot(0.36, 0.02), abs=1e-5)  # to the shoulder
    assert outside(bare, "left", targets(), 1.0) == pytest.approx(outside(R, "left", targets(), 1.0))


# ---- The waist turn -------------------------------------------------------------------------------------------------

def test_a_comfortable_waist_turn_makes_a_side_target_inside():
    side = (0.3 * math.cos(math.radians(60)), 0.1 + 0.3 * math.sin(math.radians(60)))  # 60 degrees to the reaching side
    assert one(R, "left", side, 1.0) > 0.05
    assert one(TURNED, "left", side, 1.0) == 0.0


def test_a_target_behind_stays_outside_with_the_waist_turn():
    assert one(TURNED, "left", (-0.3, 0.1), 1.0) > 0.15


def test_the_swept_measure_is_the_least_over_the_turns():
    p = targets()
    least = np.full(len(p), np.inf)
    for t in np.radians(np.arange(-20.0, 20.01, 0.5)):
        least = np.minimum(least, outside(R, "left", p @ yaw_rotation(t), 1.0))  # the target turned by -t
    assert np.abs(outside(TURNED, "left", p, 1.0) - least).max() < 5e-3


def test_the_low_part_is_not_swept():
    p = targets()
    assert outside(TURNED, "left", p, 0.10) == pytest.approx(outside(R, "left", p, 0.10))


# ---- Against the region drawn point by point ------------------------------------------------------------------------

def region_points(region, z, step=0.004):
    """The left arm's region at height ``z`` as a dense set of points of the stance frame."""
    sx, sy, sz = region.shoulders["left"]
    a = math.sqrt(max(region.radius ** 2 - (sz - z) ** 2, 0.0))
    low = bool(region.spots) and z <= region.low_top
    parts = []
    if a > 0 or not low:
        grid = np.arange(-a, a + step, step)
        x, y = [v.ravel() for v in np.meshgrid(grid, grid)]
        y = y + sy
        keep = (x >= 0) & (y >= 0) & (y - sy <= x) & (x ** 2 + (y - sy) ** 2 <= a ** 2)
        part = np.vstack([np.stack([x[keep] + sx, y[keep]], 1), [[sx, sy]]])
        turns = np.arange(-region.turn, region.turn + 1e-9, math.radians(0.25)) if region.turn else [0.0]
        parts += [part @ yaw_rotation(-t) for t in turns]  # the part turned by t
    if low:
        (z0, *lo), (z1, *hi) = region.spots
        ahead, side, radius = np.array(lo) + np.clip((z - z0) / (z1 - z0), 0, 1) * (np.array(hi) - np.array(lo))
        grid = np.arange(-radius, radius + step, step)
        x, y = [v.ravel() for v in np.meshgrid(grid, grid)]
        keep = x ** 2 + y ** 2 <= radius ** 2
        parts.append(np.stack([x[keep] + region.ankle_x + ahead, y[keep] + side], 1))
    return np.vstack(parts)


@pytest.mark.parametrize("region", [R, TURNED])
@pytest.mark.parametrize("z", HEIGHTS)
def test_the_measure_matches_a_brute_force_of_the_region(region, z):
    p = targets()
    nearest = cKDTree(region_points(region, z)).query(p)[0]
    assert np.abs(outside(region, "left", p, z) - nearest).max() < 5e-3


# ---- numpy and torch, the centres, the frame ------------------------------------------------------------------------

@pytest.mark.parametrize("region", [R, TURNED])
def test_numpy_and_torch_agree_and_torch_has_a_gradient(region):
    for z in HEIGHTS:
        p = targets()
        t = torch.tensor(p, dtype=torch.float64, requires_grad=True)
        value = outside(region, "left", t, z, xp=torch)
        assert value.detach().numpy() == pytest.approx(outside(region, "left", p, z), abs=1e-6)
        (grad,) = torch.autograd.grad(value.sum(), t)
        assert torch.isfinite(grad).all()
        away = value.detach() > 1e-3
        assert away.any() and (grad[away].norm(dim=1) > 0.5).all()  # a metre of target is about a metre of measure
        assert (grad[value.detach() == 0] == 0).all()


def test_the_measure_takes_a_height_per_target():
    p = targets(5)
    z = np.array(HEIGHTS)
    each = [one(R, "left", p[i], z[i]) for i in range(5)]
    assert outside(R, "left", p, z) == pytest.approx(each)
    assert outside(R, "left", torch.tensor(p), torch.tensor(z), xp=torch).numpy() == pytest.approx(each, abs=1e-6)


def test_the_centre_distance_is_never_less_than_the_measure():
    for z in HEIGHTS:
        p = targets()
        assert (centre_distance(R, "left", p, z) >= outside(R, "left", p, z) - 1e-9).all()


def test_the_centre_distance_is_to_the_nearest_centre_that_exists():
    def centre(xy, z, region=R):
        return float(centre_distance(region, "left", np.array([xy], dtype=float), z)[0])

    assert centre((0.3, 0.5), 1.0) == pytest.approx(math.hypot(0.3, 0.4))  # the shoulder's alone
    assert centre((0.0, 0.1), 0.10) == pytest.approx(math.hypot(0.36, 0.02))  # the low spot's alone
    assert centre((0.0, 0.1), 0.55) == pytest.approx(0.0, abs=1e-6)  # both: the nearer
    assert centre((0.414, 0.093), 0.55) == pytest.approx(0.0, abs=1e-6)
    assert centre((0.3, 0.5), 1.6) == pytest.approx(math.hypot(0.3, 0.4))  # neither: the shoulder's
    assert centre((0.3, 0.5), 1.0, TURNED) == pytest.approx(math.hypot(0.3, 0.4))  # the centres are not swept


def test_in_stance_matches_stance_frame():
    rng = np.random.default_rng(1)
    pairs = rng.uniform(-1.0, 1.0, (50, 2, 3))
    pairs[:, :, 2] = rng.uniform(-3.0, 3.0, (50, 2))
    xy = rng.uniform(-2.0, 2.0, (50, 2))
    frames = stance_frame(pairs.copy())
    want = np.stack([(xy[i] - frames[i, :2]) @ yaw_rotation(-frames[i, 2]) for i in range(50)])
    assert in_stance(pairs, xy) == pytest.approx(want)
    t = torch.tensor(pairs, requires_grad=True)
    local = in_stance(t, torch.tensor(xy), xp=torch)
    assert local.detach().numpy() == pytest.approx(want)
    assert torch.autograd.grad(local.sum(), t)[0].abs().sum() > 0  # the feet move the target in their frame


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_measure_and_its_gradient_replay_in_a_recorded_cuda_graph():
    """The optimizer's step is recorded as a CUDA graph: the measure must replay on new targets and heights."""
    def draw(seed):
        p = torch.tensor(targets(64, seed), device="cuda", dtype=torch.float32)
        return p, torch.tensor(np.random.default_rng(seed).uniform(0.0, 1.7, 64), device="cuda", dtype=torch.float32)

    def measure(p, z):
        value = outside(TURNED, "left", p, z, xp=torch)
        return value, torch.autograd.grad(value.sum(), p)[0]

    p, z = draw(0)
    p.requires_grad_()
    for _ in range(3):  # warm up before recording
        measure(p, z)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        value, grad = measure(p, z)
    new_p, new_z = draw(1)
    with torch.no_grad():
        p.copy_(new_p)
        z.copy_(new_z)
    graph.replay()
    want, want_grad = measure(new_p.requires_grad_(), new_z)
    torch.testing.assert_close(value, want)
    torch.testing.assert_close(grad, want_grad)
    assert want.max() > 0.1 and want_grad.abs().max() > 0.5
