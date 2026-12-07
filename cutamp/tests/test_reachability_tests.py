"""What the plan search asks about a stance: whether the hand-reach map reaches a target, and how far."""

import numpy as np
import pytest

from cutamp.robots.model import ComfortReach
from cutamp.robots.t1 import T1
from cutamp.task_planning import reachability_tests
from cutamp.task_planning.reachability import ReachMap, _box_gaps_rows, yaw_rotation, canonical_stance
from cutamp.task_planning.reachability_tests import (ReachabilityTests, TargetRegion, load_reachability_tests,
                                                     outside_distances, reach_distance)

HOME = ((0.0, 0.10, 0.0), (0.0, -0.10, 0.0))


def atlas(points=((0.005, 0.005, 0.505),), arm="left"):
    m = ReachMap(0.01, {"home_soles": HOME, "sole_box_m": [0.20, 0.08], "foot_height_m": 0.04366})
    m.add_stance(
        HOME,
        [
            {
                "arm": arm,
                "posture": "crouch",
                "points": points,
            }
        ],
    )
    return m


def target(x, **kwargs):
    return TargetRegion("left", (x, 0.005, 0.505), (0.004, 0.004, 0.004), **kwargs)


def test_reach_moves_with_the_stance():
    search = ReachabilityTests(atlas())  # the left hand reaches one cell at (0.005, 0.005, 0.505)
    stepped = ((0.12, 0.10, 0.0), (0.0, -0.10, 0.0))  # the stance frame is 0.06 m further forward
    assert search.reaches(np.array([HOME, stepped]), target(0.005)).tolist() == [True, False]
    assert search.reaches(np.array([HOME, stepped]), target(0.065)).tolist() == [False, True]


def test_yawed_voxels_keep_pose_and_do_not_fill_sampling_gaps():
    search = ReachabilityTests(atlas(points=((0.005, 0.005, 0.505), (0.155, 0.005, 0.505))))
    a = 0.731
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    feet = tuple((*((R @ np.array(s[:2])) + [0.43, 0.2]), a) for s in HOME)
    for x in (0.011, 0.08):
        query = TargetRegion("left", (x, 0.005, 0.505), (0.004, 0.006, 0.01), yaw=0.73)
        xy = R @ np.array(query.center[:2]) + [0.43, 0.2]
        moved = TargetRegion("left", (*xy, 0.505), query.size, yaw=0.73 + a)
        assert search.reaches(np.array([feet]), moved).tolist() == search.reaches(np.array([HOME]), query).tolist()
    assert not search.reaches(np.array([HOME]), target(0.08))[0]


def test_scene_pick_and_place_geometry_use_each_pose_once():
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    quat = Rotation.from_euler("z", 90.0, degrees=True).as_quat()[[3, 0, 1, 2]].tolist()
    obj = SimpleNamespace(
        pose=[1.0, 2.0, 0.2, *quat],
        get_trimesh_mesh=lambda: SimpleNamespace(bounds=np.array([[0.1, 0.1, 0.0], [0.3, 0.3, 0.4]])),
    )
    surface = SimpleNamespace(dims=[0.8, 0.6, 0.1], pose=[0.2, -0.4, 0.7, *quat])
    p = TargetRegion.pick("left", obj)
    np.testing.assert_allclose(p.center, [0.8, 2.2, 0.4])
    assert p.yaw == pytest.approx(np.pi / 2) and p.size == pytest.approx([0.2, 0.2, 0.4])
    assert p.coarse
    p = TargetRegion.place("right", obj, surface)
    assert p.center == pytest.approx([0.2, -0.4, 0.95]) and p.size == pytest.approx([0.8, 0.6, 0.4])
    assert p.yaw == pytest.approx(np.pi / 2)
    assert TargetRegion.place("left", obj, None).center is None
    cube = SimpleNamespace(dims=(0.1, 0.1, 0.1), pose=(0.0, 0.1, 0.05, 1, 0, 0, 0))
    assert not TargetRegion.pick("left", cube).coarse
    tilt = Rotation.from_euler("x", 20, degrees=True).as_quat()[[3, 0, 1, 2]].tolist()
    assert TargetRegion.place("left", obj, SimpleNamespace(dims=(1, 1, 0.02), pose=[0, 0, 0.5, *tilt])).center is None


def random_pairs(n, seed):
    """[n, 2, 3] stances within about 0.5 m of the test targets; the right sole 0.15-0.45 m to the left's right."""
    rng = np.random.default_rng(seed)
    yaw = rng.uniform(-np.pi, np.pi, n)
    left = np.c_[rng.uniform(-0.05, 0.95, n), rng.uniform(-0.5, 0.5, n), yaw]
    width = rng.uniform(0.15, 0.45, n)
    right = np.c_[left[:, :2] + width[:, None] * np.c_[np.sin(yaw), -np.cos(yaw)], yaw + rng.uniform(-0.6, 0.6, n)]
    return np.stack((left, right), axis=1)


def nearest(index, center, half, yaw):
    """The hand index's gap to a box, by a nearest-cell seed and a bounded search: the reference for ``reaches``."""
    if index.tree is None:
        return None
    half_cell = index.voxel / 2
    _, seed = index.tree.query(center)
    (upper,) = _box_gaps_rows(index.tree.data[seed : seed + 1] - center, half, half_cell, np.full(1, yaw))
    # Triangular inequality about the two centers. Cells outside this ball
    # cannot improve on the initially found cell-to-box distance.
    gap = upper
    if upper > 1e-12:
        radius = np.linalg.norm(half) + np.sqrt(3) * half_cell + upper + 1e-12
        ids = index.tree.query_ball_point(center, radius, return_sorted=True)
        gaps = _box_gaps_rows(index.tree.data[ids] - center, half, half_cell, np.full(len(ids), yaw))
        gap = float(gaps.min())
    return 0.0 if gap <= 1e-12 else gap


@pytest.mark.parametrize("target", [
    TargetRegion("left", (0.48, 0.18, 0.025), (0.05, 0.05, 0.05)),                   # a pick box
    TargetRegion("right", (0.45, -0.15, 0.03), (0.45, 0.45, 0.05)),                   # a 45 x 45 cm place surface
])
def test_reaches_matches_the_hand_index(target):
    search, _ = load_reachability_tests(T1)
    soles = random_pairs(2000, seed=0)  # [2000, 2, 3]: right sole 0.15-0.45 m to the right of the left, turns within 0.6 rad
    center, half = np.asarray(target.center), tuple(np.asarray(target.size) / 2)
    expected = []
    for feet in soles:  # the task planner's own per-stance test, ReachabilityTests.reaches
        _, frame = canonical_stance(feet)
        local = (*((center[:2] - frame[:2]) @ yaw_rotation(-frame[2])), center[2])
        gap = nearest(search.hands[target.arm], local, half, target.yaw - frame[2])
        expected.append(gap <= 1e-12)
    got = search.reaches(soles, target)
    assert got.dtype == bool and got.shape == (2000,)
    assert np.array_equal(got, np.array(expected))
    assert 0 < got.sum() < 2000  # both outcomes occur; widen or narrow random_pairs' spread if not


def test_a_wide_flat_target_is_answered_with_a_few_cells_per_stance(monkeypatch):
    # The first cell tried is the one deepest in the box's own proportions. The one nearest the box's middle is often
    # above a flat pad, and each such stance then tests every cell around the pad: hundreds of them.
    tested, real = [], reachability_tests._box_gaps_rows
    monkeypatch.setattr(reachability_tests, "_box_gaps_rows", lambda *a: tested.append(len(a[0])) or real(*a))
    search, _ = load_reachability_tests(T1)
    pad = TargetRegion("left", (0.55, 0.0, 0.035), (0.45, 0.45, 0.05))
    reached = search.reaches(random_pairs(2000, seed=0), pad)
    assert reached.any() and sum(tested) < 5 * len(reached), sum(tested) / len(reached)


def test_allowed_is_the_maps_reach_where_it_answers():
    search = ReachabilityTests(atlas(points=[(0.3, 0.005, 0.555)]))
    box = TargetRegion("left", (0.3, 0.0, 0.55), (0.1, 0.1, 0.1))
    pairs = np.array([HOME, [[0.5, 0.1, 0.0], [0.5, -0.1, 0.0]]])  # the second stands 0.5 m ahead: out of reach
    mask, answered = search.allowed(pairs, box)
    assert answered and mask.tolist() == [True, False] == search.reaches(pairs, box).tolist()
    mask, answered = search.allowed(pairs, TargetRegion("right", (0.3, 0.0, 0.55), (0.1, 0.1, 0.1)))
    assert not answered and mask.all()  # no map for the right hand: no answer, every pair passes
    mask, answered = search.allowed(pairs, TargetRegion("left", None, None))
    assert not answered and mask.all()  # unknown bounds: no answer


# ---- How far a pick or place reaches --------------------------------------------------------------------------------

def stances_at(*xs):
    """``HOME`` moved forward by each of ``xs`` metres: ``[k, 2, 3]``."""
    return np.array(HOME) + np.array([[[x, 0.0, 0.0]] for x in xs])


REGION = ComfortReach({"left": (0.0, 0.0, 1.0), "right": (0.0, 0.0, 1.0)}, 0.5)  # shoulders over the stance's middle


def test_a_place_may_use_any_spot_its_object_fits_on():
    from types import SimpleNamespace

    def box(*dims):
        return SimpleNamespace(dims=dims, pose=(0.5, 0.0, 0.0, 1, 0, 0, 0))

    pad = box(0.45, 0.30, 0.02)
    assert TargetRegion.place("left", box(0.10, 0.04, 0.2), pad).spots == pytest.approx((0.205, 0.13))  # any yaw: 0.02
    assert TargetRegion.place("left", box(0.50, 0.50, 0.2), pad).spots == (0.0, 0.0)
    assert TargetRegion.pick("left", pad).spots == (0.0, 0.0)


def test_the_distance_goes_to_the_nearest_spot():
    def distance(center, yaw=0.0):
        goal = TargetRegion("left", (*center, 0.5), (0.5, 0.3, 0.1), yaw=yaw, spots=(0.2, 0.1))
        return reach_distance(stances_at(0.0), goal, np.array([True]), REGION)

    assert distance((0.5, 0.0)) == pytest.approx(0.3)
    assert distance((0.5, 0.0), yaw=np.pi / 2) == pytest.approx(0.4)
    assert distance((0.5, 0.5)) == pytest.approx(0.5)  # the corner at (0.3, 0.4)
    assert distance((0.1, 0.05)) == 0.0


def test_the_distance_starts_at_the_acting_shoulder_of_a_turned_stance():
    quarter = np.pi / 2  # soles 0.2 m apart about (1, 2), facing +y: the left sole is on -x
    pair = np.array([[[0.9, 2.0, quarter], [1.1, 2.0, quarter]]])
    region = ComfortReach({"left": (0.05, 0.10, 1.0), "right": (0.05, -0.10, 1.0)}, 0.5)
    # 0.05 ahead is +y; the left shoulder is 0.10 to the left, at (0.9, 2.05), the right one at (1.1, 2.05).
    for arm, shoulder in (("left", (0.9, 2.05)), ("right", (1.1, 2.05))):
        goal = TargetRegion(arm, (0.8, 2.4, 0.5), (0.1, 0.1, 0.1))
        got = reach_distance(pair, goal, np.array([True]), region)
        assert got == pytest.approx(np.hypot(shoulder[0] - 0.8, shoulder[1] - 2.4), abs=1e-12)


def test_the_distance_is_from_the_nearest_stance_that_reaches():
    pairs, goal = stances_at(0.3, 0.2, 0.0), TargetRegion("left", (0.5, 0.0, 0.5), (0.1, 0.1, 0.1))  # 0.2, 0.3, 0.5 m
    assert reach_distance(pairs, goal, np.array([True, True, True]), REGION) == pytest.approx(0.2)
    assert reach_distance(pairs, goal, np.array([False, False, True]), REGION) == pytest.approx(0.5)


def test_without_a_region_a_box_or_a_stance_a_reach_has_no_distance():
    pairs, goal = stances_at(0.3, 0.0), TargetRegion("left", (0.5, 0.0, 0.5), (0.1, 0.1, 0.1))
    every, none = np.array([True, True]), np.array([False, False])
    for args in ((goal, every, None), (TargetRegion("left", None, None), every, REGION), (goal, none, REGION)):
        assert reach_distance(pairs, *args) is None


# ---- The charge: how far outside the comfort region (cutamp.task_planning.comfort) ----------------------------------

LOW = ComfortReach({"left": (0.0, 0.1, 1.0), "right": (0.0, -0.1, 1.0)}, 0.5, ankle_x=-0.04, low_top=0.62,
                   spots=((0.10, 0.40, 0.12, 0.10), (0.60, 0.46, 0.09, 0.08)))


def point(x, y, z=1.0, arm="left", **box):
    return TargetRegion(arm, (x, y, z), (0.1, 0.1, 0.1), **box)


def test_a_target_behind_the_stance_is_outside_by_its_distance_to_the_front():
    behind, ahead = point(-0.3, 0.05), point(0.3, 0.2)
    assert outside_distances(stances_at(0.0, 0.1), behind, LOW) == pytest.approx([0.3, 0.4], abs=1e-5)
    assert outside_distances(stances_at(0.0), ahead, LOW).tolist() == [0.0]
    # The reach distance is still to the shoulder: both targets are inside the sphere.
    assert reach_distance(stances_at(0.0), behind, np.array([True]), LOW) == pytest.approx(np.hypot(0.3, 0.05))
    assert reach_distance(stances_at(0.0), behind, np.array([True]), LOW) < LOW.allowance("left", 1.0)


def test_the_charge_is_measured_in_the_frame_of_a_turned_stance():
    quarter = np.pi / 2  # soles 0.2 m apart about (1, 2), facing +y: ahead is +y, the left side is -x
    pair = np.array([[[0.9, 2.0, quarter], [1.1, 2.0, quarter]]])
    assert outside_distances(pair, point(0.8, 2.3), LOW).tolist() == [0.0]  # 0.3 ahead, 0.2 to the left
    assert outside_distances(pair, point(0.95, 1.8), LOW) == pytest.approx([0.2], abs=1e-5)  # 0.2 behind
    assert outside_distances(pair, point(1.15, 2.2, arm="left"), LOW) == pytest.approx([0.15], abs=1e-5)  # the right's
    assert outside_distances(pair, point(1.15, 2.2, arm="right"), LOW).tolist() == [0.0]


def test_a_low_target_is_measured_to_the_low_spot():
    low = point(0.0, 0.1, z=0.10)  # under the left shoulder; the spot is 0.10 m about (0.36, 0.12)
    gap = np.hypot(0.36, 0.02)
    assert reach_distance(stances_at(0.0), low, np.array([True]), LOW) == pytest.approx(gap)
    assert outside_distances(stances_at(0.0, 0.3), low, LOW) == pytest.approx([gap - 0.10, np.hypot(0.66, 0.02) - 0.10],
                                                                              abs=1e-5)
    assert outside_distances(stances_at(-0.3), low, LOW).tolist() == [0.0]


def test_the_charge_is_zero_for_a_box_that_reaches_into_the_region():
    # A surface whose spots run from 0.6 to 1.0 m ahead: its near edge is beyond the slice (0.5 m), by 0.1 m.
    pad = point(0.8, 0.1, spots=(0.2, 0.1))
    assert outside_distances(stances_at(0.0, 0.2), pad, LOW) == pytest.approx([0.1, 0.0], abs=1e-5)
    turned = point(0.8, 0.1, spots=(0.1, 0.2), yaw=np.pi / 2)  # the same rectangle, its axes turned
    assert outside_distances(stances_at(0.0), turned, LOW) == pytest.approx([0.1], abs=1e-5)


def test_in_the_band_each_part_is_measured_to_its_own_nearest_spot():
    # At 0.55 m both parts exist: the slice (radius about 0.218) and the low spot (0.082 m about (0.414, 0.093)).
    pad = point(0.9, 0.1, z=0.55, spots=(0.3, 0.0))  # spots from 0.6 to 1.2 m ahead
    assert outside_distances(stances_at(0.0), pad, LOW) == pytest.approx(
        [np.hypot(0.6 - 0.414, 0.007) - 0.082], abs=1e-3)  # the spot's edge is nearer than the slice's (0.38)
    assert reach_distance(stances_at(0.0), pad, np.array([True]), LOW) == pytest.approx(np.hypot(0.6 - 0.414, 0.007),
                                                                                         abs=1e-3)


def test_without_a_region_or_a_box_there_is_no_charge():
    assert outside_distances(stances_at(0.0), point(0.3, 0.2), None) is None
    assert outside_distances(stances_at(0.0), TargetRegion("left", None, None), LOW) is None


def test_a_missing_map_is_not_built_and_the_error_names_the_command(tmp_path):
    from types import SimpleNamespace

    model = SimpleNamespace(robot="t2", step=SimpleNamespace(reach_map=tmp_path / "t2-nominal-hand-map.npz"))
    with pytest.raises(FileNotFoundError, match="builders.reach_map.reach_map build --robot t2"):
        load_reachability_tests(model)
    assert not model.step.reach_map.exists()
