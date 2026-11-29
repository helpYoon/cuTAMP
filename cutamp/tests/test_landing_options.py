"""What the plan search asks about a stance: the hand-reach map's reach miss and a sole on a pick object."""


import numpy as np
import pytest

from cutamp.reachability import (ReachMap, _box_gaps, _box_gaps_rows, _rot, apply_command, canonical_stance,
                                 endpoint_orders)
from cutamp.task_planning.landing_options import (LandingOptions, TargetRegion, _tuples,
                                                  load_landing_options)

HOME = ((0.0, 0.10, 0.0), (0.0, -0.10, 0.0))
FWD = (0.12, 0.20, 0.0)


def test_stances_with_identical_frames_reuse_the_same_hand_map_query(monkeypatch):
    from cutamp.task_planning import landing_options

    calls = []
    box_gaps = landing_options._box_gaps
    def measured(*args):
        calls.append(1)
        return box_gaps(*args)
    monkeypatch.setattr(landing_options, "_box_gaps", measured)
    search = LandingOptions(atlas(), commands=())
    region = target(0.005)
    home = search.reach_miss(region, HOME)
    initial_count = len(calls)
    widened = ((0.0, 0.12, 0.0), (0.0, -0.12, 0.0))
    assert search.reach_miss(region, widened) == home == 0
    assert len(calls) == initial_count > 0
    search.reach_miss(target(0.065), widened)
    assert len(calls) > initial_count


def atlas(points=((0.005, 0.005, 0.505),), arm="left"):
    m = ReachMap(0.01, {"home_soles": HOME, "sole_box_m": [0.20, 0.08]})
    m.add_stance(
        HOME,
        [
            {
                "arm": arm,
                "posture": "crouch",
                "points": points,
                "q": [[42.0]] * len(points),
                "margin": [0.06] * len(points),
            }
        ],
    )
    return m


def target(x, **kwargs):
    return TargetRegion("left", (x, 0.005, 0.505), (0.004, 0.004, 0.004), **kwargs)


def test_the_reach_miss_moves_with_the_stance_and_has_no_answer_without_a_map_or_bounds():
    search = LandingOptions(atlas(), commands=())  # the left hand reaches one cell at (0.005, 0.005, 0.505)
    assert search.reach_miss(target(0.005), HOME) == 0
    assert search.reach_miss(target(0.065), HOME) == pytest.approx(0.053)  # box edge 0.063, cell edge 0.010
    stepped = _tuples(apply_command(HOME, "L", FWD))  # the stance frame moves 0.06 m forward
    assert search.reach_miss(target(0.065), stepped) == 0
    assert search.reach_miss(TargetRegion("left", None, None), HOME) is None
    assert search.reach_miss(TargetRegion("right", (0.0, 0.0, 0.5), (0.01, 0.01, 0.01)), HOME) is None  # no right map


def test_only_objects_that_intersect_the_sole_height_band_block_a_landing():
    search = LandingOptions(atlas(), commands=())
    for bottom, expected in ((0.006, ("L",)), (0.05, ()), (-0.08, ())):
        cube = TargetRegion("left", (0.0, 0.1, bottom + 0.025), (0.05,) * 3, solid_pick=True)
        assert search.blocked_feet(HOME, cube) == expected


def test_floor_pick_uses_oriented_sole_and_box_interiors():
    search = LandingOptions(atlas(), commands=())
    # A thin box crosses the thin left sole at right angles without containing any
    # of its vertices. Translating by .11 m leaves only an edge in contact.
    for shift, expected in ((0, ("L",)), (0.11, ())):
        for angle in (0, 0.73):
            c, s = np.cos(angle), np.sin(angle)
            turn = np.array([[c, s], [-s, c]])
            feet = tuple((*(np.array(sole[:2]) @ turn + (0.3, 0.4)), sole[2] + angle) for sole in HOME)
            xy = np.array([shift, 0.1]) @ turn + (0.3, 0.4)
            cube = TargetRegion("left", (*xy, 0.025), (0.12, 0.02, 0.05), yaw=angle + np.pi / 2, solid_pick=True)
            assert search.blocked_feet(feet, cube) == expected


def test_yawed_voxels_keep_pose_and_do_not_fill_sampling_gaps():
    search = LandingOptions(atlas(points=((0.005, 0.005, 0.505), (0.155, 0.005, 0.505))), commands=())
    a = 0.731
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    feet = tuple((*((R @ np.array(s[:2])) + [0.43, 0.2]), a) for s in HOME)
    for x in (0.011, 0.08):
        query = TargetRegion("left", (x, 0.005, 0.505), (0.004, 0.006, 0.01), yaw=0.73)
        xy = R @ np.array(query.center[:2]) + [0.43, 0.2]
        moved = TargetRegion("left", (*xy, 0.505), query.size, yaw=0.73 + a)
        assert search.reach_miss(moved, feet) == pytest.approx(search.reach_miss(query, HOME), abs=1e-12)
    assert search.reach_miss(target(0.08), HOME) > 0


def test_saved_low_pick_matches_geometric_counts():
    search, _ = load_landing_options()
    pick = TargetRegion("left", (0.48, 0.18, 0.025), (0.05, 0.05, 0.05), solid_pick=True)
    # Every legal landing of the menu from the home stance, by foot order, that is off the object and in reach.
    reaching = [sum(not search.blocked_feet(feet, pick) and search.reach_miss(pick, feet) == 0 for feet in landings)
                for landings in endpoint_orders(search.home).values()]
    assert reaching == [0, 4, 4, 20, 20]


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
    assert p.coarse and not p.solid_pick
    p = TargetRegion.place("right", obj, surface)
    assert p.center == pytest.approx([0.2, -0.4, 0.95]) and p.size == pytest.approx([0.8, 0.6, 0.4])
    assert p.yaw == pytest.approx(np.pi / 2)
    assert TargetRegion.place("left", obj, None).center is None
    cube = SimpleNamespace(dims=(0.1, 0.1, 0.1), pose=(0.0, 0.1, 0.05, 1, 0, 0, 0))
    assert TargetRegion.pick("left", cube).solid_pick
    tilt = Rotation.from_euler("x", 20, degrees=True).as_quat()[[3, 0, 1, 2]].tolist()
    assert TargetRegion.place("left", obj, SimpleNamespace(dims=(1, 1, 0.02), pose=[0, 0, 0.5, *tilt])).center is None


def test_nominal_build_samples_one_stance_for_both_arms_and_crouch(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from cutamp.scripts.t1_reachability import build_map

    sampled = []

    class Sampler:
        home_soles = HOME

        def __init__(self, **kwargs):
            self.metadata = {"sole_box_m": [0.20, 0.08]}

        def map_stance(self, soles):
            sampled.append(soles.copy())
            return [
                {"arm": arm, "posture": posture, "points": [[0.1, 0.2, 0.3]], "q": [[0.1]], "margin": [0.06]}
                for arm in ("left", "right")
                for posture in ("standing", "crouch")
            ]

    monkeypatch.setitem(sys.modules, "cutamp.utils.reachability_fk", SimpleNamespace(T1MapSampler=Sampler))
    path = tmp_path / "nominal.npz"
    build_map(path, 10, 7, 0.015, "cuda", nominal_only=True)
    assert len(sampled) == 1
    saved = ReachMap.load(path)
    assert [r["posture"] for r in saved.layers(HOME, "right")] == ["standing", "crouch"]
    assert saved.metadata["nominal_only"] is True


def random_pairs(n, seed):
    """[n, 2, 3] stances within about 0.5 m of the test targets; the right sole 0.15-0.45 m to the left's right."""
    rng = np.random.default_rng(seed)
    yaw = rng.uniform(-np.pi, np.pi, n)
    left = np.c_[rng.uniform(-0.05, 0.95, n), rng.uniform(-0.5, 0.5, n), yaw]
    width = rng.uniform(0.15, 0.45, n)
    right = np.c_[left[:, :2] + width[:, None] * np.c_[np.sin(yaw), -np.cos(yaw)], yaw + rng.uniform(-0.6, 0.6, n)]
    return np.stack((left, right), axis=1)


def test_box_gaps_rows_match_the_scalar_gaps():
    rng = np.random.default_rng(0)
    rel = rng.uniform(-0.4, 0.4, (500, 3))
    yaw = np.r_[rng.uniform(-np.pi, np.pi, 494), 0.0, np.pi / 2, -np.pi / 2, np.pi, 1e-13, -np.pi / 4]
    half = np.array([0.225, 0.225, 0.025])
    rows = _box_gaps_rows(rel, half, 0.0125, yaw)
    scalar = np.array([_box_gaps(r[None], half, 0.0125, y)[0] for r, y in zip(rel, yaw)])
    np.testing.assert_allclose(rows, scalar, rtol=0, atol=1e-15)


@pytest.mark.parametrize("target", [
    TargetRegion("left", (0.48, 0.18, 0.025), (0.05, 0.05, 0.05), solid_pick=True),   # a pick box
    TargetRegion("right", (0.45, -0.15, 0.03), (0.45, 0.45, 0.05)),                   # a 45 x 45 cm place surface
])
def test_reaches_matches_the_hand_index(target):
    search, _ = load_landing_options()
    soles = random_pairs(2000, seed=0)  # [2000, 2, 3]: right sole 0.15-0.45 m to the right of the left, turns within 0.6 rad
    center, half = np.asarray(target.center), tuple(np.asarray(target.size) / 2)
    expected = []
    for feet in soles:  # the task planner's own per-stance test, LandingOptions.reaches
        _, frame = canonical_stance(feet)
        local = (*((center[:2] - frame[:2]) @ _rot(-frame[2])), center[2])
        gap = search.hands[target.arm].nearest(local, half, target.yaw - frame[2])
        expected.append(gap <= 1e-12)
    got = search.reaches(soles, target)
    assert got.dtype == bool and got.shape == (2000,)
    assert np.array_equal(got, np.array(expected))
    assert 0 < got.sum() < 2000  # both outcomes occur; widen or narrow random_pairs' spread if not
