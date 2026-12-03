"""What the plan search asks about a stance: whether the hand-reach map reaches a target, a sole on a pick object."""

import numpy as np
import pytest

from cutamp.robots.model import ComfortReach
from cutamp.robots.t1 import REAL_LEGS
from cutamp.task_planning import landing_options
from cutamp.task_planning.reachability import ReachMap, _box_gaps_rows, _rot, canonical_stance
from cutamp.task_planning.landing_options import LandingOptions, TargetRegion, comfortable, load_landing_options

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
    search = LandingOptions(atlas())  # the left hand reaches one cell at (0.005, 0.005, 0.505)
    stepped = ((0.12, 0.10, 0.0), (0.0, -0.10, 0.0))  # the stance frame is 0.06 m further forward
    assert search.reaches(np.array([HOME, stepped]), target(0.005)).tolist() == [True, False]
    assert search.reaches(np.array([HOME, stepped]), target(0.065)).tolist() == [False, True]


def test_only_objects_that_intersect_the_sole_height_band_block_a_landing():
    search = LandingOptions(atlas())
    for bottom, expected in ((0.006, ("L",)), (0.05, ()), (-0.08, ())):
        cube = TargetRegion("left", (0.0, 0.1, bottom + 0.025), (0.05,) * 3, solid_pick=True)
        assert search.blocked_feet(HOME, cube) == expected


def test_floor_pick_uses_oriented_sole_and_box_interiors():
    search = LandingOptions(atlas())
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
    search = LandingOptions(atlas(points=((0.005, 0.005, 0.505), (0.155, 0.005, 0.505))))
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
    assert p.coarse and not p.solid_pick
    p = TargetRegion.place("right", obj, surface)
    assert p.center == pytest.approx([0.2, -0.4, 0.95]) and p.size == pytest.approx([0.8, 0.6, 0.4])
    assert p.yaw == pytest.approx(np.pi / 2)
    assert TargetRegion.place("left", obj, None).center is None
    cube = SimpleNamespace(dims=(0.1, 0.1, 0.1), pose=(0.0, 0.1, 0.05, 1, 0, 0, 0))
    assert TargetRegion.pick("left", cube).solid_pick
    tilt = Rotation.from_euler("x", 20, degrees=True).as_quat()[[3, 0, 1, 2]].tolist()
    assert TargetRegion.place("left", obj, SimpleNamespace(dims=(1, 1, 0.02), pose=[0, 0, 0.5, *tilt])).center is None


def test_nominal_build_samples_one_stance_and_saves_the_growth(tmp_path, monkeypatch):
    """The builder draws at the home stance, grows those draws and saves the growth's cells, at the file's cell size."""
    import sys
    from types import SimpleNamespace

    from cutamp.scripts.build_reach_map import build_map

    sampled, postures = [], ["standing", "crouch"]

    class Sampler:
        home_soles = HOME

        def __init__(self, model, **kwargs):
            self.metadata = {"sole_box_m": [0.20, 0.08]}

        def map_stance(self, soles):
            sampled.append(soles.copy())
            return [{"arm": arm, "posture": posture, "points": np.array([[0.1, 0.2, 0.3]])}
                    for arm in ("left", "right") for posture in postures]

        def grow(self, soles, batches):
            np.testing.assert_array_equal(soles, sampled[-1])
            assert len(batches) == 4
            return [{"arm": arm, "posture": "grown", "points": np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.34]])}
                    for arm in ("left", "right")]

    monkeypatch.setitem(sys.modules, "cutamp.utils.reachability_fk",
                        SimpleNamespace(HandMapSampler=Sampler, GROWTH_VOXEL_M=0.015))
    path = tmp_path / "nominal.npz"
    build_map(path, REAL_LEGS, 10, 7, 0.03, "cuda")
    assert len(sampled) == 1
    saved = ReachMap.load(path)
    layer, = saved.layers(HOME, "right")
    assert layer["posture"] == "grown" and layer["ijk"].tolist() == [[3, 6, 10], [3, 6, 11]]
    postures.remove("crouch")
    with pytest.raises(RuntimeError, match="standing and crouching"):
        build_map(path, REAL_LEGS, 10, 7, 0.03, "cuda")
    for holes in (0.01, 0.02, -0.03):  # cells the growth's 1.5 cm ones do not fill
        with pytest.raises(ValueError, match="multiple"):
            build_map(path, REAL_LEGS, 10, 7, holes, "cuda")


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
    TargetRegion("left", (0.48, 0.18, 0.025), (0.05, 0.05, 0.05), solid_pick=True),   # a pick box
    TargetRegion("right", (0.45, -0.15, 0.03), (0.45, 0.45, 0.05)),                   # a 45 x 45 cm place surface
])
def test_reaches_matches_the_hand_index(target):
    search, _ = load_landing_options(REAL_LEGS)
    soles = random_pairs(2000, seed=0)  # [2000, 2, 3]: right sole 0.15-0.45 m to the right of the left, turns within 0.6 rad
    center, half = np.asarray(target.center), tuple(np.asarray(target.size) / 2)
    expected = []
    for feet in soles:  # the task planner's own per-stance test, LandingOptions.reaches
        _, frame = canonical_stance(feet)
        local = (*((center[:2] - frame[:2]) @ _rot(-frame[2])), center[2])
        gap = nearest(search.hands[target.arm], local, half, target.yaw - frame[2])
        expected.append(gap <= 1e-12)
    got = search.reaches(soles, target)
    assert got.dtype == bool and got.shape == (2000,)
    assert np.array_equal(got, np.array(expected))
    assert 0 < got.sum() < 2000  # both outcomes occur; widen or narrow random_pairs' spread if not


def test_a_wide_flat_target_is_answered_with_a_few_cells_per_stance(monkeypatch):
    # The first cell tried is the one deepest in the box's own proportions. The one nearest the box's middle is often
    # above a flat pad, and each such stance then tests every cell around the pad: hundreds of them.
    tested, real = [], landing_options._box_gaps_rows
    monkeypatch.setattr(landing_options, "_box_gaps_rows", lambda *a: tested.append(len(a[0])) or real(*a))
    search, _ = load_landing_options(REAL_LEGS)
    pad = TargetRegion("left", (0.55, 0.0, 0.035), (0.45, 0.45, 0.05))
    reached = search.reaches(random_pairs(2000, seed=0), pad)
    assert reached.any() and sum(tested) < 5 * len(reached), sum(tested) / len(reached)


def test_blocked_answers_blocked_feet_for_many_pairs():
    search = LandingOptions(atlas())
    cube = TargetRegion("left", (0.0, 0.1, 0.02), (0.05, 0.05, 0.04), solid_pick=True)
    pairs = np.array(HOME)[None] + np.random.default_rng(0).uniform(-0.15, 0.15, (200, 2, 3))
    expected = [bool(search.blocked_feet(pair, cube)) for pair in pairs]
    assert search.blocked(pairs, cube).tolist() == expected and 0 < sum(expected) < 200
    assert not search.blocked(pairs, TargetRegion("left", None, None)).any()


def test_allowed_joins_the_sole_rule_and_the_maps_reach():
    search = LandingOptions(atlas(points=[(0.3, 0.005, 0.555)]))
    box = TargetRegion("left", (0.3, 0.0, 0.55), (0.1, 0.1, 0.1), solid_pick=True)
    pairs = np.array([HOME, [[0.5, 0.1, 0.0], [0.5, -0.1, 0.0]]])  # the second stands 0.5 m ahead: out of reach
    mask, answered = search.allowed(pairs, box, pick=True)
    assert answered and mask.tolist() == [True, False] == search.reaches(pairs, box).tolist()
    mask, answered = search.allowed(pairs, TargetRegion("right", (0.3, 0.0, 0.55), (0.1, 0.1, 0.1)), pick=False)
    assert not answered and mask.all()  # no map for the right hand: no answer, every pair passes
    mask, answered = search.allowed(pairs, TargetRegion("left", None, None), pick=True)
    assert not answered and mask.all()  # unknown bounds: no answer and no sole rule
    low = TargetRegion("right", (0.0, 0.1, 0.02), (0.05, 0.05, 0.04), solid_pick=True)  # under the left sole at home
    mask, answered = search.allowed(pairs, low, pick=True)
    assert not answered and mask.tolist() == [False, True]  # the sole rule holds without a map answer
    assert search.allowed(pairs, low, pick=False)[0].all()  # a place has no sole rule


# ---- What a pick or place keeps inside the comfort line -----------------------------------------------------------

def stances_at(*xs):
    """``HOME`` moved forward by each of ``xs`` metres: ``[k, 2, 3]``."""
    return np.array(HOME) + np.array([[[x, 0.0, 0.0]] for x in xs])


def line_at(metres):
    """A comfort line at ``metres``, both shoulders over the stance's middle."""
    return ComfortReach({"left": (0.0, 0.0), "right": (0.0, 0.0)}, metres)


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
        return comfortable(stances_at(0.0), goal, np.array([True]), line_at(0.35))[1]

    assert distance((0.5, 0.0)) == pytest.approx(0.3)
    assert distance((0.5, 0.0), yaw=np.pi / 2) == pytest.approx(0.4)
    assert distance((0.5, 0.5)) == pytest.approx(0.5)  # the corner at (0.3, 0.4)
    assert distance((0.1, 0.05)) == 0.0


def test_the_distance_starts_at_the_acting_shoulder_of_a_turned_stance():
    quarter = np.pi / 2  # soles 0.2 m apart about (1, 2), facing +y: the left sole is on -x
    pair = np.array([[[0.9, 2.0, quarter], [1.1, 2.0, quarter]]])
    line = ComfortReach({"left": (0.05, 0.10), "right": (0.05, -0.10)}, 0.35)
    # 0.05 ahead is +y; the left shoulder is 0.10 to the left, at (0.9, 2.05), the right one at (1.1, 2.05).
    for arm, shoulder in (("left", (0.9, 2.05)), ("right", (1.1, 2.05))):
        goal = TargetRegion(arm, (0.8, 2.4, 0.5), (0.1, 0.1, 0.1))
        got = comfortable(pair, goal, np.array([True]), line)[1]
        assert got == pytest.approx(np.hypot(shoulder[0] - 0.8, shoulder[1] - 2.4), abs=1e-12)


def test_the_comfortable_landings_are_kept_where_there_are_any():
    pairs, goal = stances_at(0.3, 0.2, 0.0), TargetRegion("left", (0.5, 0.0, 0.5), (0.1, 0.1, 0.1))  # 0.2, 0.3, 0.5 m

    def kept(metres, mask=(True, True, True)):
        out, distance = comfortable(pairs, goal, np.array(mask), line_at(metres))
        return out.tolist(), pytest.approx(distance)

    assert kept(0.35) == ([True, True, False], 0.2)
    assert kept(0.10) == ([True, True, True], 0.2)  # none is inside the line
    assert kept(0.35, (False, False, True)) == ([False, False, True], 0.5)  # only stances that reach count


def test_without_a_line_a_box_or_a_landing_nothing_is_dropped():
    pairs, goal = stances_at(0.3, 0.0), TargetRegion("left", (0.5, 0.0, 0.5), (0.1, 0.1, 0.1))
    every, none = np.array([True, True]), np.array([False, False])
    for args in ((goal, every, None), (TargetRegion("left", None, None), every, line_at(0.35)),
                 (goal, none, line_at(0.35))):
        mask, distance = comfortable(pairs, *args)
        assert mask is args[1] and distance is None
