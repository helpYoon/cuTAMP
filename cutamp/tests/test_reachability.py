"""Geometric tests for the grasp-free, stance-conditioned hand map."""

import json

import numpy as np
import pytest

from cutamp.task_planning.reachability import ReachMap, _box_gaps_rows, canonical_stance, stance_key

HOME = np.array([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]])


def placed(soles, dx, dy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    moved = soles.copy()
    moved[:, :2] = soles[:, :2] @ np.array([[c, s], [-s, c]]) + [dx, dy]
    moved[:, 2] += yaw
    return moved


def test_stance_frames():
    destination = np.array([[0.33, 0.38, 0.0], [0.0, -0.1, 0.0]])  # the left sole 0.33 m ahead, 0.48 m to the left
    local, frame = canonical_stance(destination)
    np.testing.assert_allclose(frame, [0.165, 0.14, 0])
    assert stance_key(local) == stance_key(placed(destination, -2, 3, 3.9))
    turned = np.array([[0.0, 0.18, np.deg2rad(50)], [0.0, -0.1, np.deg2rad(70)]])
    assert np.rad2deg(canonical_stance(turned)[1][2]) == pytest.approx(60)


def test_map_roundtrip_keeps_one_cell_per_posture(tmp_path):
    atlas = ReachMap(0.02, metadata={"q_names": ["a", "b"]})
    atlas.add_stance(
        HOME,
        [
            dict(arm="left", posture="standing", points=[[0.091, 0.011, 0.301]]),
            dict(arm="left", posture="crouch_40", points=[[0.091, 0.011, 0.201], [0.092, 0.012, 0.202]]),
        ],
    )
    path = tmp_path / "map.npz"
    atlas.save(path)
    saved = ReachMap.load(path)
    assert saved.metadata == atlas.metadata
    standing, crouch = saved.layers(HOME, "left")
    assert (standing["posture"], crouch["posture"]) == ("standing", "crouch_40")
    assert set(crouch) == {"arm", "posture", "ijk"}
    assert len(crouch["ijk"]) == 1


def test_a_coarse_cell_is_in_exactly_when_a_fine_cell_inside_it_is():
    points = np.random.default_rng(0).uniform(-0.3, 0.3, (500, 3))  # both sides of the origin: cells nest by floor
    coarse, fine = ReachMap(0.03), ReachMap(0.015)
    for atlas in (coarse, fine):
        atlas.add_stance(HOME, [dict(arm="left", posture="grown", points=points)])
    (coarse,), (fine,) = coarse.layers(HOME, "left"), fine.layers(HOME, "left")
    assert {tuple(c) for c in coarse["ijk"]} == {tuple(c) for c in fine["ijk"] // 2}


def test_a_map_saved_with_postures_still_loads(tmp_path):
    ijk = np.array([[3, -4, 5]], dtype=np.int32)
    manifest = {"version": 1, "voxel_size": 0.015, "metadata": {"seed": 7},
                "stances": [{"soles": np.asarray(stance_key(HOME)).reshape(2, 3).tolist(), "layers": [["right", "standing"]]}]}
    path = tmp_path / "old.npz"
    np.savez_compressed(path, manifest=json.dumps(manifest), **{
        "0_0_ijk": ijk, "0_0_points": np.zeros((1, 3)), "0_0_q": np.zeros((1, 29)), "0_0_margin": np.zeros(1)})
    (layer,) = ReachMap.load(path).layers(HOME, "right")
    np.testing.assert_array_equal(layer["ijk"], ijk)


def test_rotated_cell_to_box_distance():
    # The cell [0, .1]^2 is centered .25 m short of the target on x. The closest
    # vertex of the rotated target is on the y=.05 line, at x=.3-.03*sqrt(2).
    (gap,) = _box_gaps_rows(np.array([[-0.25, 0.0, 0.0]]), np.array([0.03, 0.03, 0.05]), 0.05, np.array([np.pi / 4]))
    assert gap == pytest.approx(0.30 - 0.03 * np.sqrt(2) - 0.1)


def test_intersecting_boxes_with_no_vertex_inside_have_no_gap():
    (gap,) = _box_gaps_rows(np.zeros((1, 3)), np.array([0.125, 0.006, 0.04]), 0.05, np.array([0.6]))
    assert gap == 0


def test_failed_map_save_leaves_previous_map_loadable(tmp_path):
    atlas = ReachMap(0.02)
    path = tmp_path / "map.npz"
    atlas.save(path)
    atlas.metadata["unserializable"] = object()
    with pytest.raises(TypeError):
        atlas.save(path)
    assert ReachMap.load(path).metadata == {}
