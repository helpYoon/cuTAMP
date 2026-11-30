"""The T2's Revo2 hand as cuTAMP grasps with it: a whole-hand clamp, described to GraspGenX by two boxes in each
hand's gripper frame G (``robots/assets/t2_31dof/sweep_volume_{side}.json``, written by ``write_sweep_volume.py``)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import cutamp
from cutamp.tests.test_t2_31dof_assets import T2, _build_module, _module, _robot_yaml, _tools_module, needs_meshes

T1_SWEEP = Path(cutamp.__file__).parent / "robots/assets/t1_description/graspgenx/sweep_volume.json"
SIDES = ("left", "right")
# Each hand's open box as measured (write_sweep_volume.py), metres: extents and offset in its own G. The probes:
# X from the thumb pad's face to the index pad's, the nearest finger; Y across the outer edges of the pinky and index
# pads; Z from the pinky pad's low edge to the middle pad's high one. In mm, left: X -37.21 to 33.17, Y -33.16 to
# 32.21, Z 49.84 to 80.53; right (its Y the other way): X -37.91 to 33.17, Y -32.20 to 33.16, Z 49.86 to 80.55.
OPEN_BOX = {
    "left": ([0.0704, 0.0654, 0.0307], [-0.0020, -0.0005, 0.0652]),
    "right": ([0.0711, 0.0654, 0.0307], [-0.0024, 0.0005, 0.0652]),
}


def _sweep(side: str) -> dict:
    return json.loads((T2 / f"sweep_volume_{side}.json").read_text())


def hand_spheres_cpu(side: str) -> torch.Tensor:
    """``[n, 4]`` float32, x, y, z and radius: the spheres of ``side``'s hand links (the generator's HAND, from
    t2_31dof_spheres.yml) in its tool frame (the robot file's ``cutamp.tool_frames``), with the fingers locked in the
    open clamp (``LOCK_JOINTS``), placed by ``sphere_tools.link_pose`` on the CPU."""
    build, tools, robot = _build_module(), _tools_module(), _robot_yaml()
    spheres = yaml.safe_load((T2 / robot["robot_cfg"]["kinematics"]["collision_spheres"]).read_text())
    tool = np.linalg.inv(tools.link_pose(robot["cutamp"]["tool_frames"][side], build.LOCK_JOINTS))
    rows = []
    for name in build.HAND:
        link = f"{side}_{name}"
        pose = tool @ tools.link_pose(link, build.LOCK_JOINTS)
        rows += [[*(pose[:3, :3] @ s["center"] + pose[:3, 3]), s["radius"]]
                 for s in spheres["collision_spheres"][link]]
    return torch.tensor(rows, dtype=torch.float32)


def _depth_in_box(spheres: np.ndarray, extents, offset) -> np.ndarray:
    """``[n]``: how far each of ``spheres`` ``[n, 4]`` reaches into the box of ``extents`` centred at ``offset``, its
    radius less its centre's signed distance to the box (negative for a sphere clear of it)."""
    q = np.abs(spheres[:, :3] - offset) - np.asarray(extents) / 2
    signed = np.linalg.norm(np.clip(q, 0.0, None), axis=1) + np.minimum(q.max(axis=1), 0.0)
    return spheres[:, 3] - signed


@needs_meshes
@pytest.mark.parametrize("side", SIDES)
def test_stored_numbers_match_the_meshes(side):
    assert _sweep(side) == _module("write_sweep_volume").compute(side)


def test_g_sits_in_the_tool_frame_as_in_t1s_gripper_base():
    t1 = json.loads(T1_SWEEP.read_text())
    for side in SIDES:
        sv = _sweep(side)
        assert sv["base_from_G"] == t1["base_from_G"] == [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
        # T1's fields, the half shape named by its fraction and joint values; no gripper_type (GraspGenX's default)
        assert set(sv) == (set(t1) - {"theta_mid"}) | {"s_mid", "mid_clamp"}
    assert _sweep("left")["sha256"] != _sweep("right")["sha256"]              # each hand its own description


@pytest.mark.parametrize("side", SIDES)
def test_open_box_is_the_open_clamp(side):
    sv, build = _sweep(side), _build_module()
    root = build.build_urdf()
    g = build.grasp_frame(root, side) @ np.array(build.BASE_FROM_G, dtype=float)
    pads = (build.pad_points(root, side, build.OPEN_CLAMP) - g[:3, 3]) @ g[:3, :3]  # origins in G
    assert 0.05 < sv["extents_open"][0] < 0.0807        # wider than the 50 mm block; the faces lie inside the origins
    assert sv["extents_open"][1] > np.ptp(pads[1:, 1])  # at least the four finger pads' origins across
    assert sv["fingertip_depth"] == sv["offset_open"][2] > 0
    extents, offset = OPEN_BOX[side]
    np.testing.assert_allclose(sv["extents_open"], extents, atol=5e-4)
    np.testing.assert_allclose(sv["offset_open"], offset, atol=5e-4)


@pytest.mark.parametrize("side", SIDES)
def test_mid_box_is_half_the_gap(side):
    sv, build = _sweep(side), _build_module()
    assert abs(sv["extents_mid"][0] - sv["extents_open"][0] / 2) < 5e-4 and 0 < sv["s_mid"] < 1
    want = [o + sv["s_mid"] * (c - o) for o, c in zip(build.OPEN_CLAMP, build.CLOSED_CLAMP)]
    np.testing.assert_allclose(sv["mid_clamp"], want, atol=1e-12)


@needs_meshes
@pytest.mark.parametrize("side", SIDES)
def test_each_hands_pads_fill_its_own_boxes(side):     # Review Focus 4
    """Each hand is described by its own pads in its own G: its open box at the open clamp and its half-open box at
    its own half shape."""
    box, sv = _module("write_sweep_volume").box, _sweep(side)
    assert box(side, _build_module().OPEN_CLAMP) == (sv["extents_open"], sv["offset_open"])
    assert box(side, sv["mid_clamp"]) == (sv["extents_mid"], sv["offset_mid"])


@pytest.mark.parametrize("side", SIDES)
def test_open_clamp_spheres_leave_the_box_free(side):
    sv, tools = _sweep(side), _tools_module()
    g_from_tool = np.linalg.inv(np.array(sv["base_from_G"], dtype=float))   # a rotation about the tool's origin
    spheres = hand_spheres_cpu(side).double().numpy()
    in_g = np.column_stack([spheres[:, :3] @ g_from_tool[:3, :3].T, spheres[:, 3]])
    assert len(spheres) == 26
    depth = _depth_in_box(in_g, sv["extents_open"], sv["offset_open"])
    assert depth.max() <= tools.PAD_LIMIT, depth.max()
