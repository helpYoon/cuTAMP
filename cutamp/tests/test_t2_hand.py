"""The T2's Revo2 hand as cuTAMP grasps with it: a whole-hand clamp, described to GraspGenX by two boxes in its
gripper frame G (``robots/assets/t2_31dof/sweep_volume.json``, written by ``write_sweep_volume.py``)."""

import json
from pathlib import Path

import numpy as np
import torch
import yaml

import cutamp
from cutamp.tests.test_t2_31dof_assets import T2, _build_module, _module, _robot_yaml, _tools_module, needs_meshes

T1_SWEEP = Path(cutamp.__file__).parent / "robots/assets/t1_description/graspgenx/sweep_volume.json"


def _sweep() -> dict:
    return json.loads((T2 / "sweep_volume.json").read_text())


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
def test_stored_numbers_match_the_meshes():
    assert _sweep() == _module("write_sweep_volume").compute()


def test_g_sits_in_the_tool_frame_as_in_t1s_gripper_base():
    assert _sweep()["base_from_G"] == [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
    assert _sweep()["base_from_G"] == json.loads(T1_SWEEP.read_text())["base_from_G"]
    assert "gripper_type" not in _sweep()                                    # GraspGenX's default, as for T1


def test_open_box_is_the_open_clamp():
    sv, build = _sweep(), _build_module()
    g = build.grasp_frame(build.build_urdf(), "left") @ np.array(build.BASE_FROM_G, dtype=float)
    pads = (build.pad_points(build.build_urdf(), "left", build.OPEN_CLAMP) - g[:3, 3]) @ g[:3, :3]  # origins in G
    assert 0.05 < sv["extents_open"][0] < 0.0807        # wider than the 50 mm block; the faces lie inside the origins
    assert sv["extents_open"][1] > np.ptp(pads[1:, 1])  # at least the four finger pads' origins across
    assert sv["fingertip_depth"] == sv["offset_open"][2] > 0
    # Review Focus 4, the premise of the right hand's grasp frame: the box is nearer centred across the fingers than
    # along the closing axis, so the right frame reverses the across axis, which moves the box the less of the two.
    assert abs(sv["offset_open"][1]) < abs(sv["offset_open"][0]), (
        "the open box is no longer nearer centred across the fingers than along the closing axis: the right hand's "
        "grasp frame reverses the wrong axis (build_planner_model.grasp_frame)")
    # probes: X from the thumb pad's face (-37.21 mm) to the index pad's (33.17), the nearest finger; Y from the pinky
    # pad's outer edge (-33.16) to the index pad's (32.21); Z from the pinky pad's low edge (49.84) to the middle's (80.53)
    np.testing.assert_allclose(sv["extents_open"], [0.0704, 0.0654, 0.0307], atol=5e-4)
    np.testing.assert_allclose(sv["offset_open"], [-0.0020, -0.0005, 0.0652], atol=5e-4)


def test_mid_box_is_half_the_gap():
    sv, build = _sweep(), _build_module()
    assert abs(sv["extents_mid"][0] - sv["extents_open"][0] / 2) < 5e-4 and 0 < sv["s_mid"] < 1
    want = [o + sv["s_mid"] * (c - o) for o, c in zip(build.OPEN_CLAMP, build.CLOSED_CLAMP)]
    np.testing.assert_allclose(sv["mid_clamp"], want, atol=1e-12)


@needs_meshes
def test_right_hand_pads_fill_the_same_box():          # Review Focus 4
    """The right hand is given the left hand's box. Its own pads, in its own G (the left's mirrored with Y reversed),
    make the left's box with Y reversed, to Booster's ~1 mm between the hands; so its box is off the described one by
    about twice the across offset (0.96 mm measured)."""
    extents, offset = _module("write_sweep_volume").box("right", _build_module().OPEN_CLAMP)
    sv = _sweep()
    assert np.abs(np.subtract(extents, sv["extents_open"])).max() < 0.002
    assert np.abs(np.subtract(offset, np.multiply(sv["offset_open"], [1, -1, 1]))).max() < 0.002
    assert np.abs(np.subtract(offset, sv["offset_open"])).max() < 0.0015


def test_open_clamp_spheres_leave_the_box_free():
    sv, tools = _sweep(), _tools_module()
    g_from_tool = np.linalg.inv(np.array(sv["base_from_G"], dtype=float))   # a rotation about the tool's origin
    for side in ("left", "right"):
        spheres = hand_spheres_cpu(side).double().numpy()
        in_g = np.column_stack([spheres[:, :3] @ g_from_tool[:3, :3].T, spheres[:, 3]])
        assert len(spheres) == 26
        depth = _depth_in_box(in_g, sv["extents_open"], sv["offset_open"])
        assert depth.max() <= tools.PAD_LIMIT, (side, depth.max())
