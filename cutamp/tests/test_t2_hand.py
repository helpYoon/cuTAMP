"""The T2's Revo2 hand as cuTAMP grasps with it: a whole-hand clamp, described to GraspGenX by two boxes in each
hand's gripper frame G (``robots/assets/t2_31dof/sweep_volume_{side}.json``, written by ``write_sweep_volume.py``),
whose grasps are kept only where closing brings the thumb's pad and a finger's onto the object (``pads_touch``)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
import yaml
from curobo.scene import Cuboid

import cutamp
import cutamp.sampling.grasps as g
from cutamp.robots import REAL_LEGS
from cutamp.robots.model import load_sweep_volume
from cutamp.sampling.grasps import pads_touch
from cutamp.stepping.stance import UNIT_M
from cutamp.tests.conftest import assert_bitwise, needs_cuda, needs_graspgenx
from cutamp.tests.test_t2_31dof_assets import T2, _build_module, _module, _robot_yaml, _tools_module, needs_meshes
from cutamp.utils.common import grasp_7dof_to_mat4x4
from cutamp.utils.shapes import sample_greedy_surface_spheres

T1_SWEEP = Path(cutamp.__file__).parent / "robots/assets/t1_description/graspgenx/sweep_volume.json"
SIDES = ("left", "right")
DEVICE = torch.device("cuda", 0)
MAX_GRASPS = 128  # the planner's default particle count (TAMPConfiguration.num_particles): one grasp per particle
# GraspGenX's grasps for a 50 mm block (_block) at MAX_GRASPS, each hand sampled with its own description, as
# measured: how many GraspGenX gives, how many of those drop_grasps keeps (the hand's spheres clear of the block and
# above its bottom face), and how many of those pads_touch keeps (the thumb's pad and a finger's close onto it).
BLOCK_GRASPS = {
    "left": {"given": 128, "spheres": 21, "thumb": 18},
    "right": {"given": 128, "spheres": 21, "thumb": 17},
}
# Each hand's open box as measured (write_sweep_volume.py), metres: extents and offset in its own G. The probes:
# X from the thumb pad's face to the index pad's, the nearest finger; Y across the outer edges of the pinky and index
# pads; Z from the pinky pad's low edge to the middle pad's high one. In mm, left: X -37.21 to 33.17, Y -33.16 to
# 32.21, Z 49.84 to 80.53; right (its Y the other way): X -37.91 to 33.17, Y -32.20 to 33.16, Z 49.86 to 80.55.
OPEN_BOX = {
    "left": ([0.0704, 0.0654, 0.0307], [-0.0020, -0.0005, 0.0652]),
    "right": ([0.0711, 0.0654, 0.0307], [-0.0024, 0.0005, 0.0652]),
}


def _sweep(side: str = "left") -> dict:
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


# ---- The thumb must touch ------------------------------------------------------------------------------------------


def _pad_sweeps(side: str) -> np.ndarray:
    """``[5, S, 3]``: ``side``'s pad sweeps as the robot file stores them (``cutamp.pad_sweeps``), in its tool frame."""
    return np.array(_robot_yaml()["cutamp"]["pad_sweeps"][side])


def _g_from_tool(side: str) -> torch.Tensor:
    """``[4, 4]`` float64: ``side``'s G_from_tool, the inverse of its ``base_from_G``."""
    return torch.from_numpy(np.linalg.inv(np.array(_sweep(side)["base_from_G"], dtype=float)))


def _touch(side: str, obj_from_G: torch.Tensor, mesh: trimesh.Trimesh) -> list:
    """``pads_touch`` with ``side``'s stored sweeps and its G_from_tool (:func:`_g_from_tool`)."""
    return pads_touch(obj_from_G, torch.from_numpy(_pad_sweeps(side)), mesh, _g_from_tool(side)).tolist()


def _grasp_with_block_at(point, size):
    """``(obj_from_G [1, 4, 4], mesh)``: a cube of side ``size`` whose centre is at ``point`` of the left tool frame,
    its faces square to that frame's axes; the mesh is the cube at the unit pose, centred on the object frame. G sits
    alike in both hands' tool frames (``base_from_G``), so the same grasp puts the cube at ``point`` of the right's."""
    tool_from_obj = np.eye(4)
    tool_from_obj[:3, 3] = point
    obj_from_G = np.linalg.inv(tool_from_obj) @ np.array(_sweep("left")["base_from_G"], dtype=float)
    return torch.from_numpy(obj_from_G)[None], trimesh.creation.box(extents=(size,) * 3)


def _reaching(sweeps: np.ndarray, point, size: float) -> list:
    """The premise, in plain numpy: for each pad (thumb, index, middle, ring, little), whether some sample of its sweep
    (``sweeps`` ``[5, S, 3]``, tool frame) lies within UNIT_M of the surface of the cube of side ``size`` centred at
    ``point``, square to the tool frame."""
    points = sweeps.reshape(-1, 3)
    distance = np.abs(_depth_in_box(np.column_stack([points, np.zeros(len(points))]), [size] * 3, point))
    return (distance.reshape(sweeps.shape[:2]) <= UNIT_M).any(axis=1).tolist()


def test_a_clamp_around_the_block_is_kept():
    sweeps = _pad_sweeps("left")
    gap_middle = (sweeps[0, 0] + sweeps[1:, 0].mean(0)) / 2      # the middle of the open clamp's gap
    assert _reaching(sweeps, gap_middle, 0.05) == [True] * 5
    assert _touch("left", *_grasp_with_block_at(gap_middle, 0.05)) == [True]


def test_ring_and_little_fingers_alone_do_not_hold():              # Review Focus 3
    sweeps = _pad_sweeps("left")
    # between the ring and little pads where their sweeps start, at the open clamp: those two pads start inside the
    # cube and close out through its face; the thumb's sweep keeps 17 mm from it and the middle's 8.8 mm, more than
    # UNIT_M
    between = sweeps[3:, 0].mean(0)
    assert _reaching(sweeps, between, 0.03) == [False, False, False, True, True]
    assert _touch("left", *_grasp_with_block_at(between, 0.03)) == [False]


def test_the_thumb_alone_does_not_hold():
    sweeps = _pad_sweeps("left")
    on_thumb = sweeps[0, len(sweeps[0]) // 2]                   # the thumb's pad halfway through its sweep
    far = on_thumb + [0.3, 0.0, 0.0]                            # 0.3 m further along the approach
    assert _reaching(sweeps, on_thumb, 0.02) == [True, False, False, False, False]
    assert _reaching(sweeps, far, 0.02) == [False] * 5
    (on, mesh), (away, _) = _grasp_with_block_at(on_thumb, 0.02), _grasp_with_block_at(far, 0.02)
    assert _touch("left", torch.cat([on, away]), mesh) == [False, False]


def test_thumb_and_index_hold():
    left, right = _pad_sweeps("left"), _pad_sweeps("right")
    between = (left[0, 0] + left[1, 0]) / 2                     # between the thumb and index pads, the clamp open
    # the middle finger's pad, which lies between those two across the hand, reaches the cube too; the ring and little
    # pads stay clear of it
    assert _reaching(left, between, 0.03) == [True, True, True, False, False]
    (grasp, mesh), (away, _) = _grasp_with_block_at(between, 0.03), _grasp_with_block_at(between + [0.3, 0, 0], 0.03)
    assert _touch("left", torch.cat([grasp, away]), mesh) == [True, False]   # each grasp judged on its own
    mirrored = between * [1.0, 1.0, -1.0]   # the right tool frame is the left's mirror, its across-fingers axis reversed
    assert _reaching(right, mirrored, 0.03) == [True, True, True, False, False]
    assert _touch("right", *_grasp_with_block_at(mirrored, 0.03)) == [True]


# ---- GraspGenX's grasps for the clamp ------------------------------------------------------------------------------


def _block() -> Cuboid:
    """A 50 mm cube at the unit pose: the blocks scene's block shape."""
    return Cuboid(name="block", pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dims=[0.05, 0.05, 0.05])


@needs_cuda
@needs_graspgenx
def test_graspgenx_gives_t2_grasps_for_a_50mm_block(monkeypatch):
    sets = g.grasp_sets([_block()], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=_sweep())
    grasps, scores = sets["block"]
    assert grasps.shape == (MAX_GRASPS, 7) and ((grasps[:, 3:].norm(dim=-1) - 1).abs() <= 1e-6).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    monkeypatch.setattr(g, "_SETS", {})
    assert_bitwise(g.grasp_sets([_block()], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=_sweep())["block"],
                   sets["block"], "the T2's grasps, made again", raw=True)


@needs_cuda
@needs_graspgenx
def test_each_gripper_gets_its_own_grasps_from_one_model(monkeypatch):          # Review Focus 5
    monkeypatch.setattr(g, "_SETS", {})  # every set below is made in this test, whatever ran before
    t1_sweep = load_sweep_volume(REAL_LEGS.sweep_volume["left"])
    t1 = g.grasp_sets([_block()], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=t1_sweep)["block"]
    server, loads = sys.modules["graspgenx.grasp_server"], []
    load = server.load_grasp_gen_model
    monkeypatch.setattr(server, "load_grasp_gen_model", lambda cfg: loads.append(1) or load(cfg))
    left = g.grasp_sets([_block()], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=_sweep("left"))["block"]
    right = g.grasp_sets([_block()], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=_sweep("right"))["block"]
    assert g.grasp_sets([_block()], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=t1_sweep)["block"] is t1 and loads == []
    assert not torch.equal(left.grasps, t1.grasps) and not torch.equal(right.grasps, left.grasps)


@needs_cuda
@needs_graspgenx
@pytest.mark.parametrize("side", SIDES)
def test_some_t2_grasps_survive_the_drops_and_the_thumb_rule(side):
    """On the CPU, as ``TAMPWorld.grasp_candidates`` drops grasps: the hand's spheres, the block's 50 surface spheres
    and its bottom face; then the thumb rule with the hand's own pad sweeps."""
    block = _block()
    mesh = block.get_trimesh_mesh()  # the unit pose: the object frame
    grasps = g.grasp_sets([block], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=_sweep(side))["block"].grasps.cpu()
    obj_from_G = grasp_7dof_to_mat4x4(grasps)
    spheres = sample_greedy_surface_spheres(block, n_spheres=50, sphere_radius=0.005).cpu()  # TAMPWorld's
    keep = g.drop_grasps(obj_from_G, hand_spheres_cpu(side), spheres, float(mesh.bounds[0, 2]),
                         G_from_tool=_g_from_tool(side))
    held = _touch(side, obj_from_G[keep], mesh)
    counts = {"given": len(grasps), "spheres": int(keep.sum()), "thumb": sum(held)}
    print(f"\n{side} hand, 50 mm block: {counts}")
    assert counts == BLOCK_GRASPS[side]
    assert counts["thumb"] > 0
