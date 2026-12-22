"""Tests of the T2 hand's clamp boxes given to GraspGenX and of the thumb rule that keeps its grasps."""

import json
import sys

import numpy as np
import pytest
import torch
import trimesh
from curobo.scene import Cuboid

import cutamp.sampling.grasps as g
from builders.robot_model import build_t2 as build
from builders.robot_model import sphere_tools as tools
from builders.sweep_volume import t2 as sweep_writer
from cutamp.sampling.grasps import pads_touch
from cutamp.stepping.stance import UNIT_M
from cutamp.tests.conftest import (
    BLOCK_GRASPS,
    T2,
    hand_spheres_cpu,
    needs_cuda,
    needs_graspgenx,
    needs_meshes,
    robot_yaml,
)
from cutamp.utils.common import grasp_7dof_to_mat4x4
from cutamp.utils.shapes import sample_greedy_surface_spheres

SIDES = ("left", "right")
DEVICE = torch.device("cuda", 0)
MAX_GRASPS = 128  # the planner's default particle count, one grasp per particle
# Each hand's open box extents and offset in metres in its own G, as builders/sweep_volume/t2.py measures them.
OPEN_BOX = {
    "left": ([0.0704, 0.0654, 0.0307], [-0.0020, -0.0005, 0.0652]),
    "right": ([0.0711, 0.0654, 0.0307], [-0.0024, 0.0005, 0.0652]),
}


def _sweep(side: str = "left") -> dict:
    return json.loads((T2 / f"sweep_volume_{side}.json").read_text())


def _depth_in_box(spheres: np.ndarray, extents, offset) -> np.ndarray:
    """Return how far each of ``spheres`` ``[n, 4]`` reaches into the box of ``extents`` centred at ``offset``."""
    q = np.abs(spheres[:, :3] - offset) - np.asarray(extents) / 2
    signed = np.linalg.norm(np.clip(q, 0.0, None), axis=1) + np.minimum(q.max(axis=1), 0.0)
    return spheres[:, 3] - signed


@needs_meshes
@pytest.mark.parametrize("side", SIDES)
def test_stored_numbers_match_the_meshes(side):
    assert _sweep(side) == sweep_writer.compute(side)


def test_g_sits_in_the_tool_frame_and_each_hand_has_its_own_description():
    fields = {"extents_open", "offset_open", "extents_mid", "offset_mid", "fingertip_depth", "base_from_G", "s_mid",
              "mid_clamp", "sha256"}
    for side in SIDES:
        sv = _sweep(side)
        assert sv["base_from_G"] == [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
        assert set(sv) == fields
    assert _sweep("left")["sha256"] != _sweep("right")["sha256"]


@pytest.mark.parametrize("side", SIDES)
def test_open_box_is_the_open_clamp(side):
    sv = _sweep(side)
    root = build.build_urdf()
    g = build.grasp_frame(root, side) @ np.array(build.BASE_FROM_G, dtype=float)
    pads = (build.pad_points(root, side, build.OPEN_CLAMP) - g[:3, 3]) @ g[:3, :3]  # origins in G
    assert 0.05 < sv["extents_open"][0] < 0.0807        # wider than the 50 mm block, narrower than the pad origins
    assert sv["extents_open"][1] > np.ptp(pads[1:, 1])  # at least the four finger pads' origins across
    assert sv["fingertip_depth"] == sv["offset_open"][2] > 0
    extents, offset = OPEN_BOX[side]
    np.testing.assert_allclose(sv["extents_open"], extents, atol=5e-4)
    np.testing.assert_allclose(sv["offset_open"], offset, atol=5e-4)


@pytest.mark.parametrize("side", SIDES)
def test_mid_box_is_half_the_gap(side):
    sv = _sweep(side)
    assert abs(sv["extents_mid"][0] - sv["extents_open"][0] / 2) < 5e-4 and 0 < sv["s_mid"] < 1
    want = [o + sv["s_mid"] * (c - o) for o, c in zip(build.OPEN_CLAMP, build.CLOSED_CLAMP)]
    np.testing.assert_allclose(sv["mid_clamp"], want, atol=1e-12)


@pytest.mark.parametrize("side", SIDES)
def test_open_clamp_spheres_leave_the_box_free(side):
    sv = _sweep(side)
    g_from_tool = np.linalg.inv(np.array(sv["base_from_G"], dtype=float))   # a rotation about the tool's origin
    spheres = hand_spheres_cpu(side).double().numpy()
    in_g = np.column_stack([spheres[:, :3] @ g_from_tool[:3, :3].T, spheres[:, 3]])
    assert len(spheres) == 26
    depth = _depth_in_box(in_g, sv["extents_open"], sv["offset_open"])
    assert depth.max() <= tools.PAD_LIMIT, depth.max()


def _pad_sweeps(side: str) -> np.ndarray:
    """Return ``side``'s ``[5, S, 3]`` pad sweeps in its tool frame as the robot file stores them."""
    return np.array(robot_yaml()["cutamp"]["pad_sweeps"][side])


def _g_from_tool(side: str) -> torch.Tensor:
    """Return ``side``'s float64 G_from_tool, the inverse of its ``base_from_G``."""
    return torch.from_numpy(np.linalg.inv(np.array(_sweep(side)["base_from_G"], dtype=float)))


def _touch(side: str, obj_from_G: torch.Tensor, mesh: trimesh.Trimesh) -> list:
    """Return ``pads_touch`` with ``side``'s stored sweeps and G_from_tool."""
    return pads_touch(obj_from_G, torch.from_numpy(_pad_sweeps(side)), mesh, _g_from_tool(side)).tolist()


def _grasp_with_block_at(point, size):
    """Return the grasp and mesh that put a cube of side ``size`` at ``point`` of a hand's tool frame, square to it."""
    tool_from_obj = np.eye(4)
    tool_from_obj[:3, 3] = point
    obj_from_G = np.linalg.inv(tool_from_obj) @ np.array(_sweep("left")["base_from_G"], dtype=float)
    return torch.from_numpy(obj_from_G)[None], trimesh.creation.box(extents=(size,) * 3)


def _reaching(sweeps: np.ndarray, point, size: float) -> list:
    """Return for each pad whether its sweep comes within UNIT_M of the cube of side ``size`` at ``point``."""
    points = sweeps.reshape(-1, 3)
    distance = np.abs(_depth_in_box(np.column_stack([points, np.zeros(len(points))]), [size] * 3, point))
    return (distance.reshape(sweeps.shape[:2]) <= UNIT_M).any(axis=1).tolist()


def test_a_clamp_around_the_block_is_kept():
    sweeps = _pad_sweeps("left")
    gap_middle = (sweeps[0, 0] + sweeps[1:, 0].mean(0)) / 2      # the middle of the open clamp's gap
    assert _reaching(sweeps, gap_middle, 0.05) == [True] * 5
    assert _touch("left", *_grasp_with_block_at(gap_middle, 0.05)) == [True]


def test_ring_and_little_fingers_alone_do_not_hold():
    sweeps = _pad_sweeps("left")
    # a point between the ring and little pads at the open clamp, which only those two pads reach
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
    # the middle pad, between those two across the hand, reaches the cube too
    assert _reaching(left, between, 0.03) == [True, True, True, False, False]
    (grasp, mesh), (away, _) = _grasp_with_block_at(between, 0.03), _grasp_with_block_at(between + [0.3, 0, 0], 0.03)
    assert _touch("left", torch.cat([grasp, away]), mesh) == [True, False]   # each grasp judged on its own
    mirrored = between * [1.0, 1.0, -1.0]   # the right tool frame mirrors the left's across the fingers
    assert _reaching(right, mirrored, 0.03) == [True, True, True, False, False]
    assert _touch("right", *_grasp_with_block_at(mirrored, 0.03)) == [True]


def test_pads_that_close_in_front_of_the_block_do_not_hold():
    sweeps = _pad_sweeps("left")
    reach = sweeps[0, :, 0].max()                               # how far along the approach the thumb's pad gets
    across = (sweeps[0, 0] + sweeps[1:, 0].mean(0)) / 2         # the middle of the open clamp's gap
    points = [[near_face + 0.025, *across[1:]] for near_face in (reach + UNIT_M / 2, reach - UNIT_M / 2)]
    assert all(_reaching(sweeps, p, 0.05)[0:3:2] == [True, True] for p in points)  # thumb and middle within UNIT_M
    (short, mesh), (beside, _) = (_grasp_with_block_at(p, 0.05) for p in points)
    assert _touch("left", torch.cat([short, beside]), mesh) == [False, True]


def _block() -> Cuboid:
    """Return a 50 mm cube at the unit pose, the blocks scene's block."""
    return Cuboid(name="block", pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dims=[0.05, 0.05, 0.05])


@needs_cuda
@needs_graspgenx
def test_graspgenx_gives_t2_grasps_for_a_50mm_block():
    sets = g.grasp_sets([_block()], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=_sweep(), counts={})
    grasps, scores = sets["block"]
    assert grasps.shape == (MAX_GRASPS, 7) and ((grasps[:, 3:].norm(dim=-1) - 1).abs() <= 1e-6).all()
    assert ((scores >= 0) & (scores <= 1)).all()


@needs_cuda
@needs_graspgenx
def test_each_gripper_gets_its_own_grasps_from_one_model(monkeypatch):
    monkeypatch.setattr(g, "_SETS", {})  # every set below is made in this test
    left = g.grasp_sets([_block()], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=_sweep("left"), counts={})["block"]
    server, loads = sys.modules["graspgenx.grasp_server"], []
    load = server.load_grasp_gen_model
    monkeypatch.setattr(server, "load_grasp_gen_model", lambda cfg: loads.append(1) or load(cfg))
    right = g.grasp_sets([_block()], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=_sweep("right"), counts={})["block"]
    again = g.grasp_sets([_block()], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=_sweep("left"), counts={})
    assert again["block"] is left
    assert loads == [] and not torch.equal(right.grasps, left.grasps)


@needs_cuda
@needs_graspgenx
@pytest.mark.parametrize("side", SIDES)
def test_some_t2_grasps_survive_the_drops_and_the_thumb_rule(side):
    """Some grasps survive the drops ``TAMPWorld.grasp_candidates`` makes, its push and then the thumb rule."""
    block = _block()
    mesh = block.get_trimesh_mesh()  # the object frame at the unit pose
    sets = g.grasp_sets([block], DEVICE, max_grasps=MAX_GRASPS, sweep_volume=_sweep(side), counts={})
    grasps = sets["block"].grasps.cpu()
    obj_from_G = grasp_7dof_to_mat4x4(grasps)
    spheres = sample_greedy_surface_spheres(block).cpu()  # as TAMPWorld samples them
    def clear(obj_from_G):
        return g.drop_grasps(obj_from_G, hand_spheres_cpu(side), spheres, float(mesh.bounds[0, 2]),
                             G_from_tool=_g_from_tool(side))
    keep = clear(obj_from_G)
    pushed = obj_from_G[keep]
    pushed[:, :3, 3] += g.push_depth(pushed, clear, _sweep(side)["fingertip_depth"])[:, None] * pushed[:, :3, 2]
    held = _touch(side, pushed, mesh)
    counts = {"given": len(grasps), "spheres": int(keep.sum()), "thumb": sum(held)}
    print(f"\n{side} hand, 50 mm block: {counts}")
    assert counts == BLOCK_GRASPS[side]
    assert counts["thumb"] > 0
