"""Tests of the grasp drops, the pick pools and the place yaw that follows the held grasp."""

import math
from types import SimpleNamespace

import pytest
import torch
from curobo.scene import Cuboid
from curobo.types import DeviceCfg

from cutamp.robots import load_t2
from cutamp.robots.model import load_sweep_volume
from cutamp.sampling.grasps import GRASP_GATE, GraspSet, drop_grasps
from cutamp.sampling.placements import AZIMUTH_CONE
from cutamp.stepping.stance import UNIT_M, wrap
from cutamp.tests.conftest import home_stance, needs_cuda
from cutamp.utils.common import grasp_7dof_to_mat4x4, mat4x4_to_grasp_7dof
from cutamp.utils.shapes import sample_greedy_surface_spheres

CPU = DeviceCfg(device=torch.device("cpu"))

BOTTOM = -0.025
"""The 5 cm block's bottom face, in its own frame."""


def _block():
    """Return the blocks scene's 5 cm block at the origin on the CPU and its 50 surface spheres."""
    block = Cuboid(name="block", pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dims=[0.05, 0.05, 0.05], device_cfg=CPU)
    return block, sample_greedy_surface_spheres(block)


def _hand(world, arm: str) -> tuple:
    """Return ``arm``'s hand spheres in its tool frame and its tool transform on the CPU."""
    return world.hand_spheres(arm).cpu(), world.tool_from_ee[world.tool_frame_for_arm(arm)].cpu()


def _top_down(arm: str = "left") -> torch.Tensor:
    """Return obj_from_G for a top-down grasp of the 5 cm block at yaw 0, closing along the object's y."""
    rot = torch.tensor([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])  # columns: X_G = +y_obj, Y_G = +x_obj, Z_G = -z_obj
    pose = torch.eye(4)
    pose[:3, :3] = rot
    offset = load_sweep_volume(load_t2().sweep_volume[arm])["offset_open"]
    pose[:3, 3] = torch.tensor([0, 0, 0.005]) - rot @ torch.tensor(offset)
    return pose


def _moved(x=0.0, y=0.0, z=0.0, yaw=0.0) -> torch.Tensor:
    """Return a turn by ``yaw`` about z followed by a shift by (``x``, ``y``, ``z``)."""
    pose = torch.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    pose[:2, :2] = torch.tensor([[c, -s], [s, c]])
    pose[:3, 3] = torch.tensor([x, y, z])
    return pose


@needs_cuda
def test_drop_below_bottom(world):
    """A top-down grasp is kept and one 4 cm lower, past the block's bottom face, is dropped."""
    _, spheres = _block()
    for arm in ("left", "right"):
        hand, tool = _hand(world, arm)
        top = _top_down(arm)
        lower = _moved(z=-0.04) @ top
        assert drop_grasps(torch.stack([top, lower]), hand, spheres, BOTTOM, G_from_tool=tool).tolist() == [
            True, False], arm
        # The bottom rule alone, with the lowest point 2 mm above and 3 mm below the bottom face.
        alone = drop_grasps(torch.stack([lower, _moved(z=-0.0135) @ top, _moved(z=-0.0185) @ top]), hand,
                            spheres[:0], BOTTOM, G_from_tool=tool)
        assert alone.tolist() == [False, True, False], arm


@needs_cuda
def test_drop_own_overlap(world):
    """A hand turned 45 degrees meets the block's corners and only the overlap rule drops it."""
    _, spheres = _block()
    for arm in ("left", "right"):
        hand, tool = _hand(world, arm)
        top = _top_down(arm)
        turned = _moved(yaw=math.pi / 4) @ top
        assert drop_grasps(torch.stack([top, turned]), hand, spheres, BOTTOM, G_from_tool=tool).tolist() == [
            True, False], arm
        assert drop_grasps(turned[None], hand, spheres[:0], BOTTOM, G_from_tool=tool).tolist() == [True], arm


def test_push_depth_stops_short_of_the_first_contact():
    """Each grasp goes in to between one and one and a half ``UNIT_M`` before its first contact, never back."""
    from cutamp.sampling.grasps import push_depth

    starts = torch.tensor([0.0, 0.027, 0.029, 0.031, -0.5])  # m along the approach, the world's -z
    poses = torch.eye(4).repeat(len(starts), 1, 1)
    poses[:, :3, :3] = torch.diag(torch.tensor([1.0, -1, -1]))
    poses[:, 2, 3] = -starts

    def clear(obj_from_G):  # a 4 mm thick plate from 30 mm on: clear again behind it
        along = -obj_from_G[:, 2, 3]
        return (along < 0.030) | (along > 0.034)

    depth = push_depth(poses, clear, reach=0.065)
    assert UNIT_M <= 0.030 - float(depth[0]) <= 1.5 * UNIT_M + 1e-6
    assert depth[1:3].tolist() == [0.0, 0.0]  # already within UNIT_M: neither pushed in nor pulled back
    assert float(depth[4]) == pytest.approx(0.065 - UNIT_M, abs=UNIT_M / 2)  # nothing ahead: the reach bounds it
    assert push_depth(poses[:0], clear, reach=0.065).shape == (0,)


@needs_cuda
def test_candidates_are_clear_of_the_real_scene(world, monkeypatch):
    """With block2 sunk 30 mm, the candidates are the grasps clear of the real scene that pass every other rule, each
    pushed along its approach only and with ``UNIT_M`` still clear ahead of it."""
    from cutamp.sampling.grasps import pads_touch
    from cutamp.utils.common import transform_spheres

    obj, arm = "block2", "left"
    sunk = world.get_object_pose(obj).clone()
    sunk[2, 3] -= 0.03
    monkeypatch.setattr(world, "get_object_pose", lambda o: sunk)
    monkeypatch.setattr(world, "_grasp_candidates", {})
    monkeypatch.setattr(world, "grasp_counts", {})
    grasps, hand = world.grasps[(obj, arm)], world.hand_spheres(arm)
    obj_from_G = grasp_7dof_to_mat4x4(grasps.grasps)
    tool = world.tool_from_ee[world.tool_frame_for_arm(arm)]
    spheres = transform_spheres(hand.double(), sunk.double() @ obj_from_G.double() @ tool.double()).float()
    depth = world.collision_fn(spheres.reshape(-1, 1, 1, 4).contiguous()).reshape(len(grasps.grasps), -1)
    clear = (depth <= 0).all(-1)
    other = (drop_grasps(obj_from_G, hand, world.get_collision_spheres(obj), BOTTOM, G_from_tool=tool)
             & (grasps.scores >= GRASP_GATE))
    assert (other & ~clear).any() and (other & clear).any()
    sweeps = torch.tensor(world.model.pad_sweeps[arm], dtype=torch.float64)
    mesh = world.get_object(obj).get_trimesh_mesh()
    candidates = world.grasp_candidates(obj, arm)
    assert world.grasp_counts[(obj, arm)][2:] == (int((other & clear).sum()), len(candidates.grasps))
    # Each candidate is one of the clear grasps, moved forward along its own approach.
    start = torch.stack([obj_from_G[other & clear][(grasps.grasps[other & clear][:, 3:] == g[3:]).all(1)][0]
                         for g in candidates.grasps])
    move = candidates.grasps[:, :3] - start[:, :3, 3]
    depth = (move * start[:, :3, 2]).sum(-1)
    assert torch.allclose(move, depth[:, None] * start[:, :3, 2], atol=1e-6)
    assert (depth >= 0).all() and depth.max() > UNIT_M
    # At its depth the pads close on the block, and every pose from its start to UNIT_M past its depth is clear.
    assert pads_touch(grasp_7dof_to_mat4x4(candidates.grasps), sweeps, mesh, tool).all()
    deeper = depth > 0
    for f in torch.linspace(0, 1, 11).tolist():
        at = start[deeper].clone()
        at[:, :3, 3] += f * (depth[deeper] + UNIT_M - 1e-4)[:, None] * at[:, :3, 2]
        hand_at = transform_spheres(hand.double(), sunk.double() @ at.double() @ tool.double()).float()
        assert (world.collision_fn(hand_at.unsqueeze(1).contiguous())[:, 0] <= 0).all(), f
        assert drop_grasps(at, hand, world.get_collision_spheres(obj), BOTTOM, G_from_tool=tool).all(), f
    assert world.grasp_candidates(obj, arm) is candidates  # made once, then kept


@needs_cuda
def test_an_object_given_no_grasps_has_no_candidates(world, monkeypatch):
    obj, arm = "block2", "left"
    grasps = world.grasps[(obj, arm)]
    monkeypatch.setitem(world.grasps, (obj, arm), GraspSet(grasps.grasps[:0], grasps.scores[:0]))
    monkeypatch.setattr(world, "_grasp_candidates", {})
    monkeypatch.setattr(world, "grasp_counts", {})
    assert len(world.grasp_candidates(obj, arm).grasps) == 0
    assert world.grasp_counts[(obj, arm)] == (0, 0, 0, 0)


@needs_cuda
def test_pick_pool_is_every_grasp_the_hand_can_take(world):
    """Each pick's pool is every grasp grasp_candidates keeps, top or side, from any direction."""
    from cutamp.sampling.grasps import pick_pools

    skeleton, _, _ = _first_plan(world)
    pools = pick_pools(world, skeleton)
    picks = [op for op in skeleton if op.operator.metadata.action_type == "pick"]
    assert len(picks) == len(pools) == 2
    for op in picks:
        obj, grasp, _ = op.values
        want = world.grasp_candidates(obj, op.operator.metadata.arm)
        assert pools[grasp] is want, obj


def _first_plan(world):
    """Return the blocks scene's task plan and its first pick's object and arm."""
    from cutamp.tests.conftest import BLOCKS_ACTIONS, skeleton_through

    skeleton = skeleton_through(world.initial_state, world.goal_state, *BLOCKS_ACTIONS)
    pick = next(op for op in skeleton if op.operator.metadata.action_type == "pick")
    return skeleton, pick.values[0], pick.operator.metadata.arm


@needs_cuda
def test_no_grasp_left_names_the_rules(world, monkeypatch):
    from cutamp.sampling.grasps import NoGraspCandidates, pick_pools

    top = _top_down()
    # Two low grasps beside the block reach below its bottom face and three turned ones touch it.
    below = [_moved(x=0.15, z=-0.04) @ top, _moved(y=0.15, z=-0.04) @ top]
    touching = [_moved(yaw=a) @ top for a in (math.pi / 4, 3 * math.pi / 4, -3 * math.pi / 4)]
    bad = GraspSet(mat4x4_to_grasp_7dof(torch.stack(below + touching)).to(world.device),
                   torch.full((5,), 0.9, device=world.device))
    monkeypatch.setattr(world, "grasps", {name: bad for name in world.grasps})
    monkeypatch.setattr(world, "_grasp_candidates", {})
    skeleton, obj, arm = _first_plan(world)
    with pytest.raises(NoGraspCandidates) as err:
        pick_pools(world, skeleton)
    message = str(err.value)
    assert obj in message and f"{arm} hand" in message, message
    assert "5 grasps" in message and "(5, 5, 0, 0)" in message and "or reaches below its bottom face or touches it" in message, message


def test_place_yaw_follows_the_grasp():
    """A side grasp's place yaw lies within AZIMUTH_CONE of the stance's direction, a top-down one's stays uniform."""
    from cutamp.sampling.placements import draw_placements

    _, spheres = _block()
    goal = Cuboid(name="goal", pose=[0.55, 0.0, 0.005, 1.0, 0.0, 0.0, 0.0], dims=[0.45, 0.45, 0.01], device_cfg=CPU)
    stance = home_stance(load_t2()).float()
    soles = torch.eye(4).repeat(2, 1, 1)
    soles[:, :2, 3] = stance[:, :2]
    world = SimpleNamespace(stance_soles=soles, collision_fn=lambda s: s.new_zeros(s.shape[:2]))
    side = torch.eye(4)
    side[:3, :3] = torch.tensor([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])  # columns: X_G = +y_obj, Y_G = +z_obj, Z_G = +x_obj
    side[:3, 3] = torch.tensor([-0.1, 0.0, 0.0])
    n = 256
    held = torch.stack([side, _top_down()]).repeat_interleave(n // 2, dim=0)
    torch.manual_seed(0)
    wide = torch.tensor([[-10.0, -10.0, 0.0], [10.0, 10.0, 0.01]])
    placements = draw_placements(world, spheres, goal, held, wide)
    assert placements.shape == (n, 4)
    toward = torch.atan2(placements[:, 1], placements[:, 0] - stance[0, 0])
    off = wrap(placements[:, 3] - toward)  # the side approach is the yaw
    assert float(off[: n // 2].abs().max()) <= AZIMUTH_CONE + 1e-5
    assert float(off[n // 2:].abs().max()) > AZIMUTH_CONE
