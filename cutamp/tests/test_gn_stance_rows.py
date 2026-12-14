"""Tests of ``gn_project_balanced`` with a stance per row."""
import math

import torch

from cutamp.optimization.objective.balance import (fk_state, functional_region_planes, margin_from_support_planes,
                                                   physical_support_centroid, physical_support_planes,
                                                   support_region_sides)
from cutamp.optimization.ik.projection import gn_project_balanced, stance_sole_goals
from cutamp.optimization.objective.plan_costs import side_lean
from cutamp.robots import load_t2
from cutamp.robots.model import hip_height_percent
from cutamp.tests.conftest import (FAR, POS_TOL, ROT_TOL, first_pick, hand_error, home_stance, moved_targets,
                                   needs_cuda, poses, sole_errors, world_stances)

T2 = load_t2()
#: A stance two steps from the world's own, outside the world's base box.
SHIFT = (0.60, -0.60)


def _shifted(q, targets, stances):
    d = torch.tensor(SHIFT, device=q.device)
    q, targets, stances = q.clone(), targets.clone(), stances.clone()
    q[:, :2] += d
    targets[:, :2, 3] += d
    stances[..., :2] += d
    return q, targets, stances


def _tilt(model, q):
    """Return each row's trunk tilt from the vertical in float64."""
    names = list(model.joint_names)
    q = q.double()
    c = q[:, names.index("base_j_pitch")].cos() * q[:, names.index("base_j_roll")].cos()
    return torch.arccos(c.clamp(-1.0, 1.0))


def _margin(world, q, stances):
    """Return each posture's CoM margin inside its stance's functional stability region."""
    com = fk_state(world, q, heading=0.0).robot_com[..., :3].reshape(-1, 3)
    region = functional_region_planes(stances, world.model.sole_box, hip_height_percent(world.model, q))
    return margin_from_support_planes(com[..., :2], *region)


def _hull_and_region(stances, hip=60.0):
    """Return the stance's hull planes beside its functional stability region's planes at hip height ``hip``."""
    hull = physical_support_planes(stances, T2.sole_box)
    region = functional_region_planes(stances, T2.sole_box, torch.tensor([hip]))
    return torch.cat([hull[0], region[0]], -2), torch.cat([hull[1], region[1]], -1)


def _side_by_side():
    """Return the T2's home stance as a ``[1, 2, 3]`` float32 tensor."""
    return home_stance(T2)[None].float()


def test_the_sides_keep_the_region():
    """The margin over the region's sides equals the margin over every plane inside it, and no point changes side."""
    stepped = _side_by_side()
    stepped[:, 1, 0] += 0.15
    stepped[:, 1, 2] += math.radians(20)
    g = torch.linspace(-0.3, 0.3, 61)
    grid = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    for stances in (_side_by_side(), stepped):
        normals, bounds = _hull_and_region(stances)
        sides = support_region_sides(normals, bounds)
        assert int(sides.isfinite().sum()) < int(bounds.isfinite().sum())    # not vacuous: planes were dropped
        points = physical_support_centroid(stances, T2.sole_box) + grid
        want, got = (margin_from_support_planes(points, normals[0], b[0]) for b in (bounds, sides))
        inside = want >= 0
        assert 0 < int(inside.sum()) < len(points)
        torch.testing.assert_close(got[inside], want[inside], rtol=0, atol=1e-6)
        assert torch.equal(got >= 0, inside)


def test_the_side_by_side_stance_has_four_sides():
    normals, bounds = _hull_and_region(_side_by_side())
    sides = normals[0, support_region_sides(normals, bounds)[0].isfinite()]
    axes = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    near = (sides.unsqueeze(1) - axes).norm(dim=-1) <= 1e-6                    # [sides, 4]
    assert bool(near.any(1).all()) and bool(near.any(0).all())


@needs_cuda
def test_the_worlds_stance_as_sole_goals(world):
    torch.testing.assert_close(stance_sole_goals(world_stances(world, 1))[0], world.stance_soles, rtol=0, atol=1e-5)


@needs_cuda
def test_a_moved_stance_gives_the_moved_posture(world, zero_plan):
    """A posture projected on a shifted stance is the shifted posture."""
    # Every joint starts 0.01 rad inside its limits so that float32 rounding cannot flip a blocked joint.
    arm, _, q0 = first_pick(world, zero_plan)
    lower, upper = world.joint_limits
    q0 = torch.minimum(torch.maximum(q0, lower + 0.01), upper - 0.01)
    targets, _ = moved_targets(world, q0, arm)
    home = world_stances(world, len(q0))
    want = gn_project_balanced(world, q0, targets, arm, collision=False, stances=home, heading=0.0)
    want[:, :2] += torch.tensor(SHIFT, device=want.device)
    q1, targets1, stances1 = _shifted(q0, targets, home)
    got = gn_project_balanced(world, q1, targets1, arm, collision=False, stances=stances1, heading=0.0)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-4)


@needs_cuda
def test_out_of_reach_on_a_moved_stance_keeps_soles_and_balance(world, zero_plan):
    arm, _, q = first_pick(world, zero_plan)
    targets, _ = moved_targets(world, q, arm, FAR)
    q, targets, stances = _shifted(q, targets, world_stances(world, len(q)))
    for _ in range(4):
        q = gn_project_balanced(world, q, targets, arm, collision=False, stances=stances, heading=0.0)
        pos, rot = sole_errors(world, q, stance_sole_goals(stances))
        assert float(pos.max()) <= 1e-3 and float(rot.max()) <= 0.01
        assert float(_margin(world, q, stances).min()) >= 0
        assert float(hand_error(world, q, targets, arm).min()) > 0.02


@needs_cuda
def test_a_posture_follows_a_foot_that_moved(world, zero_plan):
    """A posture follows a right sole moved 3 cm ahead and turned 5 degrees."""
    arm, _, q = first_pick(world, zero_plan)
    targets = poses(world, q, world.tool_frame_for_arm(arm))
    stances = world_stances(world, len(q)).clone()
    stances[:, 1, 0] += 0.03
    stances[:, 1, 2] += math.radians(5)
    for _ in range(3):
        q = gn_project_balanced(world, q, targets, arm, stances=stances, heading=0.0)
    pos, rot = sole_errors(world, q, stance_sole_goals(stances))
    assert float(pos.median()) <= POS_TOL and float(rot.median()) <= ROT_TOL
    assert float(hand_error(world, q, targets, arm).median()) <= POS_TOL


@needs_cuda
def test_a_tilted_start_ends_less_tilted(world, zero_plan):
    """A start tilted 0.3 rad further sideways ends with less side lean and less tilt."""
    arm, _, q0 = first_pick(world, zero_plan)
    targets = poses(world, q0, world.tool_frame_for_arm(arm))
    stances = world_stances(world, len(q0)).clone()
    stances[:, 1, 0] += 0.03
    tilted = q0.clone()
    roll = list(world.model.joint_names).index("base_j_roll")
    tilted[:, roll] += 0.3 * torch.where(q0[:, roll] >= 0, 1.0, -1.0)      # further the way each posture already leans
    q = tilted
    for _ in range(5):
        q = gn_project_balanced(world, q, targets, arm, stances=stances, heading=0.0)
    sideways = [float(side_lean(x, stances, world.model, heading=0.0).abs().median()) for x in (q, tilted)]
    assert sideways[0] < sideways[1]
    assert float(_tilt(world.model, q).mean()) < float(_tilt(world.model, tilted).mean())
    assert float(hand_error(world, q, targets, arm).median()) <= POS_TOL
    assert float(sole_errors(world, q, stance_sole_goals(stances))[0].median()) <= POS_TOL


@needs_cuda
def test_feet_in_line_give_finite_postures(world, zero_plan):
    arm, _, q = first_pick(world, zero_plan)
    targets = poses(world, q, world.tool_frame_for_arm(arm))
    stances = world_stances(world, len(q)).clone()
    stances[:, 1, :2] = stances[:, 0, :2] + torch.tensor([0.25, 0.0], device=q.device)
    assert bool(gn_project_balanced(world, q, targets, arm, collision=False, stances=stances, heading=0.0).isfinite().all())
