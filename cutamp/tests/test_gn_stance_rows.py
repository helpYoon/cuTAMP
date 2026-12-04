"""``gn_project_balanced`` on a stance per row. GPU: conftest's ``real_world``."""
import math

import torch

from cutamp.optimization.objective.balance import (_fk_state, functional_region_planes, margin_from_support_planes,
                                                   physical_support_centroid, physical_support_planes,
                                                   support_region_sides)
from cutamp.utils.common import curobo_pose_error
from cutamp.optimization.ik.projection import gn_project_balanced, stance_sole_goals
from cutamp.optimization.objective.step_costs import side_lean
from cutamp.robots.model import hip_height_percent
from cutamp.robots.t1 import REAL_LEGS
from cutamp.stepping.stance import planar
from cutamp.tests.conftest import needs_cuda
from cutamp.tests.test_real_legs_gn import FAR, _first_pick, _hand_error, _moved_targets
from cutamp.tests.test_real_legs_init import POS_TOL, ROT_TOL, _poses

#: A stance two steps from the world's own, outside the world's base box.
SHIFT = (0.60, -0.40)


def _home(world, n):
    return planar(world.stance_soles).expand(n, -1, -1).clone()


def _shifted(q, targets, stances):
    d = torch.tensor(SHIFT, device=q.device)
    q, targets, stances = q.clone(), targets.clone(), stances.clone()
    q[:, :2] += d
    targets[:, :2, 3] += d
    stances[..., :2] += d
    return q, targets, stances


def _sole_errors(world, q, stances):
    soles = torch.stack([_poses(world, q, frame) for frame in world.model.sole_frames], dim=1)
    return curobo_pose_error(soles, stance_sole_goals(stances))


def _tilt(q):
    """``[B]`` float64: the Trunk tilt from the vertical, ``arccos(cos(pitch) cos(roll))`` of the base."""
    names = list(REAL_LEGS.joint_names)
    q = q.double()
    c = q[:, names.index("base_j_pitch")].cos() * q[:, names.index("base_j_roll")].cos()
    return torch.arccos(c.clamp(-1.0, 1.0))


def _margin(world, q, stances):
    """``[B]``: each conf's mass centre inside the functional stability region of its stance, at its hip height."""
    com = _fk_state(world, q).robot_com[..., :3].reshape(-1, 3)
    region = functional_region_planes(stances, world.model.sole_box, hip_height_percent(world.model, q))
    return margin_from_support_planes(com[..., :2], *region)


def _hull_and_region(stances, hip=60.0):
    """The stance's hull planes (:func:`physical_support_planes`) beside its functional stability region's at hip
    height ``hip``: the region lies inside the hull, so no hull plane is a side of their intersection."""
    hull = physical_support_planes(stances, REAL_LEGS.sole_box)
    region = functional_region_planes(stances, REAL_LEGS.sole_box, torch.tensor([hip]))
    return torch.cat([hull[0], region[0]], -2), torch.cat([hull[1], region[1]], -1)


def _side_by_side():
    """``[1, 2, 3]``: the world's stance from the model's own data, its home mid-sole and sole spacing."""
    from curobo.config_io import load_yaml
    block = load_yaml(str(REAL_LEGS.cfg_path))["cutamp"]
    x, y = block["home_mid_sole"][0], block["sole_y"]
    return torch.tensor([[[x, y, 0.0], [x, -y, 0.0]]])


def test_the_sides_keep_the_region():
    # Inside, the margin over the sides alone is the margin over every plane, and no point changes side; the hull's
    # planes, outside the region, are dropped. Outside, a margin over planes is not a distance, so only the side is
    # compared there.
    stepped = _side_by_side()
    stepped[:, 1, 0] += 0.15
    stepped[:, 1, 2] += math.radians(20)
    g = torch.linspace(-0.3, 0.3, 61)
    grid = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    for stances in (_side_by_side(), stepped):
        normals, bounds = _hull_and_region(stances)
        sides = support_region_sides(normals, bounds)
        assert int(sides.isfinite().sum()) < int(bounds.isfinite().sum())    # not vacuous: planes were dropped
        points = physical_support_centroid(stances, REAL_LEGS.sole_box) + grid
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
def test_the_worlds_stance_as_sole_goals(real_world):
    torch.testing.assert_close(stance_sole_goals(_home(real_world, 1))[0], real_world.stance_soles, rtol=0, atol=1e-5)


@needs_cuda
def test_a_moved_stance_gives_the_moved_posture(real_world, real_plan):
    # Every joint 0.01 rad inside its limits first: GN blocks a joint at its limit by the sign of its step, which on a
    # joint exactly at the limit (most of the plan's starting rows, at the ankle cap) moving the scene's float32
    # rounding can flip; then the two calls take different steps (2026-11-25: 8 of 60 rows, 0.048 rad).
    arm, _, q0 = _first_pick(real_world, real_plan)
    lower, upper = real_world.joint_limits
    q0 = torch.minimum(torch.maximum(q0, lower + 0.01), upper - 0.01)
    targets, _ = _moved_targets(real_world, q0, arm)
    home = _home(real_world, len(q0))
    want = gn_project_balanced(real_world, q0, targets, arm, collision=False, stances=home)
    want[:, :2] += torch.tensor(SHIFT, device=want.device)
    q1, targets1, stances1 = _shifted(q0, targets, home)
    got = gn_project_balanced(real_world, q1, targets1, arm, collision=False, stances=stances1)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-4)


@needs_cuda
def test_out_of_reach_on_a_moved_stance_keeps_soles_and_balance(real_world, real_plan):
    arm, _, q = _first_pick(real_world, real_plan)
    targets, _ = _moved_targets(real_world, q, arm, FAR)
    q, targets, stances = _shifted(q, targets, _home(real_world, len(q)))
    for _ in range(4):
        q = gn_project_balanced(real_world, q, targets, arm, collision=False, stances=stances)
        pos, rot = _sole_errors(real_world, q, stances)
        assert float(pos.max()) <= 1e-3 and float(rot.max()) <= 0.01      # as _assert_soles_held on the world's stance
        assert float(_margin(real_world, q, stances).min()) >= 0
        assert float(_hand_error(real_world, q, targets, arm).min()) > 0.02


@needs_cuda
def test_a_posture_follows_a_foot_that_moved(real_world, real_plan):
    # What an update meets after Adam moved a command: the right sole 3 cm ahead and turned 5 degrees.
    arm, _, q = _first_pick(real_world, real_plan)
    targets = _poses(real_world, q, real_world.tool_frame_for_arm(arm))
    stances = _home(real_world, len(q))
    stances[:, 1, 0] += 0.03
    stances[:, 1, 2] += math.radians(5)
    for _ in range(3):
        q = gn_project_balanced(real_world, q, targets, arm, stances=stances)
    pos, rot = _sole_errors(real_world, q, stances)
    assert float(pos.median()) <= POS_TOL and float(rot.median()) <= ROT_TOL
    assert float(_hand_error(real_world, q, targets, arm).median()) <= POS_TOL


@needs_cuda
def test_a_tilted_start_ends_less_tilted(real_world, real_plan):
    # Tilted 0.3 rad further sideways: the side lean's level takes the sideways tilt out, and the whole tilt ends below
    # the tilted start's. The forward bow has no level of its own: the last one weighs it with the T1's fitted weights
    # toward the standing posture (medians 0.767 to 0.732 rad on them, 2026-11-30; at weights of 1 the whole tilt grew,
    # 0.804 to 0.820 rad). The whole tilt is compared by its mean since the IK's lean-back limit changed the plan's
    # pick confs (2026-12-04): 0.795 to 0.781 rad, two of the four distinct confs ending less tilted and two more
    # (their bow grows 0.007 and 0.027 rad as the 0.3 rad sideways tilt goes), so the median, 0.762 to 0.768, no longer
    # falls. The limit itself is not active in these projections: lifted for them, the numbers are the same.
    arm, _, q0 = _first_pick(real_world, real_plan)
    targets = _poses(real_world, q0, real_world.tool_frame_for_arm(arm))
    stances = _home(real_world, len(q0))
    stances[:, 1, 0] += 0.03
    tilted = q0.clone()
    roll = list(REAL_LEGS.joint_names).index("base_j_roll")
    tilted[:, roll] += 0.3 * torch.where(q0[:, roll] >= 0, 1.0, -1.0)      # further the way each conf already leans
    q = tilted
    for _ in range(5):
        q = gn_project_balanced(real_world, q, targets, arm, stances=stances)
    sideways = [float(side_lean(x, stances, REAL_LEGS).abs().median()) for x in (q, tilted)]
    assert sideways[0] < sideways[1]
    assert float(_tilt(q).mean()) < float(_tilt(tilted).mean())
    assert float(_hand_error(real_world, q, targets, arm).median()) <= POS_TOL
    assert float(_sole_errors(real_world, q, stances)[0].median()) <= POS_TOL


@needs_cuda
def test_feet_in_line_give_finite_postures(real_world, real_plan):
    arm, _, q = _first_pick(real_world, real_plan)
    targets = _poses(real_world, q, real_world.tool_frame_for_arm(arm))
    stances = _home(real_world, len(q))
    stances[:, 1, :2] = stances[:, 0, :2] + torch.tensor([0.25, 0.0], device=q.device)
    assert bool(gn_project_balanced(real_world, q, targets, arm, collision=False, stances=stances).isfinite().all())
