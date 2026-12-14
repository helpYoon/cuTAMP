"""Tests of the functional stability region and of trajopt's balance costs on it."""

import math

import pytest
import torch

from cutamp.robots import load_t2
from cutamp.robots.model import hip_height
from cutamp.tests.conftest import home_stance

MODEL = load_t2()
SOLE_BOX = MODEL.sole_box
HOME_SOLES = home_stance(MODEL)
#: Soles side by side at y = +-0.1 about the origin, the costs' stance.
SIDE_BY_SIDE = ((0.0, 0.1, 0.0), (0.0, -0.1, 0.0))
#: Where the region ends as shares of the hull's half length behind and half width beside, from the paper's table.
BACK_UPRIGHT, BACK_DEEPEST, SIDE_UPRIGHT, SIDE_DEEPEST = 0.610, 0.595, 0.678, 0.4485


def _barrier(depth):
    """Return ``com_barrier`` by hand for a point ``depth`` metres inside the region."""
    return max(0.02 - depth, 0.0) ** 2 + max(-depth, 0.0) ** 2


def _margin(point, soles=HOME_SOLES, hip=100.0):
    from cutamp.optimization.objective.balance import functional_region_planes, margin_from_support_planes

    point = torch.as_tensor(point, dtype=torch.float64)
    hip = torch.as_tensor(hip, dtype=torch.float64)
    return margin_from_support_planes(point, *functional_region_planes(soles, SOLE_BOX, hip))


def test_the_limits_are_the_papers_figure_interpolated_and_clamped():
    from cutamp.optimization.objective.balance import functional_limits

    at = lambda h: functional_limits(torch.tensor(float(h), dtype=torch.float64)).tolist()
    assert at(100) == pytest.approx([0.407, 0.678, 0.610]) and at(0) == pytest.approx([0.187, 0.4485, 0.595])
    assert at(55) == pytest.approx([(0.424 + 0.451) / 2, (0.521 + 0.5665) / 2, (0.570 + 0.616) / 2])
    assert at(130) == at(100) and at(-20) == at(0)


def test_a_non_finite_hip_height_reads_as_upright():
    """A non-finite hip height reads as upright instead of indexing the table."""
    from cutamp.optimization.objective.balance import functional_limits

    hips = torch.tensor([float("nan"), float("inf"), float("-inf"), 100.0], dtype=torch.float64)
    limits = functional_limits(hips)
    assert limits.isfinite().all() and (limits == limits[-1]).all()


@pytest.mark.parametrize("hip,forward,sideways,backward", [(100.0, 0.407, 0.678, 0.610), (0.0, 0.187, 0.4485, 0.595)])
def test_the_region_at_the_home_stance_ends_at_the_limits_share_of_the_way_to_each_edge(hip, forward, sideways, backward):
    half_x, half_y, cx = SOLE_BOX[0] / 2, HOME_SOLES[0, 1].item() + SOLE_BOX[1] / 2, HOME_SOLES[0, 0].item()
    eps = 1e-4
    for direction, reach in (((1, 0), forward * half_x), ((-1, 0), backward * half_x), ((0, 1), sideways * half_y),
                             ((0, -1), sideways * half_y)):
        ends = [(cx + direction[0] * (reach + sign * eps), direction[1] * (reach + sign * eps)) for sign in (-1, 1)]
        inside, outside = (_margin(end, hip=hip).item() for end in ends)
        assert inside > 0 > outside and inside == pytest.approx(eps, abs=1e-9) == pytest.approx(-outside, abs=1e-9)
    assert _margin((cx, 0.0), hip=hip).item() == pytest.approx(min(forward * half_x, backward * half_x, sideways * half_y))


def test_the_region_shrinks_toward_the_toes_as_the_hips_drop():
    point = (HOME_SOLES[0, 0].item() + 0.03, 0.0)  # 3 cm ahead of the centre
    margins = [_margin(point, hip=h).item() for h in (100.0, 40.0, 20.0, 10.0, 0.0)]
    assert margins[0] > 0 and margins[-1] < 0 and margins[1] > margins[2] > margins[3] > margins[4]


def test_the_region_is_not_empty_on_stepped_stances():
    """The region of random staggered, toed-out stances at random hip heights is never empty."""
    from cutamp.optimization.objective.balance import (
        functional_region_planes,
        margin_from_support_planes,
        physical_support_centroid,
    )

    g = torch.Generator().manual_seed(0)
    n = 400
    soles = HOME_SOLES.repeat(n, 1, 1)
    soles[:, 1, 0] += (torch.rand(n, generator=g, dtype=torch.float64) - 0.5) * 0.6
    soles[:, 1, 1] -= torch.rand(n, generator=g, dtype=torch.float64) * 0.25
    soles[:, 1, 2] -= torch.rand(n, generator=g, dtype=torch.float64) * 0.6
    hip = torch.rand(n, generator=g, dtype=torch.float64) * 100
    centre = physical_support_centroid(soles, SOLE_BOX)
    points = centre[:, None] + (torch.rand(n, 300, 2, generator=g, dtype=torch.float64) - 0.5) * 0.7
    region = (x[:, None] for x in functional_region_planes(soles, SOLE_BOX, hip))
    inside = margin_from_support_planes(points, *region) >= 0
    assert inside.any(1).all() and inside.sum() > 5000, (int(inside.any(1).sum()), int(inside.sum()))


def test_the_region_moves_and_turns_with_the_stance():
    c, s, shift = math.cos(0.7), math.sin(0.7), torch.tensor([0.4, -0.3], dtype=torch.float64)
    turn = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    moved = torch.cat((HOME_SOLES[:, :2] @ turn.T + shift, HOME_SOLES[:, 2:] + 0.7), 1)
    for point in ((0.05, 0.02), (-0.06, -0.09), (0.0, 0.12)):
        there = torch.tensor(point, dtype=torch.float64) @ turn.T + shift
        assert _margin(there, moved, 35.0).item() == pytest.approx(_margin(point, hip=35.0).item(), abs=1e-12)


def test_the_margin_has_finite_slopes_in_the_centre_of_mass_the_stance_and_the_hip_height():
    point = torch.tensor([HOME_SOLES[0, 0].item() + 0.04, 0.01], dtype=torch.float64, requires_grad=True)
    soles = HOME_SOLES.clone().requires_grad_(True)
    hip = torch.tensor(15.0, dtype=torch.float64, requires_grad=True)
    margin = _margin(point, soles, hip)
    grads = torch.autograd.grad(margin, (point, soles, hip))
    assert all(torch.isfinite(g).all() for g in grads)
    assert grads[0][0].item() == pytest.approx(-1.0) and grads[2].item() > 0  # rising buys room toward the toes


def test_trajopts_balance_cost_walls_the_region_at_each_frames_hip_height():
    """cuRobo's balance cost is ``com_barrier`` on the stance's functional region at each frame's own hip height."""
    from types import SimpleNamespace

    from curobo.types import DeviceCfg

    from cutamp.optimization.objective.balance import ComOverAchievedStanceCost, ComOverStanceCostCfg

    half_x, half_y = SOLE_BOX[0] / 2, 0.1 + SOLE_BOX[1] / 2
    z = MODEL.joint_names.index("base_j_z")
    cfg = ComOverStanceCostCfg(weight=[1.0], device_cfg=DeviceCfg(device=torch.device("cpu")))
    cost = ComOverAchievedStanceCost(cfg, torch.tensor(SIDE_BY_SIDE), MODEL, heading=0.0)
    upright = torch.tensor(MODEL.home, dtype=torch.float32)
    deepest = upright.clone()
    deepest[z] -= hip_height(MODEL, upright) - MODEL.hip_heights[1]
    com = torch.zeros(1, 4, 4)
    com[0, :2, 0] = -0.06  # behind the centre, upright and then at the deepest squat
    com[0, 2:, 1] = 0.07   # to the left, upright and then at the deepest squat
    state = SimpleNamespace(cuda_robot_model_state=SimpleNamespace(robot_com=com),
                            joint_state=SimpleNamespace(position=torch.stack([upright, deepest, upright, deepest])[None]))
    depths = (BACK_UPRIGHT * half_x - 0.06, BACK_DEEPEST * half_x - 0.06, SIDE_UPRIGHT * half_y - 0.07,
              SIDE_DEEPEST * half_y - 0.07)
    assert 0 < depths[0] < 0.02 and 0 < depths[1] < 0.02 and depths[2] > 0.02 and depths[3] < 0  # band, free, outside
    expected = torch.tensor([_barrier(d) for d in depths])
    torch.testing.assert_close(cost.forward(state)[0, :, 0], expected, rtol=1e-3, atol=1e-8)
    # half way down the same left point is in the barrier's band, so the cost falls as the trunk rises
    half = upright.clone()
    half[z] -= hip_height(MODEL, upright) - sum(MODEL.hip_heights) / 2
    half = half[None, None].requires_grad_(True)
    state = SimpleNamespace(cuda_robot_model_state=SimpleNamespace(robot_com=com[:, 3:]),
                            joint_state=SimpleNamespace(position=half))
    penalty = cost.forward(state).sum()
    depth = 0.521 * half_y - 0.07
    assert 0 < depth < 0.02
    assert penalty.item() == pytest.approx(_barrier(depth), rel=2e-3)
    slope = torch.autograd.grad(penalty, half)[0][0, 0, z]
    assert torch.isfinite(slope) and slope < 0


def _zmp_cost():
    """Return trajopt's ZMP cost at weight 1 on the CPU for :data:`SIDE_BY_SIDE`."""
    from curobo.types import DeviceCfg

    from cutamp.optimization.objective.balance import ComOverStanceCostCfg, ZmpOverAchievedStanceCost

    cfg = ComOverStanceCostCfg(weight=[1.0], device_cfg=DeviceCfg(device=torch.device("cpu")))
    return ZmpOverAchievedStanceCost(cfg, torch.tensor(SIDE_BY_SIDE), MODEL, support_tool=0,
                                     joint_names=MODEL.joint_names, heading=0.0)


def test_the_zmp_cost_refuses_trajopt_frames_in_another_joint_order():
    """The ZMP cost refuses trajopt joints that are not in the model's order."""
    from curobo.types import DeviceCfg

    from cutamp.optimization.objective.balance import ComOverStanceCostCfg, ZmpOverAchievedStanceCost

    names = list(MODEL.joint_names)
    base_last = names[MODEL.base.stop:] + names[MODEL.base]
    cfg = ComOverStanceCostCfg(weight=[1.0], device_cfg=DeviceCfg(device=torch.device("cpu")))
    with pytest.raises(ValueError, match="joint order"):
        ZmpOverAchievedStanceCost(cfg, HOME_SOLES.float(), MODEL, support_tool=0, joint_names=base_last, heading=0.0)


def _floor_state(fz, zmp, com):
    """Return a trajopt state at home whose floor wrench has upward force ``fz`` and ZMP ``zmp``, its mass centre at
    ``com``."""
    from types import SimpleNamespace

    from cutamp.motion.floor_wrench import base_axes

    base = list(range(len(MODEL.joint_names)))[MODEL.base]
    q = torch.tensor(MODEL.home, dtype=torch.float32).repeat(len(fz), 1)
    force = torch.stack([torch.full_like(fz, 30.0), torch.full_like(fz, -20.0), fz], -1)
    about_origin = torch.stack([zmp[:, 1] * fz, -zmp[:, 0] * fz, torch.zeros_like(fz)], -1)
    pelvis, pitch, roll = q[:, base[:3]], q[:, base[3]], q[:, base[4]]
    moment = about_origin - torch.linalg.cross(pelvis, force)  # about the pelvis, where base_wrench reads it
    tau = torch.zeros_like(q)
    tau[:, base[:3]] = force
    tau[:, base[3:]] = torch.stack([(axis * moment).sum(-1) for axis in base_axes(pitch, roll)], -1)
    support = SimpleNamespace(position=torch.zeros(1, len(fz), 1, 3),
                              quaternion=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(1, len(fz), 1, 4))
    robot_com = torch.cat([com, torch.zeros(len(fz), 2)], -1)[None]
    return SimpleNamespace(joint_state=SimpleNamespace(position=q[None]), free_joint_torque=tau[None],
                           cuda_robot_model_state=SimpleNamespace(tool_poses=support, robot_com=robot_com))


def test_trajopts_zmp_cost_walls_the_region_and_counts_a_lifting_floor_as_outside():
    """cuRobo's ZMP cost is the barrier plus the pull inside ``ends_depth``, a lifting or pulling floor counting out."""
    from cutamp.optimization.objective.balance import ZMP_PULL as pull

    cost = _zmp_cost()
    cost.ends_depth.fill_(0.04)
    fz = torch.tensor([300.0, 300.0, 300.0, 0.0, -50.0])
    zmp = torch.tensor([[0.0, 0.0], [-0.06, 0.0], [-0.08, 0.0], [0.0, 0.0], [0.0, 0.0]])
    got = cost.forward(_floor_state(fz, zmp, torch.zeros(5, 2)))[0, :, 0]
    back = BACK_UPRIGHT * SOLE_BOX[0] / 2
    assert 0.407 * SOLE_BOX[0] / 2 > 0.04  # the centre's nearest side is the front, deeper than ends_depth
    expected = torch.tensor([0.0] + [_barrier(back - x) + pull * (0.04 - (back - x)) ** 2 for x in (0.06, 0.08)])
    torch.testing.assert_close(got[:3], expected, rtol=1e-3, atol=1e-8)
    assert got[3] > 0 and got[4] > 0


def test_curobos_success_test_fails_a_frame_whose_mass_centre_or_zmp_is_outside():
    """cuRobo's balance success test is zero while the mass centre and ZMP are inside, else the larger distance out."""
    cost = _zmp_cost()
    fz = torch.full((4,), 300.0)
    zmp = torch.tensor([[-0.06, 0.0], [-0.08, 0.0], [-0.06, 0.0], [0.0, 0.0]])
    com = torch.tensor([[-0.06, 0.0], [-0.06, 0.0], [-0.08, 0.0], [0.0, 0.0]])
    got = cost.violation(_floor_state(fz, zmp, com))[0]
    out = 0.08 - BACK_UPRIGHT * SOLE_BOX[0] / 2
    assert 0.06 < BACK_UPRIGHT * SOLE_BOX[0] / 2 < 0.08
    torch.testing.assert_close(got, torch.tensor([0.0, out, out, 0.0]), rtol=1e-3, atol=1e-7)
