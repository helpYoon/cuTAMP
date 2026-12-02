"""The functional stability region: the hip height it reads and the region it builds."""

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from cutamp.robots.t1 import (HIP_HEIGHT_DEEPEST, HIP_HEIGHT_UPRIGHT, HIP_POINT_IN_TRUNK, REAL_LEGS, hip_height,
                              hip_height_percent, trunk_pose_from_q)
from cutamp.tests.conftest import needs_cuda

SOLE_BOX = (0.2249, 0.1)
HOME_SOLES = torch.tensor([[0.0101, 0.10625, 0.0], [0.0101, -0.10625, 0.0]], dtype=torch.float64)


def test_the_hip_point_is_the_waist_joints_origin_between_the_two_hips():
    urdf = ET.parse(REAL_LEGS.asset_root / "t1_planner.urdf")
    origin = lambda name: np.fromstring(urdf.find(f"joint[@name='{name}']").find("origin").get("xyz"), sep=" ")
    assert urdf.find("joint[@name='Waist']").find("parent").get("link") == "Trunk"
    np.testing.assert_allclose(origin("Waist"), HIP_POINT_IN_TRUNK)
    np.testing.assert_allclose(origin("Left_Hip_Pitch") + origin("Right_Hip_Pitch"), 0)  # either side of that origin
    assert urdf.find("joint[@name='Waist']").find("axis").get("xyz").split() == ["0", "0", "1"]


def test_hip_height_is_the_trunk_pose_applied_to_the_hip_point():
    torch.manual_seed(0)
    q = torch.zeros(64, len(REAL_LEGS.joint_names), dtype=torch.float64)
    names = REAL_LEGS.joint_names
    for joint, spread in (("x", 1.0), ("y", 1.0), ("z", 0.3), ("pitch", 1.0), ("roll", 0.6), ("yaw", 3.0)):
        q[:, names.index(f"base_j_{joint}")] = (torch.rand(64, dtype=torch.float64) - 0.5) * 2 * spread
    q[:, names.index("base_j_z")] += 0.6
    expected = (trunk_pose_from_q(REAL_LEGS, q) @ torch.tensor([*HIP_POINT_IN_TRUNK, 1.0], dtype=torch.float64))[:, 2]
    torch.testing.assert_close(hip_height(REAL_LEGS, q), expected, atol=1e-12, rtol=0)


def test_hip_height_percent_runs_from_the_deepest_squat_to_upright():
    home = torch.tensor(REAL_LEGS.home, dtype=torch.float64)
    assert hip_height(REAL_LEGS, home).item() == pytest.approx(HIP_HEIGHT_UPRIGHT, abs=5e-4)
    assert hip_height_percent(REAL_LEGS, home).item() == pytest.approx(100, abs=0.2)
    low = home.clone()
    low[REAL_LEGS.joint_names.index("base_j_z")] -= HIP_HEIGHT_UPRIGHT - HIP_HEIGHT_DEEPEST
    assert hip_height_percent(REAL_LEGS, low).item() == pytest.approx(0, abs=0.2)


@needs_cuda
def test_the_deepest_hip_height_is_the_knee_limits_squat_on_flat_soles():
    from cutamp.utils.reachability_fk import HandMapSampler, PostureSeed, _sole_transforms

    sampler = HandMapSampler(REAL_LEGS, samples=1)
    names = sampler.joint_names
    knee = float(sampler.limits[1, names.index("Left_Knee_Pitch")])
    lo, hi = sampler.limits[:, names.index("Left_Ankle_Pitch")]
    goals = sampler.cfg.to_device(_sole_transforms(np.asarray(sampler.home_soles)))
    heights = []
    for ankle in np.linspace(lo, hi, 13):
        q = sampler._planted_pose(goals, PostureSeed(0.6, knee, float(ankle)))
        if q is not None:
            heights.append(hip_height(REAL_LEGS, q.double().cpu()).item())
    assert min(heights) == pytest.approx(HIP_HEIGHT_DEEPEST, abs=1e-3)


# ---------------------------------------------------------------- the region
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
    """A non-finite posture's NaN hip height indexed the table (a device-side assert on the GPU, which kills the
    process); it reads as upright, and such a row still fails the hand and sole checks."""
    from cutamp.optimization.objective.balance import functional_limits

    hips = torch.tensor([float("nan"), float("inf"), float("-inf"), 100.0], dtype=torch.float64)
    limits = functional_limits(hips)
    assert limits.isfinite().all() and (limits == limits[-1]).all()


@pytest.mark.parametrize("hip,forward,sideways,backward", [(100.0, 0.407, 0.678, 0.610), (0.0, 0.187, 0.4485, 0.595)])
def test_the_region_at_the_home_stance_ends_at_the_limits_share_of_the_way_to_each_edge(hip, forward, sideways, backward):
    half_x, half_y, cx = SOLE_BOX[0] / 2, 0.10625 + SOLE_BOX[1] / 2, 0.0101
    eps = 1e-4
    for direction, reach in (((1, 0), forward * half_x), ((-1, 0), backward * half_x), ((0, 1), sideways * half_y),
                             ((0, -1), sideways * half_y)):
        ends = [(cx + direction[0] * (reach + sign * eps), direction[1] * (reach + sign * eps)) for sign in (-1, 1)]
        inside, outside = (_margin(end, hip=hip).item() for end in ends)
        assert inside > 0 > outside and inside == pytest.approx(eps, abs=1e-9) == pytest.approx(-outside, abs=1e-9)
    assert _margin((cx, 0.0), hip=hip).item() == pytest.approx(min(forward * half_x, backward * half_x, sideways * half_y))


def test_the_region_shrinks_toward_the_toes_as_the_hips_drop():
    point = (0.0101 + 0.03, 0.0)  # 3 cm ahead of the centre
    margins = [_margin(point, hip=h).item() for h in (100.0, 40.0, 20.0, 10.0, 0.0)]
    assert margins[0] > 0 and margins[-1] < 0 and margins[1] > margins[2] > margins[3] > margins[4]


def test_the_region_is_not_empty_on_stepped_stances():
    """Staggered, toed-out stances at random hip heights (the right foot up to 0.3 m ahead or behind, up to 0.25 m
    further out, its toes out up to 0.6 rad): each stance's region holds some of 300 random points within 0.35 m of
    the soles' centre, and over 5000 of the 120000 lie inside in all, the bounds of the stepped-stance test Task 4
    removed with the old region. An empty region would make every stepped stance infeasible."""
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
    point = torch.tensor([0.0101 + 0.04, 0.01], dtype=torch.float64, requires_grad=True)
    soles = HOME_SOLES.clone().requires_grad_(True)
    hip = torch.tensor(15.0, dtype=torch.float64, requires_grad=True)
    margin = _margin(point, soles, hip)
    grads = torch.autograd.grad(margin, (point, soles, hip))
    assert all(torch.isfinite(g).all() for g in grads)
    assert grads[0][0].item() == pytest.approx(-1.0) and grads[2].item() > 0  # rising buys room toward the toes


def test_trajopts_balance_cost_walls_the_region_at_each_frames_hip_height():
    """cuRobo's balance cost (``ComOverAchievedStanceCost``) is ``com_barrier`` on the functional stability region of
    the stance, each frame at its own hip height: the rule the pick and place postures are held to. By hand from the
    paper's table: soles side by side at y = +-0.1 give a hull 0.11245 by 0.15 m about the origin, so the region ends
    0.610 x 0.11245 = 0.0685945 m behind it upright and 0.595 x 0.11245 = 0.06690775 m at the deepest squat, and
    0.678 x 0.15 = 0.1017 m and 0.4485 x 0.15 = 0.067275 m to each side. The barrier starts 0.02 m inside."""
    from types import SimpleNamespace

    from curobo.types import DeviceCfg

    from cutamp.optimization.objective.balance import ComOverAchievedStanceCost, ComOverStanceCostCfg

    soles = torch.tensor([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]])
    cfg = ComOverStanceCostCfg(weight=[1.0], device_cfg=DeviceCfg(device=torch.device("cpu")))
    cost = ComOverAchievedStanceCost(cfg, soles, REAL_LEGS)
    upright = torch.tensor(REAL_LEGS.home, dtype=torch.float32)
    deepest = upright.clone()
    deepest[REAL_LEGS.joint_names.index("base_j_z")] -= hip_height(REAL_LEGS, upright) - HIP_HEIGHT_DEEPEST
    com = torch.zeros(1, 4, 4)
    com[0, :2, 0] = -0.06  # behind the centre: upright, then at the deepest squat
    com[0, 2:, 1] = 0.07   # to the left: upright, then at the deepest squat
    state = SimpleNamespace(cuda_robot_model_state=SimpleNamespace(robot_com=com),
                            joint_state=SimpleNamespace(position=torch.stack([upright, deepest, upright, deepest])[None]))
    expected = torch.tensor([(0.02 - 0.0085945) ** 2, (0.02 - 0.00690775) ** 2, 0.0, 0.002725**2 + 0.022725**2])
    torch.testing.assert_close(cost.forward(state)[0, :, 0], expected, rtol=1e-3, atol=1e-8)
    # The hip height carries a slope, as in the postures' constraint. Half way down (50 %: 0.521 x 0.15 = 0.07815 m
    # to each side) the same point to the left is 8.15 mm inside, in the barrier's band, and rising widens the region
    # sideways (0.4995 at 40 %, 0.5665 at 60 %), so the cost falls with the Trunk's height.
    half = upright.clone()
    half[REAL_LEGS.joint_names.index("base_j_z")] -= hip_height(REAL_LEGS, upright) - (HIP_HEIGHT_UPRIGHT + HIP_HEIGHT_DEEPEST) / 2
    half = half[None, None].requires_grad_(True)
    state = SimpleNamespace(cuda_robot_model_state=SimpleNamespace(robot_com=com[:, 3:]),
                            joint_state=SimpleNamespace(position=half))
    penalty = cost.forward(state).sum()
    assert penalty.item() == pytest.approx((0.02 - 0.00815) ** 2, rel=2e-3)
    slope = torch.autograd.grad(penalty, half)[0][0, 0, REAL_LEGS.joint_names.index("base_j_z")]
    assert torch.isfinite(slope) and slope < 0


def _zmp_cost():
    """trajopt's ZMP cost at weight 1, on the CPU, for soles side by side at y = +-0.1 (the support frame is tool 0)."""
    from curobo.types import DeviceCfg

    from cutamp.optimization.objective.balance import ComOverStanceCostCfg, ZmpOverAchievedStanceCost

    soles = torch.tensor([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]])
    cfg = ComOverStanceCostCfg(weight=[1.0], device_cfg=DeviceCfg(device=torch.device("cpu")))
    return ZmpOverAchievedStanceCost(cfg, soles, REAL_LEGS, support_tool=0, joint_names=REAL_LEGS.joint_names)


def test_the_zmp_cost_refuses_trajopt_frames_in_another_joint_order():
    """The ZMP cost reads the floor's wrench from the columns of the model's base joints and the hip height by the
    model's order, so trajopt's joints must come in the model's order: with the base joints last, the cost is not
    built."""
    from curobo.types import DeviceCfg

    from cutamp.optimization.objective.balance import ComOverStanceCostCfg, ZmpOverAchievedStanceCost

    names = list(REAL_LEGS.joint_names)
    base_last = names[REAL_LEGS.base.stop:] + names[REAL_LEGS.base]
    cfg = ComOverStanceCostCfg(weight=[1.0], device_cfg=DeviceCfg(device=torch.device("cpu")))
    with pytest.raises(ValueError, match="joint order"):
        ZmpOverAchievedStanceCost(cfg, HOME_SOLES.float(), REAL_LEGS, support_tool=0, joint_names=base_last)


def _floor_state(fz, zmp, com):
    """A trajopt state of ``len(fz)`` frames at the home posture whose floor wrench has upward force ``fz`` ``[T]``
    and ZMP ``zmp`` ``[T, 2]`` (with a sideways push, so the pelvis's lever counts), its mass centre at ``com``
    ``[T, 2]``, and its support frame level at the origin: the base torques are built from that wrench."""
    from types import SimpleNamespace

    from cutamp.motion.floor_wrench import base_axes

    q = torch.tensor(REAL_LEGS.home, dtype=torch.float32).repeat(len(fz), 1)
    force = torch.stack([torch.full_like(fz, 30.0), torch.full_like(fz, -20.0), fz], -1)
    about_origin = torch.stack([zmp[:, 1] * fz, -zmp[:, 0] * fz, torch.zeros_like(fz)], -1)
    pelvis, pitch, roll = q[:, :3], q[:, 3], q[:, 4]
    moment = about_origin - torch.linalg.cross(pelvis, force)  # about the pelvis, where base_wrench reads it
    tau = torch.zeros_like(q)
    tau[:, :3] = force
    tau[:, 3:6] = torch.stack([(axis * moment).sum(-1) for axis in base_axes(pitch, roll)], -1)
    support = SimpleNamespace(position=torch.zeros(1, len(fz), 1, 3),
                              quaternion=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(1, len(fz), 1, 4))
    robot_com = torch.cat([com, torch.zeros(len(fz), 2)], -1)[None]
    return SimpleNamespace(joint_state=SimpleNamespace(position=q[None]), free_joint_torque=tau[None],
                           cuda_robot_model_state=SimpleNamespace(tool_poses=support, robot_com=robot_com))


def test_trajopts_zmp_cost_walls_the_region_and_counts_a_lifting_floor_as_outside():
    """cuRobo's ZMP cost (``ZmpOverAchievedStanceCost``) is ``com_barrier`` of the exact ZMP's distance past the same
    region, the ZMP read from the floor's wrench (RNEA's free base torques, ``floor_wrench.base_wrench``) about the
    support frame. Each frame's base torques are built from a wrench whose ZMP is known, with a sideways push so the
    pelvis's lever counts. On the stance above, upright: at the centre it costs nothing, 6 cm behind it is in the
    barrier's band, and 8 cm behind it is 0.0114055 m outside. A floor that pushes with no force, or pulls, has no ZMP:
    the frame is outside."""
    cost = _zmp_cost()
    fz = torch.tensor([300.0, 300.0, 300.0, 0.0, -50.0])
    zmp = torch.tensor([[0.0, 0.0], [-0.06, 0.0], [-0.08, 0.0], [0.0, 0.0], [0.0, 0.0]])
    got = cost.forward(_floor_state(fz, zmp, torch.zeros(5, 2)))[0, :, 0]
    expected = torch.tensor([0.0, (0.02 - 0.0085945) ** 2, 0.0114055**2 + 0.0314055**2])
    torch.testing.assert_close(got[:3], expected, rtol=1e-3, atol=1e-8)
    assert got[3] > 0 and got[4] > 0


def test_curobos_success_test_fails_a_frame_whose_mass_centre_or_zmp_is_outside():
    """The balance constraint of cuRobo's success test (``ZmpOverAchievedStanceCost.violation``): zero while both the
    mass centre and the ZMP are inside the region, else the distance of whichever is further outside. Upright on the
    stance above the region ends 0.0685945 m behind the centre: 8 cm behind is 0.0114055 m outside, 6 cm is inside."""
    cost = _zmp_cost()
    fz = torch.full((4,), 300.0)
    zmp = torch.tensor([[-0.06, 0.0], [-0.08, 0.0], [-0.06, 0.0], [0.0, 0.0]])
    com = torch.tensor([[-0.06, 0.0], [-0.06, 0.0], [-0.08, 0.0], [0.0, 0.0]])
    got = cost.violation(_floor_state(fz, zmp, com))[0]
    torch.testing.assert_close(got, torch.tensor([0.0, 0.0114055, 0.0114055, 0.0]), rtol=1e-3, atol=1e-7)
