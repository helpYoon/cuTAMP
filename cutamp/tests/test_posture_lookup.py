import math

import pytest
import roma
import torch

from cutamp.optimization.ik.projection import GN_COM_MARGIN
from cutamp.optimization.objective.balance import functional_region_planes, margin_from_support_planes
from cutamp.optimization.objective.plan_costs import side_lean
from cutamp.optimization.objective.posture_cost import standing_posture
from cutamp.optimization.objective.posture_lookup import (
    ReachTable, from_stance, likeness_cost, look_up, posture_reference, reach_key, reach_tables, stance_shape,
    standing_reference, standing_spread, to_stance)
from cutamp.robots import load_t2
from cutamp.robots.model import hip_height_percent
from cutamp.stepping.chart import from_room, to_room
from cutamp.stepping.stance import stance_joint_limits
from cutamp.tests.conftest import near_reaches, needs_cuda, needs_graspgenx

T2 = load_t2()
def _stances(left, right):  # one [1, 2, 3] stance
    return torch.tensor([[left, right]], dtype=torch.float64)

def test_stagger_is_signed_by_the_reaching_side_and_survives_a_turn():
    s = _stances([0.0, 0.15, 0.0], [0.2, -0.15, 0.0])
    assert stance_shape(s, "right").flatten().tolist() == pytest.approx([0.2, 0.3])
    assert stance_shape(s, "left").flatten().tolist() == pytest.approx([-0.2, 0.3])
    c, n = math.cos(1.0), math.sin(1.0)
    turned = _stances([-0.15 * n, 0.15 * c, 1.0], [0.2 * c + 0.15 * n, 0.2 * n - 0.15 * c, 1.0])
    assert stance_shape(turned, "right").flatten().tolist() == pytest.approx([0.2, 0.3])

def test_the_shape_of_a_batch_is_each_rows_own():
    rows = torch.cat([_stances([0.0, 0.15, 0.0], [0.2, -0.15, 0.0]), _stances([0.0, 0.1, 0.0], [-0.1, -0.1, 0.0]),
                      _stances([0.0, 0.2, 0.0], [0.0, -0.2, 0.0])])
    got = stance_shape(rows, "right")
    assert got.flatten().tolist() == pytest.approx([0.2, 0.3, -0.1, 0.2, 0.0, 0.4])

def test_the_key_by_hand_and_unchanged_when_hand_and_feet_move_together():
    s = _stances([0.0, 0.1, 0.0], [0.0, -0.1, 0.0]); pose = torch.eye(4, dtype=torch.float64)[None].clone()
    pose[0, :3, 3] = torch.tensor([0.4, -0.2, 0.9]); fingers = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    key = reach_key(pose, "right", s, fingers)
    assert key.flatten().tolist() == pytest.approx([0.4, -0.2, 0.9, 0.25, 0.0, 0.0, 0.0, 0.1])
    turn = roma.rotvec_to_rotmat(torch.tensor([0.0, 0.0, 0.7], dtype=torch.float64)); shift = torch.tensor([1.0, 2.0])
    moved = pose.clone(); moved[0, :3, :3] = turn @ pose[0, :3, :3]; moved[0, :3, 3] = turn @ pose[0, :3, 3]; moved[0, :2, 3] += shift
    s2 = s.clone(); s2[0, :, :2] = (turn[:2, :2] @ s[0, :, :2].T).T + shift; s2[0, :, 2] += 0.7
    torch.testing.assert_close(reach_key(moved, "right", s2, fingers), key, atol=1e-9, rtol=0)

def test_a_posture_goes_to_its_stance_and_back_and_standing_looks_the_same_from_every_stance():
    g = torch.Generator().manual_seed(0); B = 8
    stances = torch.rand(B, 2, 3, generator=g, dtype=torch.float64); heading = torch.rand(B, generator=g, dtype=torch.float64)
    q = torch.rand(B, len(T2.joint_names), generator=g, dtype=torch.float64) - 0.5
    torch.testing.assert_close(from_stance(to_stance(q, stances, heading=heading), stances, heading=heading), q, atol=1e-9, rtol=0)
    rel = to_stance(standing_posture(T2, stances, heading=heading), stances, heading=heading)
    same = rel[:1].expand_as(rel); base = [T2.base_index(a) for a in ("pitch", "roll", "yaw")]
    angles = torch.zeros(rel.shape[1], dtype=torch.bool); angles[base] = True
    torch.testing.assert_close(rel[:, ~angles], same[:, ~angles], atol=1e-9, rtol=0)
    # standing_posture carries home's base pitch onto a heading by a small-angle formula while rechart is exact, so the
    # angles agree to the order of the dropped term
    torch.testing.assert_close(rel[:, angles], same[:, angles], atol=T2.home[T2.base_index("pitch")] ** 2, rtol=0)

def test_look_up_weights_the_nearest_reaches_and_blends_the_spread():
    key = torch.zeros(40, 8, dtype=torch.float64); key[8:, 0] = 5.0        # 8 reaches at the query, 32 far away
    posture = torch.zeros(40, 3, dtype=torch.float64); posture[:8] = torch.tensor([1.0, 2.0, 3.0]); posture[8:, 0] = 9.0
    table = ReachTable(key, posture, posture.var(0), torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    got, spread = look_up(table, torch.zeros(1, 8, dtype=torch.float64))
    assert got.flatten().tolist() == pytest.approx([1.0, 2.0, 3.0])
    near = posture[torch.cdist(torch.zeros(1, 8, dtype=torch.float64), key)[0].topk(32, largest=False)[1]].var(0)
    torch.testing.assert_close(spread[0], ((near + posture.var(0)) / 2).sqrt())

def test_a_key_far_from_every_reach_still_returns_a_finite_posture():
    key = torch.rand(40, 8, dtype=torch.float64); posture = torch.rand(40, 3, dtype=torch.float64)
    got, spread = look_up(ReachTable(key, posture, posture.var(0), key[0, :3]), torch.full((2, 8), 50.0, dtype=torch.float64))
    assert torch.isfinite(got).all() and torch.isfinite(spread).all() and (spread > 0).all()


def test_the_tables_load_once_per_model_and_device():
    tables = reach_tables(T2, "cpu")
    assert tables is reach_tables(T2, "cpu") and set(tables) == {"left", "right"}
    assert tables["right"].key.dtype == torch.float64 and tables["right"].posture.shape[1] == len(T2.joint_names)
    assert standing_spread(T2, "cpu").shape == (len(T2.joint_names),)


@needs_cuda
@needs_graspgenx
@pytest.mark.parametrize("arm", ["left", "right"])
def test_the_reference_is_finite_within_limits_and_balanced(world, arm):
    q, target, stances = near_reaches(world, arm); model = world.model
    ref = posture_reference(world, q, target, arm, stances, heading=0.0)
    lower, upper = stance_joint_limits(stances, *world.joint_limits, model=model, heading=torch.zeros(len(q), device=q.device))
    assert all(torch.isfinite(x).all() for x in ref) and (ref.spread > 0).all()
    assert (ref.posture >= lower - 1e-9).all() and (ref.posture <= upper + 1e-9).all()
    other = model.other_arm(arm)
    torch.testing.assert_close(ref.posture[:, other], q[:, other].double())
    planes = functional_region_planes(stances, model.sole_box, hip_height_percent(model, ref.posture.float()))
    assert (margin_from_support_planes(ref.com.to(stances), *planes) >= GN_COM_MARGIN - 1e-6).all()
    torch.testing.assert_close(ref.lean, side_lean(ref.posture, stances, model, heading=0.0))

@needs_cuda
@needs_graspgenx
def test_a_non_finite_target_gets_the_standing_reference_and_touches_no_other_row(world):
    q, target, stances = near_reaches(world, "right"); bad = target.clone(); bad[2, 0, 3] = float("nan")
    ref, clean = posture_reference(world, q, bad, "right", stances, heading=0.0), posture_reference(world, q, target, "right", stances, heading=0.0)
    standing = standing_reference(world.model, stances, heading=0.0)
    keep = torch.arange(len(q), device=q.device) != 2
    for got, want, fallback in zip(ref, clean, standing):
        torch.testing.assert_close(got[keep], want[keep]); torch.testing.assert_close(got[2], fallback[2].to(got))

@needs_cuda
@needs_graspgenx
def test_the_cost_is_zero_at_the_reference_ignores_the_idle_arm_and_counts_spreads(world):
    q, target, stances = near_reaches(world, "right"); model = world.model
    ref = posture_reference(world, q, target, "right", stances, heading=0.0)
    assert likeness_cost(ref.posture, ref, model, "right").abs().max() < 1e-12
    moved = ref.posture.clone(); moved[:, model.left_arm] += 0.5
    assert likeness_cost(moved, ref, model, "right").abs().max() < 1e-12
    knee = model.joint_names.index("right_knee_pitch_joint"); moved = ref.posture.clone(); moved[:, knee] += 2 * ref.spread[:, knee]
    assert likeness_cost(moved, ref, model, "right").tolist() == pytest.approx([4.0] * len(q))

@needs_cuda
@needs_graspgenx
def test_the_reference_is_the_same_posture_in_every_chart(world):
    q, target, stances = near_reaches(world, "right"); h = torch.full((len(q),), 0.9, device=q.device)
    a = posture_reference(world, q, target, "right", stances, heading=0.0)
    b = posture_reference(world, from_room(q, h).float(), target, "right", stances, heading=h)
    torch.testing.assert_close(to_room(b.posture, h), a.posture, atol=1e-6, rtol=0)
    torch.testing.assert_close(b.com, a.com, atol=1e-5, rtol=0)
