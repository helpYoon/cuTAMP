import math

import pytest
import roma
import torch

from cutamp.optimization.objective.posture_cost import standing_posture
from cutamp.optimization.objective.posture_lookup import (
    ReachTable, from_stance, look_up, reach_key, reach_tables, stance_shape, standing_spread, to_stance)
from cutamp.robots import load_t2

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
