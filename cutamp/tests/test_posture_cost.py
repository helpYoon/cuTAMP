"""Tests of the standing posture and the offset from it."""

import dataclasses
import math

import pytest
import torch

from cutamp.robots import load_t2
from cutamp.stepping.step_set import step_set_fingerprint
from cutamp.tests.conftest import home_stance

F64 = torch.float64


def test_standing_posture_on_the_home_stance_is_home():
    from cutamp.optimization.objective.posture_cost import standing_posture
    m = load_t2()
    stance = home_stance(m)[None]
    assert torch.equal(standing_posture(m, stance, heading=0.0), torch.tensor([m.home], dtype=F64))


def test_standing_posture_carried_by_a_shift_and_a_quarter_turn():
    from cutamp.optimization.objective.posture_cost import standing_posture
    m = load_t2()
    (mid_x, y, _), _ = home_stance(m).tolist()
    home = dict(zip(m.joint_names, m.home))
    cx, cy, h = mid_x + 0.3, 0.2, math.pi / 2
    # the home soles turned by h about (cx, cy)
    stance = torch.tensor([[[cx - y * math.sin(h), cy + y * math.cos(h), h],
                            [cx + y * math.sin(h), cy - y * math.cos(h), h]]], dtype=F64)
    s = dict(zip(m.joint_names, standing_posture(m, stance, heading=0.0)[0].tolist()))
    assert s["base_j_x"] == pytest.approx(mid_x + 0.3 - home["base_j_y"], abs=1e-12)
    assert s["base_j_y"] == pytest.approx(0.2 + (home["base_j_x"] - mid_x), abs=1e-12)
    assert s["base_j_yaw"] == pytest.approx(home["base_j_yaw"] + h, abs=1e-12)
    assert abs(s["base_j_pitch"]) < 1e-15
    assert s["base_j_roll"] == pytest.approx(0.05, abs=1e-12)
    moved = {"base_j_x", "base_j_y", "base_j_yaw", "base_j_pitch", "base_j_roll"}
    assert all(s[n] == home[n] for n in m.joint_names if n not in moved)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_offset_can_be_recorded_in_a_cuda_graph():
    """After a first call, the standing posture copies nothing from the host and replays inside a CUDA graph."""
    from cutamp.optimization.objective.posture_cost import posture_offset, standing_posture
    m = load_t2()
    stance = home_stance(m)[None].cuda()
    q, heading = torch.tensor([m.home], dtype=F64, device="cuda"), torch.zeros(1, dtype=F64, device="cuda")
    q[0, m.right_arm.start] += 0.2
    first = posture_offset(q, standing_posture(m, stance, heading=heading), m)
    assert first[0, m.right_arm.start].item() == pytest.approx(0.2, rel=1e-12)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = posture_offset(q, standing_posture(m, stance, heading=heading), m)
    q[0, m.right_arm.start] += 0.1
    graph.replay()
    assert out[0, m.right_arm.start].item() == pytest.approx(0.3, rel=1e-12)


def test_a_turn_across_pi_is_offset_its_short_way():
    from cutamp.optimization.objective.posture_cost import posture_offset, standing_posture
    m = load_t2()
    yaw = math.radians(-179)
    stance = torch.tensor([[[0.0, 0.1, yaw], [0.0, -0.1, yaw]]], dtype=F64)
    standing = standing_posture(m, stance, heading=0.0)
    q = standing.clone()
    i = m.joint_names.index("base_j_yaw")
    q[0, i] = m.home[i] + math.radians(179)
    assert posture_offset(q, standing, m)[0, i].item() == pytest.approx(-math.radians(2), rel=1e-9)


def test_step_set_fingerprint_covers_the_reach_table_but_not_comments(tmp_path):
    """The step set's fingerprint changes with people's reach table but not with a comment in the cuRobo config."""
    model = load_t2(); before = step_set_fingerprint(model)
    cfg = tmp_path / model.cfg_path.name; cfg.write_text("# a comment\n" + model.cfg_path.read_text())
    assert step_set_fingerprint(dataclasses.replace(model, cfg_path=cfg)) == before
    copy = tmp_path / "human_reaches.npz"; copy.write_bytes(model.reaches.read_bytes() + b"0")
    assert step_set_fingerprint(dataclasses.replace(model, reaches=copy)) != before
