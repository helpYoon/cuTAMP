"""The human posture cost: each robot's weights file, the reader, and the standing posture the cost measures from."""

import dataclasses
import json
import math

import pytest
import torch
from curobo.config_io import load_yaml

from cutamp.robots import load_model
from cutamp.robots.model import read_human_posture

# The six weights of docs/research_notes/human-reach-bones-seed/t2_fit_posture.json (the T2's fit to the BONES-SEED curve).
T2_W = {"turn": 2.065758241198949, "bend": 19.031318809525203, "shift": 0.7590491428693995,
        "waist_yaw": 45.08151270730186, "waist": 1.1559437526674596, "leg": 12.799424723829246}
T2_FILE = load_model("t2").cfg_path.parent / "human_posture.json"
# The five weights of cutamp/robots/assets/t1_29dof/human_posture.json (the T1's fit to the BONES-SEED curve,
# cutamp/scripts/fit_posture_weights.py --robot t1, 2026-11-30; its record is human_posture_fit.json beside it).
T1_W = {"trunk_turn": 3.6925385030814373, "trunk_bend": 1.0983415363593365, "trunk_shift": 0.48575286860415184,
        "waist_turn": 4.059992130008181, "legs": 0.7209967547038043}
F64 = torch.float64


def home_stance(m):
    block = load_yaml(str(m.cfg_path))["cutamp"]
    mid_x, y = block["home_mid_sole"][0], block["sole_y"]
    return torch.tensor([[[mid_x, y, 0.0], [mid_x, -y, 0.0]]], dtype=F64), mid_x, y


def named(m):
    return dict(zip(m.joint_names, m.posture_weights))


def test_t2_weights_by_joint():
    m = load_model("t2")
    w = named(m)
    assert len(m.posture_weights) == 35
    assert w["base_j_yaw"] == T2_W["turn"]
    assert w["base_j_pitch"] == w["base_j_roll"] == T2_W["bend"]
    assert w["base_j_x"] == w["base_j_y"] == w["base_j_z"] == T2_W["shift"]
    assert w["waist_yaw_joint"] == T2_W["waist_yaw"]
    assert w["waist_pitch_joint"] == w["waist_roll_joint"] == T2_W["waist"]
    assert all(w[n] == T2_W["leg"] for n in m.joint_names[m.legs])
    assert all(w[n] == 1.0 for n in m.joint_names[m.left_arm] + m.joint_names[m.right_arm])


def test_t1_weights_are_its_fit():
    m = load_model("t1")
    w = named(m)
    assert len(m.posture_weights) == 33
    assert w["base_j_yaw"] == T1_W["trunk_turn"]
    assert w["base_j_pitch"] == w["base_j_roll"] == T1_W["trunk_bend"]
    assert w["base_j_x"] == w["base_j_y"] == w["base_j_z"] == T1_W["trunk_shift"]
    assert w["Waist"] == T1_W["waist_turn"]
    assert all(w[n] == T1_W["legs"] for n in m.joint_names[m.legs])
    assert all(w[n] == 1.0 for n in m.joint_names[m.left_arm] + m.joint_names[m.right_arm])


@pytest.mark.parametrize("edit, joint", [
    (lambda g: g["legs"]["joints"].remove("left_knee_pitch_joint"), "left_knee_pitch_joint"),
    (lambda g: g["waist_turn"]["joints"].append("left_hip_pitch_joint"), "left_hip_pitch_joint"),
    (lambda g: g["waist_turn"]["joints"].append("no_such_joint"), "no_such_joint"),
])
def test_a_joint_in_no_group_or_two_is_refused(tmp_path, edit, joint):
    m = load_model("t2")
    data = json.loads(T2_FILE.read_text())
    edit(data["groups"])
    path = tmp_path / "human_posture.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=joint):
        read_human_posture(path, m.joint_names, (m.left_arm, m.right_arm))


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
@pytest.mark.parametrize("group", ["waist_turn", "arm_weight"])
def test_a_weight_not_positive_and_finite_is_refused(tmp_path, group, bad):
    # A weight of 0 leaves a joint free, a negative one rewards a move, one not finite gives NaN postures.
    m = load_model("t2")
    data = json.loads(T2_FILE.read_text())
    if group == "arm_weight":
        data["arm_weight"] = bad
    else:
        data["groups"][group]["weight"] = bad
    path = tmp_path / "human_posture.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=group):
        read_human_posture(path, m.joint_names, (m.left_arm, m.right_arm))


@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_standing_posture_on_the_home_stance_is_home(robot):
    from cutamp.optimization.objective.posture_cost import standing_posture
    m = load_model(robot)
    stance, _, _ = home_stance(m)
    assert torch.equal(standing_posture(m, stance), torch.tensor([m.home], dtype=F64))


def test_standing_posture_carried_by_a_shift_and_a_quarter_turn():
    from cutamp.optimization.objective.posture_cost import standing_posture
    m = load_model("t2")
    _, mid_x, y = home_stance(m)
    home = dict(zip(m.joint_names, m.home))
    cx, cy, h = mid_x + 0.3, 0.2, math.pi / 2
    # the home soles (mid_x, +-y) turned by h about the centre: (cx -+ y sin h, cy +- y cos h)
    stance = torch.tensor([[[cx - y * math.sin(h), cy + y * math.cos(h), h],
                            [cx + y * math.sin(h), cy - y * math.cos(h), h]]], dtype=F64)
    s = dict(zip(m.joint_names, standing_posture(m, stance)[0].tolist()))
    assert s["base_j_x"] == pytest.approx(mid_x + 0.3 - home["base_j_y"], abs=1e-12)
    assert s["base_j_y"] == pytest.approx(0.2 + (home["base_j_x"] - mid_x), abs=1e-12)
    assert s["base_j_yaw"] == pytest.approx(home["base_j_yaw"] + h, abs=1e-12)
    assert abs(s["base_j_pitch"]) < 1e-15
    assert s["base_j_roll"] == pytest.approx(0.05, abs=1e-12)
    moved = {"base_j_x", "base_j_y", "base_j_yaw", "base_j_pitch", "base_j_roll"}
    assert all(s[n] == home[n] for n in m.joint_names if n not in moved)


def test_cost_by_hand():
    from cutamp.optimization.objective.posture_cost import posture_cost
    m = load_model("t2")
    stance, _, _ = home_stance(m)
    q = torch.tensor([m.home], dtype=F64)
    q[0, m.joint_names.index("base_j_yaw")] += 0.1
    q[0, m.joint_names.index("waist_yaw_joint")] += 0.1
    q[0, m.right_arm.start] += 0.2
    want = 0.01 * T2_W["turn"] + 0.01 * T2_W["waist_yaw"] + 0.04 * 1.0
    assert posture_cost(q, stance, m).item() == pytest.approx(want, rel=1e-12)


def test_a_turn_across_pi_costs_its_short_way():
    from cutamp.optimization.objective.posture_cost import posture_cost, standing_posture
    m = load_model("t2")
    yaw = math.radians(-179)
    stance = torch.tensor([[[0.0, 0.1, yaw], [0.0, -0.1, yaw]]], dtype=F64)
    q = standing_posture(m, stance).clone()
    q[0, m.joint_names.index("base_j_yaw")] = m.home[m.joint_names.index("base_j_yaw")] + math.radians(179)
    assert posture_cost(q, stance, m).item() == pytest.approx(math.radians(2) ** 2 * T2_W["turn"], rel=1e-9)


def test_scale_follows_a_replaced_model():
    from cutamp.optimization.objective.posture_cost import posture_scale
    m = load_model("t2")
    before = posture_scale(m, torch.device("cpu")).clone()
    other = dataclasses.replace(m, posture_weights=(4.0,) * 35)
    assert torch.equal(posture_scale(other, torch.device("cpu")), torch.full((35,), 0.5, dtype=F64))
    assert torch.equal(posture_scale(m, torch.device("cpu")), before)


def test_step_set_fingerprint_covers_the_human_posture(tmp_path):
    # The step set is built by the IK, whose last level reads the weights: a set built on other weights is refused.
    # The model is the T1's with its cuRobo YAML and weights file copied to tmp_path (the same asset root).
    import shutil

    from cutamp.robots.t1 import REAL_LEGS
    from cutamp.stepping.step_set import step_set_fingerprint

    for name in (REAL_LEGS.cfg_path.name, "human_posture.json"):
        shutil.copy(REAL_LEGS.cfg_path.parent / name, tmp_path / name)
    model = dataclasses.replace(REAL_LEGS, cfg_path=tmp_path / REAL_LEGS.cfg_path.name)
    assert step_set_fingerprint(model) == step_set_fingerprint()        # the copy stands in for the tree's files
    path = tmp_path / "human_posture.json"
    data = json.loads(path.read_text())
    path.write_text(json.dumps(data))
    before = step_set_fingerprint(model)
    data["groups"]["trunk_turn"]["weight"] = 2.0
    path.write_text(json.dumps(data))
    assert step_set_fingerprint(model) != before
