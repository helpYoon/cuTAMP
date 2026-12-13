"""The human posture cost: each robot's weights file, the reader, and the standing posture the cost measures from."""

import dataclasses
import json
import math

import pytest
import torch
from curobo.config_io import load_yaml

from cutamp.robots import load_model
from cutamp.robots.model import read_human_posture

# The fifteen weights of cutamp/robots/assets/t2_31dof/human_posture.json (the T2's fit to people's postures at their
# reaches, builders/posture_weights/fit.py --robot t2; its record is human_posture_fit.json beside it).
T2_W = {"base_x": 1758.4171757953256, "base_y": 1.038399808502899, "base_z": 247.73693690157884,
        "base_pitch": 0.4335246943533731, "base_roll": 0.10376831430208536, "base_yaw": 0.4194015338772631,
        "waist_yaw": 131.2837077791432, "waist_roll": 0.16743961868033058, "waist_pitch": 0.6284270051991401,
        "hip_pitch": 0.04317562445462381, "hip_roll": 23.44008373581861, "hip_yaw": 0.23776126877379403,
        "knee": 0.023239639431932385, "ankle_pitch": 0.035769467375457435, "ankle_roll": 251.7255373326237}
T2_FILE = load_model("t2").cfg_path.parent / "human_posture.json"
# The five weights of cutamp/robots/assets/t1_29dof/human_posture.json (the T1's fit to the BONES-SEED curve,
# builders/posture_weights/fit.py --robot t1; its record is human_posture_fit.json beside it).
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
    seen = []
    for group, weight in T2_W.items():  # a base or waist group is its one joint, a leg group a joint and its mirror
        if group.startswith(("base_", "waist_")):
            joints = ["base_j_" + group[5:] if group.startswith("base_") else group + "_joint"]
        else:
            joints = [f"{side}_{'knee_pitch' if group == 'knee' else group}_joint" for side in ("left", "right")]
        assert all(w[n] == weight for n in joints), group
        seen += joints
    arms = m.joint_names[m.left_arm] + m.joint_names[m.right_arm]
    assert sorted(seen) == sorted(n for n in m.joint_names if n not in arms)
    assert all(w[n] == 1.0 for n in arms)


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
    (lambda g: g["knee"]["joints"].remove("left_knee_pitch_joint"), "left_knee_pitch_joint"),
    (lambda g: g["waist_yaw"]["joints"].append("left_hip_pitch_joint"), "left_hip_pitch_joint"),
    (lambda g: g["waist_yaw"]["joints"].append("no_such_joint"), "no_such_joint"),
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
@pytest.mark.parametrize("group", ["waist_yaw", "arm_weight"])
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
    assert torch.equal(standing_posture(m, stance, heading=0.0), torch.tensor([m.home], dtype=F64))


def test_standing_posture_carried_by_a_shift_and_a_quarter_turn():
    from cutamp.optimization.objective.posture_cost import standing_posture
    m = load_model("t2")
    _, mid_x, y = home_stance(m)
    home = dict(zip(m.joint_names, m.home))
    cx, cy, h = mid_x + 0.3, 0.2, math.pi / 2
    # the home soles (mid_x, +-y) turned by h about the centre: (cx -+ y sin h, cy +- y cos h)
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


def test_cost_by_hand():
    from cutamp.optimization.objective.posture_cost import posture_cost
    m = load_model("t2")
    stance, _, _ = home_stance(m)
    q = torch.tensor([m.home], dtype=F64)
    q[0, m.joint_names.index("base_j_yaw")] += 0.1
    q[0, m.joint_names.index("waist_yaw_joint")] += 0.1
    q[0, m.right_arm.start] += 0.2
    want = 0.01 * T2_W["base_yaw"] + 0.01 * T2_W["waist_yaw"] + 0.04 * 1.0
    assert posture_cost(q, stance, m, heading=0.0).item() == pytest.approx(want, rel=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_cost_can_be_recorded_in_a_cuda_graph():
    # The Adam loop's recorded step reads the cost (its record of valid plans): after a first call, a call copies
    # nothing from the host to the device, which a recording refuses.
    from cutamp.optimization.objective.posture_cost import posture_cost
    m = load_model("t2")
    stance = home_stance(m)[0].cuda()
    q, heading = torch.tensor([m.home], dtype=F64, device="cuda"), torch.zeros(1, dtype=F64, device="cuda")
    q[0, m.right_arm.start] += 0.2
    assert posture_cost(q, stance, m, heading=heading).item() == pytest.approx(0.04, rel=1e-12)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = posture_cost(q, stance, m, heading=heading)
    q[0, m.right_arm.start] += 0.1
    graph.replay()
    assert out.item() == pytest.approx(0.09, rel=1e-12)


def test_a_turn_across_pi_costs_its_short_way():
    from cutamp.optimization.objective.posture_cost import posture_cost, standing_posture
    m = load_model("t2")
    yaw = math.radians(-179)
    stance = torch.tensor([[[0.0, 0.1, yaw], [0.0, -0.1, yaw]]], dtype=F64)
    q = standing_posture(m, stance, heading=0.0).clone()
    q[0, m.joint_names.index("base_j_yaw")] = m.home[m.joint_names.index("base_j_yaw")] + math.radians(179)
    assert posture_cost(q, stance, m, heading=0.0).item() == pytest.approx(math.radians(2) ** 2 * T2_W["base_yaw"], rel=1e-9)


def test_scale_follows_a_replaced_model():
    from cutamp.optimization.objective.posture_cost import posture_scale
    m = load_model("t2")
    before = posture_scale(m, torch.device("cpu")).clone()
    other = dataclasses.replace(m, posture_weights=(4.0,) * 35)
    assert torch.equal(posture_scale(other, torch.device("cpu")), torch.full((35,), 0.5, dtype=F64))
    assert torch.equal(posture_scale(m, torch.device("cpu")), before)


def test_step_set_fingerprint_covers_the_human_posture_but_not_comments(tmp_path):
    # The step set is built by the IK, whose last level reads the weights: a set built on other weights is refused.
    # A comment or a reformatted file changes nothing the set is built from, so it keeps the fingerprint. The model is
    # the T2's with its cuRobo YAML and weights file copied to tmp_path (the same asset root).
    import shutil

    from cutamp.robots import load_model
    from cutamp.stepping.step_set import step_set_fingerprint

    t2 = load_model("t2")
    for name in (t2.cfg_path.name, "human_posture.json"):
        shutil.copy(t2.cfg_path.parent / name, tmp_path / name)
    model = dataclasses.replace(t2, cfg_path=tmp_path / t2.cfg_path.name)
    before = step_set_fingerprint(model)
    assert before == step_set_fingerprint(t2)  # the copy stands in for the tree's files
    cfg = tmp_path / t2.cfg_path.name
    cfg.write_text("# a comment\n" + cfg.read_text())
    path = tmp_path / "human_posture.json"
    data = json.loads(path.read_text())
    path.write_text(json.dumps(data))
    assert step_set_fingerprint(model) == before
    data["groups"]["waist_yaw"]["weight"] = 2.0
    path.write_text(json.dumps(data))
    assert step_set_fingerprint(model) != before
