"""The fit of a robot's human posture weights to the human reach curve (``cutamp/scripts/fit_posture_weights.py``): its
loss, its hand targets, the T2's arm length, each robot's table at its stored weights, and each model's cut, read from
the fit's record (``human_posture_fit.json``) only while the record was measured on the weights file beside it."""

import gc
import json
import shutil

import numpy as np
import pytest
import torch

from cutamp.robots import load_model
from cutamp.scripts.fit_posture_weights import (
    CURVE_PATH,
    FIT_BINS,
    arm_length,
    loss,
    planner_urdf,
    posture_file,
    reach_world,
    table,
    targets,
)
from cutamp.tests.conftest import needs_cuda


def test_loss_by_hand():
    # Bin 1's people: chest 8.45 deg, pelvis 3.8 deg, bend 0.0 deg, arm 0.7055 (human_reach_curve.json).
    people = {"chest_turn_deg": 8.45, "pelvis_turn_deg": 3.8, "bend_fwd_deg": 0.0, "arm_extension": 0.7055}
    row = {"chest": 1.2, "pelvis": 0.7, "bend": -1.0, "arm": 0.68, "miss": 0.0}
    # 0.525625 + 0.0961 + 0.01 + 0.2601 = 0.891825
    assert loss([row], {"bins": [people]}) == pytest.approx(0.725 ** 2 + 0.31 ** 2 + 0.1 ** 2 + 0.51 ** 2, rel=1e-12)


def test_targets_mirror_the_people_side():
    # The people's sideways part is toward the reaching side; the robot reaches with its right arm, on -y.
    got = targets({"bins": [{"target_vec_arm_lengths": [0.5, 0.1, -0.2]}]}, np.array([0.0, -0.2, 1.2]), 0.6)
    np.testing.assert_allclose(got, [[0.3, -0.26, 1.08]], rtol=0, atol=1e-12)


def test_t2_arm_length():
    # docs/research_notes/human-reach-bones-seed/t2_fit_posture.json's arm_length_m.
    m = load_model("t2")
    assert arm_length(planner_urdf(m), m) == pytest.approx(0.598490356686881, rel=0, abs=1e-12)


#: Against people, bins 0 to 7: the what-if's own worst differences at its fitted weights (chest 7.2 deg, pelvis
#: 3.1 deg, arm 0.03, bend 13.3 deg; docs/research_notes/human-reach-bones-seed/fit_posture.log, "fitted weights +
#: posture level"), each rounded up to the next whole degree or hundredth of an arm length. They check that the real IK
#: is no farther from people than the what-if was; they are not limits on the robot.
PEOPLE_BOUNDS = {"chest": ("chest_turn_deg", 8.0), "pelvis": ("pelvis_turn_deg", 4.0), "arm": ("arm_extension", 0.04),
                 "bend": ("bend_fwd_deg", 14.0)}


def reproduce_stored_table(robot):
    """The robot's table measured now on its stored weights, after checking it against the stored one (the fit's
    record): each measure within half the unit the table prints, 0.1 deg, 0.01 of the arm, 0.1 mm; the cut's 0.01."""
    m = load_model(robot)
    stored = json.loads(record_file(m).read_text())
    curve = json.loads(CURVE_PATH.read_text())
    world = reach_world(m)
    try:
        rows, _ = table(world, m)
    finally:
        del world
        gc.collect()
        torch.cuda.empty_cache()
    assert len(rows) == len(stored["table"]) == len(curve["bins"])
    for i, (row, was) in enumerate(zip(rows, stored["table"])):
        for key, half in (("chest", 0.05), ("pelvis", 0.05), ("bend", 0.05), ("arm", 0.005), ("miss", 0.05e-3)):
            assert abs(row[key] - was[key]) <= half, (i, key, row[key], was[key])
    assert abs(rows[7]["cost"] - stored["cut"]) <= 0.005, (rows[7]["cost"], stored["cut"])
    return rows, curve


@needs_cuda
def test_t1_stored_weights_reproduce_the_stored_table():
    # The T1's closeness to people is reported (human_posture_fit.json's table), not bounded.
    reproduce_stored_table("t1")


@needs_cuda
def test_t2_stored_weights_reproduce_the_stored_table():
    rows, curve = reproduce_stored_table("t2")
    for i, (row, people) in enumerate(zip(rows[:FIT_BINS], curve["bins"])):
        for key, (theirs, bound) in PEOPLE_BOUNDS.items():
            assert abs(row[key] - people[theirs]) <= bound, (i, key, row[key], people[theirs])


def record_file(m):
    """The fit's record beside the robot's weights file."""
    return posture_file(m).with_name("human_posture_fit.json")


@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_posture_cut_is_the_assets(robot):
    m = load_model(robot)
    assert m.posture_cut == json.loads(record_file(m).read_text())["cut"]


def test_a_cut_measured_on_other_weights_is_refused(tmp_path):
    # A copy of the T2's weights file and its record: the cut reads back; one weight edited, the record no longer
    # matches the weights it was measured on, and the reader refuses it, naming the script to rerun.
    from cutamp.robots.model import read_posture_cut

    m = load_model("t2")
    for source in (posture_file(m), record_file(m)):
        shutil.copy(source, tmp_path / source.name)
    path = tmp_path / posture_file(m).name
    assert read_posture_cut(path) == m.posture_cut
    data = json.loads(path.read_text())
    data["groups"]["trunk_turn"]["weight"] *= 2
    path.write_text(json.dumps(data, indent=1) + "\n")
    with pytest.raises(ValueError, match="posture_sha1.*fit_posture_weights.py --robot t2"):
        read_posture_cut(path)
