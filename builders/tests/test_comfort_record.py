"""Tests of the comfort region's record: the robot's numbers in it, its measured constants, and its refusals."""

import json

import numpy as np
import pytest

from builders.posture_lookup.build import planner_urdf
from builders.posture_weights.comfort import HERE, arm_length, standing_ankle_x, standing_shoulders
from cutamp.robots import load_t2
from cutamp.robots.model import posture_fit_path

RECORD = "human_posture_fit.json"


def record_file(m):
    """The comfort region's record beside the robot's posture file."""
    return posture_fit_path(m.posture_path)


def asset_copy(tmp_path):
    """Return a copy of the T2's asset folder in ``tmp_path`` with the record copied and the rest linked."""
    source = load_t2().posture_path.parent
    folder = tmp_path / source.name
    folder.mkdir()
    for entry in source.iterdir():
        if entry.name == RECORD:
            (folder / entry.name).write_bytes(entry.read_bytes())
        else:
            (folder / entry.name).symlink_to(entry)
    return folder


def model_from(monkeypatch, folder):
    """Return the T2's model built from the asset ``folder``."""
    from cutamp.robots import t2

    monkeypatch.setattr(t2, "T2_31DOF_DIR", folder)
    return t2.load_t2.__wrapped__()  # not load_t2's cached model


def test_the_model_carries_its_standing_shoulders_and_the_arm_alone_radius():
    from cutamp.robots.model import ARM_ALONE

    m = load_t2()
    record = json.loads(record_file(m).read_text())
    assert record["arm_length_m"] == pytest.approx(arm_length(planner_urdf(m), m), abs=1e-6)
    assert ARM_ALONE == 0.9 and m.comfort.radius == pytest.approx(0.9 * record["arm_length_m"], rel=1e-12)
    assert {arm: list(xyz) for arm, xyz in m.comfort.shoulders.items()} == record["shoulders_m"]
    now = standing_shoulders(m)
    for arm, xyz in record["shoulders_m"].items():
        assert len(xyz) == 3 and now[arm] == pytest.approx(xyz, abs=1e-6)
    (lx, ly, lz), (rx, ry, rz) = m.comfort.shoulders["left"], m.comfort.shoulders["right"]
    assert ly > 0.05 and lx == pytest.approx(rx, abs=2e-3) and ly == pytest.approx(-ry, abs=2e-3)
    assert lz == pytest.approx(rz, abs=2e-3) and 0.85 < lz < 1.3  # the height above the soles
    # The sphere's slice at a 0.75 m table has a 0.40 m radius.
    assert (m.comfort.radius ** 2 - (rz - 0.78) ** 2) ** 0.5 == pytest.approx(0.40, abs=5e-3)
    assert m.comfort.radius < rz - 0.03  # the sphere ends above the floor


def test_the_region_constants_are_the_measured_ones():
    from cutamp.robots.model import FRONT_OUTER_DEG, LOW_SPOTS, LOW_TOP, WAIST_TURN_DEG

    measured = json.loads((HERE / "human_pick_region.json").read_text())
    assert FRONT_OUTER_DEG == measured["front_outer_deg"] and WAIST_TURN_DEG == measured["waist_turn_deg"]
    assert LOW_TOP == pytest.approx(measured["sphere_bottom_shoulder_heights"], abs=5e-4)
    rows = [[t[k] for k in ("z_shoulder_heights", "ahead_arm", "side_arm", "radius_arm")] for t in measured["tasks"]]
    assert len(LOW_SPOTS) == 2 and np.allclose(LOW_SPOTS, rows, atol=5e-4)
    assert LOW_SPOTS[0][0] < LOW_SPOTS[1][0] <= LOW_TOP  # lowest first, both in the low part


def test_a_robots_comfort_carries_the_low_part_in_its_own_units():
    from cutamp.robots.model import LOW_SPOTS, LOW_TOP, WAIST_TURN_DEG
    from cutamp.task_planning.comfort import outside

    m = load_t2()
    record = json.loads(record_file(m).read_text())
    arm, height = record["arm_length_m"], record["shoulders_m"]["left"][2]
    assert m.comfort.turn == pytest.approx(np.radians(WAIST_TURN_DEG))
    assert m.comfort.low_top == pytest.approx(LOW_TOP * height)
    assert np.allclose(m.comfort.spots, [(z * height, ahead * arm, side * arm, radius * arm)
                                         for z, ahead, side, radius in LOW_SPOTS])
    assert m.comfort.ankle_x == record["ankle_x_m"] == pytest.approx(standing_ankle_x(m), abs=1e-6)
    assert -0.08 < m.comfort.ankle_x < 0.0  # the ankles are behind the soles' middle
    # At a 0.57 m table people's pick spot is 0.45 m ahead of the ankles, 0.10 m to the side.
    spot = [[m.comfort.ankle_x + 0.45, -0.10]]
    assert outside(m.comfort, "right", np.array(spot), 0.57)[0] == 0.0
    assert outside(m.comfort, "right", np.array([[0.0, -0.10]]), 0.57)[0] > 0.2


@pytest.mark.parametrize("case", ["missing", "unreadable", "no_shoulders", "no_height", "no_ankles"])
def test_a_record_without_the_comfort_region_stops_the_model_from_loading(tmp_path, monkeypatch, case):
    folder = asset_copy(tmp_path)
    record = folder / RECORD
    removed = {"no_shoulders": "shoulders_m", "no_ankles": "ankle_x_m"}.get(case, "")  # the key the refusal names
    if case == "missing":
        record.unlink()
    elif case == "unreadable":
        record.write_text("{")
    else:
        data = json.loads(record.read_text())
        if case == "no_height":  # shoulders without a height
            data["shoulders_m"] = {arm: xyz[:2] for arm, xyz in data["shoulders_m"].items()}
        else:
            del data[removed]
        record.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"human_posture_fit.json: no comfort region.*{removed}.*git restore"):
        model_from(monkeypatch, folder)
