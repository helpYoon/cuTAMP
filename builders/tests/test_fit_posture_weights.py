"""The fit of a robot's human posture weights to the human reach curve (``builders/posture_weights/fit.py``): its
loss, its hand targets, the T2's arm length, each robot's table at its stored weights, and each model's cut, read from
the fit's record (``human_posture_fit.json``) only while the record was measured on the weights file beside it."""

import gc
import json
import shutil

import numpy as np

import pytest
import torch

from builders.posture_weights.fit import (
    CURVE_PATH,
    posture_file,
    reach_world,
    standing_shoulders,
    table,
)
from cutamp.robots import load_model
from cutamp.tests.conftest import needs_cuda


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
    # The T2's closeness to people's curve is reported (the record's table), not bounded: its weights are fitted to
    # people's postures, whose misfit the record holds.
    reproduce_stored_table("t2")


@needs_cuda
def test_the_refreshes_bow_the_t2_less_at_a_saved_floor_pick():
    # The pick of a saved T2 plan (two_steps_floor_transfer, seed 2: rerun_view/out/m3), its stance and the
    # left hand's pose, the trunk bowed 97 degrees in that plan (on the weights of its day). The same 16 starts and the same staged lead, then the
    # refreshes with the last preference off (the least human posture cost) and as the planner runs them: median bow
    # 106 -> 90 degrees.
    from cutamp.optimization.ik.projection import (
        GN_ITERS,
        GN_START_ITERS,
        GN_START_STAGES,
        POSTURE_REFRESHES,
        gn_project_balanced,
        gn_project_staged,
        settled_posture,
    )
    from cutamp.optimization.objective.posture_cost import standing_posture
    from cutamp.optimization.objective.plan_costs import forward_lean

    m = load_model("t2")
    world = reach_world(m, 0.0)
    try:
        def rows(x):
            return torch.tensor(x, dtype=torch.float32, device="cuda").expand(16, -1, -1).contiguous()

        stances = rows([[0.50173, 0.30028, 0.123153], [0.784488, -0.091919, -0.363253]])
        target = rows([[-0.405457, 0.010778, -0.914051, 0.875054], [0.048079, -0.998295, -0.033098, 0.165784],
                       [-0.912849, -0.057367, 0.404247, 0.114747], [0.0, 0.0, 0.0, 1.0]])
        torch.manual_seed(0)
        noise = 0.1 * torch.randn(16, len(m.joint_names), device=world.device)
        noise[0] = 0
        noise[:, :3] *= 0.1
        q0 = standing_posture(m, stances, heading=0.0).to(noise) + noise
        off = gn_project_staged(world, q0, target, "left", stances, GN_START_ITERS, GN_START_STAGES, heading=0.0)
        for _ in range(POSTURE_REFRESHES):
            off = gn_project_balanced(world, off, target, "left", stances=stances, iters=GN_ITERS, heading=0.0).to(off)
        on = settled_posture(world, q0, target, "left", stances, heading=0.0)
        bow_off, bow_on = (forward_lean(q, stances, m, heading=0.0).rad2deg().median().item() for q in (off, on))
    finally:
        del world
        gc.collect()
        torch.cuda.empty_cache()
    print(f"T2 saved floor pick, median bow of 16 starts: {bow_off:.0f} deg, refreshes upright last {bow_on:.0f} deg")
    assert 0 < bow_on < bow_off


def record_file(m):
    """The fit's record beside the robot's weights file."""
    return posture_file(m).with_name("human_posture_fit.json")


LEGS = [f"{side}_{joint}_joint" for side in ("left", "right")
        for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")]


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
    assert read_posture_cut(path, "t2") == m.posture_cut
    data = json.loads(path.read_text())
    next(iter(data["groups"].values()))["weight"] *= 2
    path.write_text(json.dumps(data, indent=1) + "\n")
    with pytest.raises(ValueError, match="posture_sha1.*builders.posture_weights.fit --robot t2"):
        read_posture_cut(path, "t2")


# ---- A missing or stale record: the model loads, the cut's use is refused ----------------------------------------

POSTURE_FILES = ("human_posture.json", "human_posture_fit.json")


def asset_copy(tmp_path, robot):
    """A copy of the robot's asset folder in ``tmp_path``: the two posture files copied, every other entry linked."""
    source = posture_file(load_model(robot)).parent
    folder = tmp_path / source.name
    folder.mkdir()
    for entry in source.iterdir():
        if entry.name in POSTURE_FILES:
            shutil.copy(entry, folder / entry.name)
        else:
            (folder / entry.name).symlink_to(entry)
    return folder


def model_from(monkeypatch, robot, folder):
    """The robot's model as its own builder makes it, from ``folder`` (an :func:`asset_copy`)."""
    from cutamp.robots import t1, t2

    if robot == "t1":
        monkeypatch.setattr(t1, "T1_29DOF_DIR", folder)
        return t1._load_t1()
    monkeypatch.setattr(t2, "T2_31DOF_DIR", folder)
    return t2.load_t2.__wrapped__()  # not load_t2's cached model


def spoil(folder, case):
    """Make the record in ``folder`` missing, unreadable, or measured on other weights (one weight edited); returns
    what the refusal names."""
    weights, record = (folder / name for name in POSTURE_FILES)
    if case == "missing":
        record.unlink()
        return "missing"
    if case == "unreadable":
        record.write_text("{")
        return "unreadable"
    data = json.loads(weights.read_text())
    next(iter(data["groups"].values()))["weight"] *= 2
    weights.write_text(json.dumps(data, indent=1) + "\n")
    return "posture_sha1"


@pytest.mark.parametrize("case", ["edited", "missing", "unreadable"])
@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_a_stale_or_missing_record_lets_the_model_load_and_its_cut_is_refused(tmp_path, monkeypatch, robot, case):
    # The model loads without a cut; using the cut raises, naming the record, what is wrong and both repairs.
    folder = asset_copy(tmp_path, robot)
    what = spoil(folder, case)
    m = model_from(monkeypatch, robot, folder)
    assert m.posture_cut is None and m.cfg_path.parent == folder
    with pytest.raises(ValueError) as refused:
        m.require_cut()
    message = str(refused.value)
    print(message)
    assert "human_posture_fit.json" in message and what in message
    assert f"python -B -m builders.posture_weights.fit --robot {robot} --keep-weights" in message
    assert "git restore" in message


# ---- The comfort region of a reach ----------------------------------------------------------------------------------

def test_the_comfort_region_is_a_sphere_about_the_standing_shoulder():
    from cutamp.robots.model import ComfortReach

    region = ComfortReach({"left": (0.0, 0.1, 1.0), "right": (0.0, -0.1, 1.2)}, 0.5)
    assert region.allowance("left", 1.0) == 0.5  # at shoulder height: the radius
    assert region.allowance("left", 0.7) == pytest.approx(0.4) == region.allowance("left", 1.3)  # a 3-4-5 slice
    assert region.allowance("right", 0.7) == 0.0 == region.allowance("left", 0.0)  # the sphere ends above it
    assert region.allowance("right", 0.9) == pytest.approx(0.4)  # each arm from its own shoulder


@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_the_model_carries_its_standing_shoulders_and_the_arm_alone_radius(robot):
    from cutamp.robots.model import ARM_ALONE

    m = load_model(robot)
    record = json.loads(record_file(m).read_text())
    assert ARM_ALONE == 0.9 and m.comfort.radius == pytest.approx(0.9 * record["arm_length_m"], rel=1e-12)
    assert {arm: list(xyz) for arm, xyz in m.comfort.shoulders.items()} == record["shoulders_m"]
    now = standing_shoulders(m)
    for arm, xyz in record["shoulders_m"].items():
        assert len(xyz) == 3 and now[arm] == pytest.approx(xyz, abs=1e-6)
    (lx, ly, lz), (rx, ry, rz) = m.comfort.shoulders["left"], m.comfort.shoulders["right"]
    assert ly > 0.05 and lx == pytest.approx(rx, abs=2e-3) and ly == pytest.approx(-ry, abs=2e-3)
    assert lz == pytest.approx(rz, abs=2e-3) and 0.85 < lz < 1.3  # the height above the soles
    if robot == "t2":  # a part on a 0.75 m table is inside to 0.40 m; nothing on the floor is
        assert m.comfort.allowance("right", 0.78) == pytest.approx(0.40, abs=5e-3)
        assert m.comfort.allowance("right", 0.03) == 0.0


def test_the_region_constants_are_the_measured_ones():
    from builders.posture_weights.fit import HERE
    from cutamp.robots.model import FRONT_OUTER_DEG, LOW_SPOTS, LOW_TOP, WAIST_TURN_DEG

    measured = json.loads((HERE / "human_pick_region.json").read_text())
    assert FRONT_OUTER_DEG == measured["front_outer_deg"] and WAIST_TURN_DEG == measured["waist_turn_deg"]
    assert LOW_TOP == pytest.approx(measured["sphere_bottom_shoulder_heights"], abs=5e-4)
    rows = [[t[k] for k in ("z_shoulder_heights", "ahead_arm", "side_arm", "radius_arm")] for t in measured["tasks"]]
    assert len(LOW_SPOTS) == 2 and np.allclose(LOW_SPOTS, rows, atol=5e-4)
    assert LOW_SPOTS[0][0] < LOW_SPOTS[1][0] <= LOW_TOP  # lowest first, both in the low part


@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_a_robots_comfort_carries_the_low_part_in_its_own_units(robot):
    from builders.posture_weights.fit import standing_ankle_x
    from cutamp.robots.model import LOW_SPOTS, LOW_TOP, WAIST_TURN_DEG

    m = load_model(robot)
    record = json.loads(record_file(m).read_text())
    arm, height = record["arm_length_m"], record["shoulders_m"]["left"][2]
    assert m.comfort.turn == pytest.approx(np.radians(WAIST_TURN_DEG))
    assert m.comfort.low_top == pytest.approx(LOW_TOP * height)
    assert np.allclose(m.comfort.spots, [(z * height, ahead * arm, side * arm, radius * arm)
                                         for z, ahead, side, radius in LOW_SPOTS])
    assert m.comfort.ankle_x == record["ankle_x_m"] == pytest.approx(standing_ankle_x(m), abs=1e-6)
    assert -0.08 < m.comfort.ankle_x < 0.0  # the ankles are behind the soles' middle
    if robot == "t2":  # at a 0.57 m table people's pick spot is 0.45 m ahead of the ankles, 0.10 m to the side
        from cutamp.task_planning.comfort import outside

        spot = [[m.comfort.ankle_x + 0.45, -0.10]]
        assert outside(m.comfort, "right", np.array(spot), 0.57)[0] == 0.0
        assert outside(m.comfort, "right", np.array([[0.0, -0.10]]), 0.57)[0] > 0.2


def test_the_t2s_deepest_bow_is_peoples_largest_band_median():
    from builders.posture_weights.fit import deepest_bow, reach_postures

    m = load_model("t2")
    record = json.loads(record_file(m).read_text())
    measured = deepest_bow(m, reach_postures(m))
    assert np.degrees(measured) == pytest.approx(90.8, abs=0.1)  # the lowest band's median, over its 20 reaches
    assert m.deepest_bow == record["deepest_bow_rad"] == pytest.approx(measured, abs=1e-6)


def test_a_robot_without_peoples_postures_has_no_deepest_bow(tmp_path, monkeypatch):
    assert load_model("t1").deepest_bow is None  # the T1: bfm_wm has no T1 reaches
    folder = asset_copy(tmp_path, "t2")
    record = folder / "human_posture_fit.json"
    data = json.loads(record.read_text())
    del data["deepest_bow_rad"]
    record.write_text(json.dumps(data))
    assert model_from(monkeypatch, "t2", folder).deepest_bow is None


def test_a_record_without_the_ankles_gives_a_region_without_a_low_part(tmp_path, monkeypatch):
    folder = asset_copy(tmp_path, "t2")
    record = folder / "human_posture_fit.json"
    data = json.loads(record.read_text())
    del data["ankle_x_m"]
    record.write_text(json.dumps(data))
    comfort = model_from(monkeypatch, "t2", folder).comfort
    assert comfort.spots == () and comfort.radius > 0 and comfort.turn > 0


@pytest.mark.parametrize("case", ["missing", "unreadable", "no_shoulders", "no_height"])
def test_without_shoulders_in_the_record_the_model_has_no_comfort_region(tmp_path, monkeypatch, case):
    folder = asset_copy(tmp_path, "t2")
    record = folder / "human_posture_fit.json"
    if case in ("no_shoulders", "no_height"):
        data = json.loads(record.read_text())
        if case == "no_height":  # shoulders without a height
            data["shoulders_m"] = {arm: xyz[:2] for arm, xyz in data["shoulders_m"].items()}
        else:
            del data["shoulders_m"]
        record.write_text(json.dumps(data))
    else:
        spoil(folder, case)
    assert model_from(monkeypatch, "t2", folder).comfort is None


def test_the_grasp_choice_refuses_a_stale_cut_before_it_costs(tmp_path, monkeypatch):
    # A standing pick on a model whose record was measured on other weights: the grasp choice raises the model's
    # refusal before any grasp is costed.
    from types import SimpleNamespace

    from cutamp.sampling import grasp_choice
    from cutamp.sampling.grasps import GraspSet

    folder = asset_copy(tmp_path, "t2")
    spoil(folder, "edited")
    m = model_from(monkeypatch, "t2", folder)
    monkeypatch.setattr(grasp_choice, "cost_grasps", lambda *a, **k: pytest.fail("costed before the cut was read"))
    op = SimpleNamespace(operator=SimpleNamespace(metadata=SimpleNamespace(action_type="pick", arm="left")),
                         arg={"obj": "obj", "grasp": "g"}.get)
    world = SimpleNamespace(model=m, _grasp_costs={})
    pools = {"g": GraspSet(torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]), torch.tensor([0.9]))}
    with pytest.raises(ValueError, match="posture_sha1.*git restore"):
        grasp_choice.choose_grasps([([], op)], world, pools, SimpleNamespace(pos=1e-3, rot=1e-2))


@pytest.mark.parametrize("robot", ["t1", "t2"])
def test_a_reformatted_weights_file_keeps_its_record(tmp_path, monkeypatch, robot):
    # The same weights in other bytes (another indent, the keys sorted, a final newline): the record still matches.
    folder = asset_copy(tmp_path, robot)
    weights, record = (folder / name for name in POSTURE_FILES)
    before = weights.read_bytes()
    weights.write_text(json.dumps(json.loads(before), indent=4, sort_keys=True) + "\n")
    assert weights.read_bytes() != before
    m = model_from(monkeypatch, robot, folder)
    assert m.posture_cut == m.require_cut() == json.loads(record.read_text())["cut"]



def test_the_t2_reach_file_has_twenty_reaches_a_band_and_a_spread():
    # People's reaches the T2's fit compares with: 20 per hand-height band, and each compared joint's spread over
    # all the candidate reaches, which the misfit divides by (joint_misfits).
    from collections import Counter

    from builders.posture_weights.fit import compared_joints, reach_postures

    m = load_model("t2")
    people = reach_postures(m)
    assert Counter(r["band"] for r in people["reaches"]) == {band: 20 for band in range(6)}
    assert people["candidates"] == 1891
    assert people["spread_joints"] == [m.joint_names[i] for i in compared_joints(m)]
    assert len(people["spread"]) == len(people["spread_joints"]) and all(s > 0 for s in people["spread"])


def test_the_weight_penalty_is_zero_at_all_ones_and_grows_with_the_log():
    from builders.posture_weights.fit import WEIGHT_PENALTY, weight_penalty

    assert WEIGHT_PENALTY == 0.1
    assert weight_penalty(np.zeros((1, 15)))[0] == 0
    x = np.zeros((2, 15))
    x[0], x[1, 0] = np.log(10.0), np.log(10.0)  # every weight 10; one weight 10
    assert weight_penalty(x) == pytest.approx([0.1 * np.log(10.0) ** 2, 0.1 * np.log(10.0) ** 2 / 15])


def two_reaches(m):
    """``(people, q)``: the T2's first two reaches as a reach file with a spread of 1, and a posture set that differs
    from each by 0.1 m of base height (compared joint 2)."""
    from builders.posture_weights.fit import compared_joints, reach_postures

    people = reach_postures(m)
    people = dict(people, reaches=people["reaches"][:2], spread=[1.0] * len(compared_joints(m)))
    q = torch.tensor([r["q"] for r in people["reaches"]], dtype=torch.float64)
    q[:, 2] += 0.1
    return people, q


def test_the_joint_misfit_divides_by_the_files_spread():
    from builders.posture_weights.fit import joint_misfits

    m = load_model("t2")
    people, q = two_reaches(m)
    miss = torch.zeros(2, dtype=torch.float64)
    one = joint_misfits(q, miss, people, m)[0]
    assert one == pytest.approx(0.01)  # (0.1 / 1) squared, the same at both reaches
    assert joint_misfits(q, miss, dict(people, spread=[2.0] * len(people["spread"])), m)[0] == pytest.approx(one / 4)


@pytest.mark.parametrize("case", ["missing", "zero", "short"])
def test_a_reach_file_without_a_usable_spread_is_refused(case):
    from builders.posture_weights.fit import joint_misfits

    m = load_model("t2")
    people, q = two_reaches(m)
    if case == "missing":
        del people["spread"]
    elif case == "zero":
        people["spread"] = [0.0] + people["spread"][1:]
    else:
        people["spread"] = people["spread"][1:]
    with pytest.raises(ValueError, match="spread"):
        joint_misfits(q, torch.zeros(2, dtype=torch.float64), people, m)


@pytest.mark.parametrize("robot, penalized", [("t1", False), ("t2", True)])
def test_only_the_joint_data_fit_is_penalized(monkeypatch, robot, penalized):
    # The search's values at every weight e (log-weight 1): the T1's nine-bin misfits as they are, the T2's joint
    # misfits plus the penalty (0.1 x the mean squared log-weight, 0.1 here).
    from builders.posture_weights import fit as F

    seen = {}

    def search(evaluate, x0, **kwargs):
        seen["values"] = evaluate(np.ones((3, len(x0))))
        return x0, 0.0, 3

    monkeypatch.setattr(F, "cma_es", search)
    monkeypatch.setattr(F, "tables", lambda world, model, sets: [(None, 1.0 + i) for i in range(len(sets))])
    monkeypatch.setattr(F, "settle_reaches", lambda world, model, sets, people: (sets, None, None))
    monkeypatch.setattr(F, "joint_misfits", lambda sets, pos, people, model: 1.0 + np.arange(len(sets)))
    F.fit(None, load_model(robot))
    assert seen["values"] == pytest.approx(np.array([1.0, 2.0, 3.0]) + (0.1 if penalized else 0.0))
