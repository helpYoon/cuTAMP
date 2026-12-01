"""The fit of a robot's human posture weights to the human reach curve (``cutamp/scripts/fit_posture_weights.py``): its
loss, its hand targets, the T2's arm length, each robot's table at its stored weights, and each model's cut, read from
the fit's record (``human_posture_fit.json``) only while the record was measured on the weights file beside it."""

import copy
import gc
import json
import math
import shutil
from collections import Counter

import numpy as np
import pytest
import torch

from cutamp.robots import load_model
from cutamp.scripts.fit_posture_weights import (
    CURVE_PATH,
    arm_length,
    band_table,
    cma_es,
    compared_joints,
    fit,
    joint_misfits,
    loss,
    planner_urdf,
    posture_file,
    reach_postures,
    reach_world,
    settle_reaches,
    table,
    tables,
    targets,
    with_weights,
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


#: Against people, the T2's per-band medians: the worst difference over the six bands at the stored weights, from the
#: 2026-12-01 joint-data fit's record (human_posture_fit.json's bands: base drop 0.0521 m, trunk pitch 21.1 deg and
#: knee 39.5 deg in the lowest band, waist pitch 16.7 deg and hip pitch 8.9 deg in the 0.56-0.83 m band), each rounded
#: up to the next unit the table prints, 1 mm or 1 deg. They check that the IK is no farther from people than the fit
#: left it; they are not limits on the robot.
BAND_BOUNDS = {"base_drop_m": 0.053, "trunk_pitch_deg": 22.0, "knee_deg": 40.0, "waist_pitch_deg": 17.0,
               "hip_pitch_deg": 9.0}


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
    # people's postures, bounded per band in the joint-data test below.
    reproduce_stored_table("t2")


def record_file(m):
    """The fit's record beside the robot's weights file."""
    return posture_file(m).with_name("human_posture_fit.json")


def settled_reaches(m, weight_sets):
    """``settle_reaches`` of the T2's people's reaches in the ground scene, its world freed after."""
    world = reach_world(m, 0.0)
    try:
        return settle_reaches(world, m, weight_sets, reach_postures(m))
    finally:
        del world
        gc.collect()
        torch.cuda.empty_cache()


@needs_cuda
def test_t2_stored_weights_reproduce_the_records_joint_data_misfit_and_bands():
    # The record's misfit to people's postures and its per-band table, measured again on the stored weights: the
    # misfit within 0.001 of itself, each median within half the unit the table prints (1 mm, 1 deg), reached exactly.
    m = load_model("t2")
    stored = json.loads(record_file(m).read_text())
    groups = json.loads(posture_file(m).read_text())["groups"]
    people = reach_postures(m)
    q, pos, rot = settled_reaches(m, [{g: spec["weight"] for g, spec in groups.items()}])
    misfit = joint_misfits(q, pos, people, m)[0]
    assert misfit == pytest.approx(stored["posture_misfit"], rel=1e-3)
    arms = q.clone()
    arms[:, [i for i in range(len(m.joint_names)) if i not in compared_joints(m)]] += 0.5
    assert joint_misfits(arms, pos, people, m)[0] == misfit  # a solved posture's arms are not compared
    bands = band_table(m, people, q, pos, rot)
    assert len(bands) == len(stored["bands"]) == 6
    for band, was in zip(bands, stored["bands"]):
        assert (band["reached"], band["n"]) == (was["reached"], was["n"])
        for key, half in (("base_drop_m", 0.0005), ("trunk_pitch_deg", 0.5), ("knee_deg", 0.5),
                          ("waist_pitch_deg", 0.5), ("hip_pitch_deg", 0.5)):
            assert band[key]["people"] == pytest.approx(was[key]["people"], rel=0, abs=1e-9)
            assert abs(band[key]["robot"] - was[key]["robot"]) <= half, (band["band"], key, band[key], was[key])
            assert abs(band[key]["robot"] - band[key]["people"]) <= BAND_BOUNDS[key], (band["band"], key, band[key])


@needs_cuda
def test_one_batched_solve_gives_each_weight_set_its_own_joint_data_misfit():
    # The stored weights and all-ones settled in one call, each row on its own set's weights: each set's misfit to
    # people's postures is the one it gets alone.
    m = load_model("t2")
    people = reach_postures(m)
    groups = json.loads(posture_file(m).read_text())["groups"]
    sets = [{g: spec["weight"] for g, spec in groups.items()}, {g: 1.0 for g in groups}]
    both = joint_misfits(*settled_reaches(m, sets)[:2], people, m)
    alone = [joint_misfits(*settled_reaches(m, [w])[:2], people, m)[0] for w in sets]
    assert len(both) == 2 and abs(alone[0] - alone[1]) > 1.0  # the two sets do settle differently
    np.testing.assert_allclose(both, alone, rtol=1e-3)


LEGS = [f"{side}_{joint}_joint" for side in ("left", "right")
        for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")]


def test_the_joint_data_misfit_compares_the_base_waist_and_legs_only():
    # Exactly the T2's 21 coordinates: the base's 6, the waist's 3, the legs' 12. Moving the arms changes nothing,
    # and neither does a whole turn of the base's yaw. On people's postures each moved 0.1 rad (or m) off.
    m = load_model("t2")
    people = reach_postures(m)
    names = list(m.joint_names)
    compared = [names[i] for i in compared_joints(m)]
    assert len(compared) == 21 and sorted(compared) == sorted(
        [f"base_j_{a}" for a in ("x", "y", "z", "pitch", "roll", "yaw")]
        + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"] + LEGS)
    q = torch.tensor([r["q"] for r in people["reaches"]], dtype=torch.float64) + 0.1
    pos = torch.full((len(q),), 0.002, dtype=torch.float64)
    misfit = joint_misfits(q, pos, people, m)[0]
    assert misfit > 1.0
    arms = q.clone()
    arms[:, [i for i, n in enumerate(names) if n not in compared]] += 0.5
    assert joint_misfits(arms, pos, people, m)[0] == misfit
    turned = q.clone()
    turned[:, names.index("base_j_yaw")] += 2 * math.pi
    assert joint_misfits(turned, pos, people, m)[0] == pytest.approx(misfit, rel=1e-9)


def test_a_coordinate_people_never_move_is_refused_by_name():
    # The misfit divides each coordinate's difference by its spread across people; one that never moves would make
    # every score infinite or NaN, so it is an error that names the coordinate.
    m = load_model("t2")
    people = copy.deepcopy(reach_postures(m))
    i = m.joint_names.index("waist_roll_joint")
    for r in people["reaches"]:
        r["q"][i] = 0.05
    q = torch.tensor([r["q"] for r in people["reaches"]], dtype=torch.float64)
    with pytest.raises(ValueError, match="waist_roll_joint"):
        joint_misfits(q, torch.zeros(len(q), dtype=torch.float64), people, m)


def test_the_joint_data_solve_refuses_any_scene_but_the_ground():
    # settle_reaches (which fit and main call) settles people's reaches in the ground scene only: the nine-bin
    # table's world, blocks_t1 with its table at 0.2 m, is refused before any solve. A stand-in world holding only
    # its scene: the check reads nothing else.
    from types import SimpleNamespace

    from cutamp.problem.utils import load_env, raise_surface_height, resolve_env_path

    m = load_model("t2")
    groups = json.loads(posture_file(m).read_text())["groups"]
    table = SimpleNamespace(env=raise_surface_height(load_env(resolve_env_path("blocks_t1")), 0.2))
    with pytest.raises(ValueError, match="ground scene"):
        settle_reaches(table, m, [{g: 1.0 for g in groups}], reach_postures(m))
    with pytest.raises(ValueError, match="ground scene"):
        fit(table, m)


def test_a_non_finite_posture_scores_infinity():
    m = load_model("t2")
    people = reach_postures(m)
    q = torch.tensor([r["q"] for r in people["reaches"]] * 2, dtype=torch.float64)
    pos = torch.zeros(len(q), dtype=torch.float64)
    assert joint_misfits(q, pos, people, m).tolist() == [0.0, 0.0]  # people's own postures, reached, miss nothing
    q[50, 25] = float("nan")
    assert joint_misfits(q, pos, people, m).tolist() == [0.0, float("inf")]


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
    with pytest.raises(ValueError, match="posture_sha1.*fit_posture_weights.py --robot t2"):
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
        return t1._load_real_legs()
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
    assert f"python -B cutamp/scripts/fit_posture_weights.py --robot {robot} --keep-weights" in message
    assert "git restore" in message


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


@needs_cuda
@pytest.mark.parametrize("robot, case", [("t1", "edited"), ("t2", "missing")])
def test_the_fit_script_builds_its_model_and_world_without_a_good_record(tmp_path, monkeypatch, robot, case):
    # What the fit script's main builds before it measures (its load), from an asset folder whose record is stale or
    # missing: the model and the reach world on it, so the script can re-measure.
    from cutamp.scripts import fit_posture_weights as fit

    folder = asset_copy(tmp_path, robot)
    spoil(folder, case)
    monkeypatch.setattr(fit, "load_model", lambda name: model_from(monkeypatch, name, folder))
    model, world = fit.load(robot)
    try:
        assert model.posture_cut is None and model.cfg_path.parent == folder and world.model is model
    finally:
        del world
        gc.collect()
        torch.cuda.empty_cache()


def test_the_joint_data_fit_has_its_own_budget_and_stop(monkeypatch):
    # The T2 (people's postures at its reaches, 15 groups) gets 128 generations of 64 weight sets and the ftol stop;
    # the T1 (the nine-bin curve, 5 groups) keeps 4096 sets and no ftol stop. CMA-ES is stubbed: no solve runs.
    import cutamp.scripts.fit_posture_weights as F

    seen = {}

    def stub(evaluate, x0, sigma, popsize, max_evals, xtol, ftol=0.0, seed=0):
        seen[len(x0)] = (popsize, max_evals, xtol, ftol)
        return np.zeros(len(x0)), 0.0, 0

    monkeypatch.setattr(F, "cma_es", stub)
    for robot in ("t1", "t2"):
        F.fit(None, load_model(robot))
    assert seen == {5: (64, 4096, 0.05, 0.0), 15: (64, 128 * 64, 0.05, 0.05)}


def test_the_t2_has_peoples_postures_at_48_reaches_in_six_bands():
    m = load_model("t2")
    data = reach_postures(m)
    assert data["joint_names"] == list(m.joint_names)
    assert Counter(r["band"] for r in data["reaches"]) == {k: 8 for k in range(6)}
    assert all(len(r["q"]) == len(m.joint_names) and np.isfinite(r["q"]).all() for r in data["reaches"])
    edges = data["band_edges_m"]
    assert len(edges) == 7 and edges[0] == 0.0 and np.all(np.diff(edges) > 0)
    assert reach_postures(load_model("t1")) is None  # bfm_wm has no T1 reaches: the T1 fits the nine-bin curve


def test_cma_es_finds_the_bottom_of_a_tilted_bowl():
    # A 6-dimensional bowl, 1000 times steeper along one tilted axis than the others, its bottom at (1, ..., 1) with
    # value 0: the population is valued in one call, as a batched solve values a population of weight sets.
    rng = np.random.default_rng(1)
    turn = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    steep = np.logspace(0, 3, 6)
    calls = []

    def bowl(population):
        calls.append(len(population))
        return (((population - 1.0) @ turn) ** 2 * steep).sum(-1)

    best, value, evals = cma_es(bowl, np.zeros(6), sigma=1.5, popsize=16, max_evals=4000, xtol=1e-7)
    np.testing.assert_allclose(best, np.ones(6), rtol=0, atol=1e-5)
    assert value < 1e-9 and evals == sum(calls) <= 4000 and set(calls) == {16}


def test_cma_es_stops_when_its_best_values_stop_improving():
    # The same bowl, the step stop off (xtol 0): the search ends once the best values of its last 10 + ceil(30 * 6 /
    # 16) = 22 generations lie within ftol, long before the budget, near the bottom.
    rng = np.random.default_rng(1)
    turn = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    steep = np.logspace(0, 3, 6)
    bests = []

    def bowl(population):
        f = (((population - 1.0) @ turn) ** 2 * steep).sum(-1)
        bests.append(f.min())
        return f

    _, value, evals = cma_es(bowl, np.zeros(6), sigma=1.5, popsize=16, max_evals=10 ** 6, xtol=0.0, ftol=1e-3)
    assert evals < 10 ** 5 and np.ptp(bests[-22:]) < 1e-3 <= np.ptp(bests[-23:-1])
    assert value < 1e-3 and value == min(bests)


@needs_cuda
def test_one_batched_solve_gives_each_weight_set_its_own_table():
    # Two weight sets settled in one call, each row on its own set's weights: each set's table is the one the set gets
    # alone on a model of its weights, to the half-units the stored tables are checked to.
    m = load_model("t2")
    groups = json.loads(posture_file(m).read_text())["groups"]
    sets = [{g: spec["weight"] for g, spec in groups.items()}, {g: 1.0 for g in groups}]
    world = reach_world(m)
    try:
        both = tables(world, m, sets)
        alone = [table(world, with_weights(m, groups, w)) for w in sets]
    finally:
        del world
        gc.collect()
        torch.cuda.empty_cache()
    assert len(both) == 2 and abs(alone[0][1] - alone[1][1]) > 1.0  # the two sets do settle differently
    for (rows, misfit), (rows1, misfit1) in zip(both, alone):
        assert misfit == pytest.approx(misfit1, rel=0, abs=0.05)
        for i, (row, was) in enumerate(zip(rows, rows1)):
            for key, half in (("chest", 0.05), ("pelvis", 0.05), ("bend", 0.05), ("arm", 0.005), ("miss", 0.05e-3),
                              ("cost", 0.005)):
                assert abs(row[key] - was[key]) <= half, (i, key, row[key], was[key])
