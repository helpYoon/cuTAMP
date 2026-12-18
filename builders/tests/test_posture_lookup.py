"""Tests of the posture lookup's data: people's recorded reaches retargeted to the T2."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from cutamp.robots import load_t2


def test_the_reach_file_holds_both_hands():
    z = np.load(Path(__file__).resolve().parents[1] / "posture_lookup" / "t2_human_reaches.npz", allow_pickle=True)
    assert list(z["joint_names"]) == list(load_t2().joint_names)
    kind = z["kind"]
    assert (kind == "planted").sum() == 1891 and (kind == "mid_walk").sum() == 89
    assert z["right"].shape == z["left"].shape == (1980, 35) and z["stand"].shape == (1891, 35)
    assert z["has_left"][kind == "planted"].sum() == 1872
    assert np.isfinite(z["right"]).all() and np.isfinite(z["left"][z["has_left"]]).all()
    assert len(set(z["actor"][kind == "mid_walk"])) == 10


def test_the_asset_holds_a_table_per_hand():
    model = load_t2(); z = np.load(model.reaches, allow_pickle=True)
    assert list(z["joint_names"]) == list(model.joint_names)
    assert z["key_right"].shape == (1980, 8) and z["posture_right"].shape == (1980, 35)
    assert 1872 <= len(z["key_left"]) <= 1961 and len(z["key_left"]) == len(z["posture_left"])
    for side, y in (("right", -0.265), ("left", 0.265)):
        assert np.linalg.norm(z[f"key_{side}"][:, 3:6], axis=1) == pytest.approx(0.25, abs=1e-6)
        assert (z[f"key_{side}"][:, 7] > 0).all()                       # widths
        assert z[f"fingers_in_tool_{side}"] == pytest.approx([0.5, 0.824, y], abs=0.01)
    walk = z["kind_right"] == "mid_walk"
    assert np.median(np.abs(z["key_right"][walk, 6])) / 0.5 == pytest.approx(0.38, abs=0.05)   # stagger, m
    assert np.median(np.abs(z["key_right"][~walk, 6])) / 0.5 < 0.03
    assert (z["standing_spread"] > 0).all() and np.isfinite(z["standing_spread"]).all()


def test_the_cut_record_was_measured_on_the_shipped_reach_table():
    model = load_t2(); record = json.loads(model.reaches.with_name("human_reaches_cut.json").read_text())
    assert record["percent"] == 95 and record["cut"] > 0 and math.isfinite(record["cut"])
    assert record["reaches_sha256"] == hashlib.sha256(model.reaches.read_bytes()).hexdigest()
