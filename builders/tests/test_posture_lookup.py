"""Tests of the posture lookup's data: people's recorded reaches retargeted to the T2."""

from pathlib import Path

import numpy as np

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
