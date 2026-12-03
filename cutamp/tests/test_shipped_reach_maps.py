"""The shipped hand reach maps (``cutamp.scripts.build_reach_map``) on boxes near the floor, in front of the home
stance (CPU)."""

import numpy as np
import pytest

from cutamp.robots import load_model
from cutamp.task_planning.landing_options import TargetRegion, load_landing_options

SIDE = {"left": 1.0, "right": -1.0}


@pytest.fixture(params=["t1", "t2"])
def reaches(request):
    """Whether ``arm`` reaches a 5 cm box centred ``x`` ahead of the home feet, ``out`` to its own side, ``z`` high."""
    options = load_landing_options(load_model(request.param))[0]
    home = np.asarray(options.home)
    middle = home[:, :2].mean(0)
    return lambda arm, x, out, z: bool(options.reaches(home[None], TargetRegion(
        arm, (middle[0] + x, middle[1] + SIDE[arm]*out, z), (0.05, 0.05, 0.05)))[0])


@pytest.mark.parametrize("arm", ["left", "right"])
def test_each_hand_reaches_a_block_on_the_floor(reaches, arm):
    """A block a short step ahead and half a step out, where both robots' hands have balanced postures."""
    assert reaches(arm, 0.35, 0.325, 0.025)


def test_the_two_hands_agree_on_floor_boxes(reaches):
    """Both robots are mirror images, so a hand's answer is the other hand's for the mirrored box."""
    boxes = [(x, y, z) for x in np.arange(0.20, 0.51, 0.05) for y in np.arange(0.05, 0.41, 0.05) for z in (0.025, 0.075)]
    assert [b for b in boxes if reaches("left", *b) != reaches("right", *b)] == []
