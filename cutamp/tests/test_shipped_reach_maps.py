"""Tests of the shipped hand reach maps on boxes near the floor in front of the home stance."""

import numpy as np
import pytest

from cutamp.robots import load_t2
from cutamp.task_planning.reachability_tests import TargetRegion, load_reachability_tests
from cutamp.tests.conftest import home_stance

SIDE = {"left": 1.0, "right": -1.0}


@pytest.fixture
def reaches():
    """Returns whether ``arm`` reaches a 5 cm box ``x`` ahead of the home feet, ``out`` to its side, ``z`` high."""
    model = load_t2()
    options = load_reachability_tests(model)[0]
    home = home_stance(model).numpy()
    middle = home[:, :2].mean(0)
    return lambda arm, x, out, z: bool(options.reaches(home[None], TargetRegion(
        arm, (middle[0] + x, middle[1] + SIDE[arm]*out, z), (0.05, 0.05, 0.05)))[0])


@pytest.mark.parametrize("arm", ["left", "right"])
def test_each_hand_reaches_a_block_on_the_floor(reaches, arm):
    """Each hand reaches a floor block a short step ahead and half a step out."""
    assert reaches(arm, 0.35, 0.325, 0.025)


def test_the_two_hands_agree_on_floor_boxes(reaches):
    """Each hand's answer for a floor box matches the other hand's answer for the mirrored box."""
    boxes = [(x, y, z) for x in np.arange(0.20, 0.51, 0.05) for y in np.arange(0.05, 0.41, 0.05) for z in (0.025, 0.075)]
    assert [b for b in boxes if reaches("left", *b) != reaches("right", *b)] == []
