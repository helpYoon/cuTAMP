"""Tests of the virtual-base joint limits set for a stance."""

from copy import deepcopy

import numpy as np
import pytest

from cutamp.robots import load_t2
from cutamp.robots.curobo import curobo_cfg
from cutamp.motion.step_preview import set_stance_base_limits


def test_transported_base_chart_intersects_both_leg_workspaces():
    model = load_t2()
    cfg = deepcopy(curobo_cfg(model))["robot_cfg"]["kinematics"]
    feet = np.array([[0.1, 0.15, 0.3], [0.08, -0.14, -0.1]])

    def limits_of(soles):
        set_stance_base_limits(cfg, soles, model, heading=0.0)
        return np.array([cfg["extra_links"]["base_link_" + axis]["joint_limits"] for axis in "xy"])

    limits, shifted = limits_of(feet), limits_of(feet + [0.5, -0.2, 0])
    np.testing.assert_allclose(shifted, limits + [[0.5], [-0.2]], atol=1e-9)
    with pytest.raises(ValueError, match="shared virtual-base"):
        set_stance_base_limits(cfg, np.array([[0, 3, 0], [0, -3, 0]]), model, heading=0.0)
