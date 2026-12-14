"""Tests that a pick or place is planned with plan_cspace to its conf and that cuRobo's own success decides."""
from types import SimpleNamespace

import pytest
import torch

import cutamp.motion.motion_solver as ms


_NAMES = [f"j{i}" for i in range(35)]


def result(success):
    """Return a cuRobo plan result that ends on its goal, whose ``success`` alone says whether cuRobo accepted it."""
    ends_on_goal = SimpleNamespace(position=torch.zeros(1, 1, 4, 18), joint_names=None)
    return SimpleNamespace(success=torch.tensor([[success]]), cspace_error=None,
                           interpolated_trajectory=ends_on_goal, js_solution=ends_on_goal)


def test_plan_arm_to_conf_targets_the_conf():
    """``_plan_arm_to_conf`` plans with plan_cspace to a target built from the conf and returns cuRobo's result."""
    calls, accepted = {}, result(True)

    class FakePlanner:
        kinematics = SimpleNamespace(joint_names=_NAMES)

        def plan_cspace(self, target_js, last_js, max_attempts, around):
            calls["around"] = around
            calls["target_js"] = target_js
            calls["last_js"] = last_js
            calls["max_attempts"] = max_attempts
            calls["grad"] = torch.is_grad_enabled()
            return accepted

    conf = torch.arange(35.0)
    with torch.no_grad():  # as the stepped preview calls it
        res = ms._plan_arm_to_conf(FakePlanner(), conf, last_js="LAST", disable_obstacle=None, ground_op="OP",
                                   around="CURVE")
    assert res is accepted
    assert calls["around"] == "CURVE"  # the curve the graph search draws around reaches the planning call
    assert calls["grad"]  # cuRobo's trajopt differentiates its cost and never turns grad on itself
    # planned to the conf, at rest, in the planner's joint order, not to a pose
    target = calls["target_js"]
    assert torch.equal(target.position, conf[None]) and not target.velocity.any()
    assert target.joint_names == _NAMES
    assert calls["last_js"] == "LAST"
    assert calls["max_attempts"] == 20  # cuRobo's default budget reaches plan_cspace


@pytest.mark.parametrize("rejected", [result(False), None])
def test_plan_arm_to_conf_raises_on_failure(rejected):
    """A plan cuRobo rejected stays rejected even though it ends exactly on the goal."""

    class FakePlanner:
        kinematics = SimpleNamespace(joint_names=_NAMES)

        def __init__(self):
            self.n = 0
        def plan_cspace(self, *a, **k):
            self.n += 1
            return rejected

    fp = FakePlanner()
    with pytest.raises(RuntimeError, match="cspace-anchored"):
        ms._plan_arm_to_conf(fp, torch.zeros(35), "LAST", disable_obstacle=None, ground_op="OP", around="CURVE")
    assert fp.n == 1  # no retry, since the same start and goal plan the same way

