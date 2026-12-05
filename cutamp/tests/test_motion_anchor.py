"""COM-anchored pick/place terminals (plan_cspace to the conf), and blocks end to end on the T1 through
cutamp_demo: its segments and their phase tags, planted soles, torques and speeds, straight lines, saved raw plan, and
balance metrics against its exported frames."""
from types import SimpleNamespace

import pytest
import torch

import cutamp.motion.motion_solver as ms


_NAMES = [f"j{i}" for i in range(33)]


def test_cspace_plan_succeeded_trusts_curobo_success():
    """A plan cuRobo rejected stays rejected even though its trajectory ends exactly on the goal (cuRobo pins the last
    waypoint there): Left_Ankle_Pitch past its limit mid-path, endpoint exact, ``cspace_error`` never set."""
    ends_on_goal = SimpleNamespace(position=torch.zeros(1, 1, 4, 18), joint_names=None)

    def result(success):
        return SimpleNamespace(success=torch.tensor([[success]]), cspace_error=None,
                               interpolated_trajectory=ends_on_goal, js_solution=ends_on_goal)

    assert ms._cspace_plan_succeeded(result(False)) is False
    assert ms._cspace_plan_succeeded(result(True)) is True
    assert ms._cspace_plan_succeeded(None) is False


def test_plan_arm_to_conf_targets_the_conf(monkeypatch):
    # _plan_arm_to_conf must plan with plan_cspace to a target built FROM the
    # conf (not a Cartesian pose), and return the cuRobo result on success.
    monkeypatch.setattr(ms, "_cspace_plan_succeeded", lambda result: True)
    calls = {}

    class FakePlanner:
        kinematics = SimpleNamespace(joint_names=_NAMES)

        def plan_cspace(self, target_js, last_js, max_attempts):
            calls["target_js"] = target_js
            calls["last_js"] = last_js
            calls["max_attempts"] = max_attempts
            calls["grad"] = torch.is_grad_enabled()
            return "FAKE_RESULT"

    conf = torch.arange(33.0)
    with torch.no_grad():  # as the stepped preview calls it (step_preview.plan_predicted_step_motion)
        res = ms._plan_arm_to_conf(FakePlanner(), conf, last_js="LAST", disable_obstacle=None, ground_op="OP")
    assert res == "FAKE_RESULT"
    assert calls["grad"]  # cuRobo's trajopt differentiates its cost and never turns grad on itself
    # planned to the conf, at rest, in the planner's joint order, not to a pose
    target = calls["target_js"]
    assert torch.equal(target.position, conf[None]) and not target.velocity.any()
    assert target.joint_names == _NAMES
    assert calls["last_js"] == "LAST"
    assert calls["max_attempts"] == 20  # cuRobo's default budget reaches plan_cspace


def test_plan_arm_to_conf_raises_on_failure(monkeypatch):
    monkeypatch.setattr(ms, "_cspace_plan_succeeded", lambda *a: False)

    class FakePlanner:
        kinematics = SimpleNamespace(joint_names=_NAMES)

        def __init__(self):
            self.n = 0
        def plan_cspace(self, *a, **k):
            self.n += 1
            return "R"

    fp = FakePlanner()
    with pytest.raises(RuntimeError, match="cspace-anchored"):
        ms._plan_arm_to_conf(fp, torch.zeros(33), "LAST", disable_obstacle=None, ground_op="OP")
    assert fp.n == 1  # no repeat: the same start and goal plan the same way


def _sole_errors(world, q: torch.Tensor):
    """``([T, 2] m, [T, 2] rad)``: each sole's pose error at the confs ``q`` ``[T, dof]`` against the stance."""
    from cutamp.optimization.objective.balance import fk_state
    from cutamp.utils.common import curobo_pose_error
    ks = fk_state(world, q)
    soles = torch.stack([ks.tool_poses.get_link_pose(f, make_contiguous=True).get_matrix()
                         for f in world.model.sole_frames], dim=1)
    return curobo_pose_error(soles, world.stance_soles.expand_as(soles))

