"""The in-loop Adam step's capture-safe prerequisites: what the eager step
skips, and what it may sync on."""

import pytest

from cutamp.tests.conftest import SpyVis, needs_cuda, run_optimizer, zero_step_plan

pytestmark = pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature:UserWarning")


@needs_cuda
def test_rollout_viewer_takes_the_conf_and_the_gripper_state(real_world):
    # The rollout_* timeline shows each conf in the model's cspace, with each hand's gripper set on the rerun robot:
    # both open at the start, then a pick conf's hand closed and a place conf's open, the other hand as it was.
    from types import SimpleNamespace

    from cutamp.robots.t1 import GRIPPER_CLOSED, GRIPPER_OPEN
    world = real_world
    plan = zero_step_plan(world, num_opt_steps=2, early_stop_patience=0, enable_visualizer=False)
    config, skeleton = plan.config, plan.arm_skeleton

    class Vis(SpyVis):
        def __init__(self, config):
            super().__init__(config)
            self.timeline, self.grippers, self.shown = "", None, []
            self.robot = SimpleNamespace(set_grippers=lambda left, right: setattr(self, "grippers", (left, right)))

        def set_time_sequence(self, timeline: str, val: int) -> None:
            super().set_time_sequence(timeline, val)
            self.timeline = timeline

        def set_joint_positions(self, q) -> None:
            if self.timeline.startswith("rollout_"):
                self.shown.append((len(q), self.grippers))

    vis = Vis(config)
    run_optimizer(plan, config, visualizer=vis)
    dof, state = len(world.model.joint_names), {"left": GRIPPER_OPEN, "right": GRIPPER_OPEN}
    want = [(dof, (GRIPPER_OPEN, GRIPPER_OPEN))]
    for op in skeleton:
        metadata = op.operator.metadata
        if metadata.is_actionable:
            state[metadata.arm] = GRIPPER_CLOSED if metadata.action_type == "pick" else GRIPPER_OPEN
            want.append((dof, (state["left"], state["right"])))
    assert len(want) > 2 and vis.shown == want


def test_constant_builders_never_evict():
    from cutamp.optimization.ik.projection import _row_layout

    assert _row_layout.cache_info().maxsize is None
