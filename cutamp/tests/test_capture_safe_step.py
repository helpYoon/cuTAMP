"""The in-loop Adam step's capture-safe prerequisites: what the eager step
skips, and what it may sync on."""

import pytest
import torch
from torch.optim import Adam
from torch.profiler import ProfilerActivity, profile

from cutamp.tests.conftest import SpyVis, needs_cuda, run_optimizer, zero_step_plan

pytestmark = pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature:UserWarning")


@needs_cuda
@pytest.mark.parametrize("cuda_graphs", [False, True])
def test_noop_visualizer_skips_vis_block(real_world, cuda_graphs):
    def plan():
        return zero_step_plan(real_world, num_opt_steps=12, early_stop_patience=0, cuda_graphs=cuda_graphs,
                              enable_visualizer=False)
    first = plan()
    config = first.config
    _, timer = run_optimizer(first, config)
    assert "visualize_opt_rollout" not in timer.get_summaries()  # the no-op visualizer skips the block
    vis = SpyVis(config)
    run_optimizer(plan(), config, visualizer=vis)
    assert vis.opt_steps == [0, 10, 11]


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


@needs_cuda
def test_com_fk_skips_identity_reorder(real_world):
    from curobo.types import JointState
    from cutamp.optimization.objective.balance import _fk_state

    world = real_world
    torch.manual_seed(0)
    q = world.q_init + 0.3 * torch.randn(640, world.q_init.numel(), device="cuda")
    for kin in (world.kinematics, world.site_kinematics("com")):
        js = JointState.from_position(q, joint_names=list(kin.joint_names))
        active = kin.get_active_js(js)
        assert list(active.joint_names) == list(js.joint_names) and torch.equal(active.position, js.position)
    _fk_state(world, q, kin=world.site_kinematics("com"))           # sizes the site
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        _fk_state(world, q, kin=world.site_kinematics("com"))
    names = [e.name for e in prof.events()]
    assert not [n for n in names if "HtoD" in n or "DtoH" in n]
    assert [n for n in names if "Synchronize" in n] == ["cudaDeviceSynchronize"]   # the profiler's own


def test_constant_builders_never_evict():
    from cutamp.optimization.ik.projection import _row_layout

    assert _row_layout.cache_info().maxsize is None


@needs_cuda
def test_merged_adam_groups_match_per_param():
    from cutamp.optimization.loop.adam_loop import _adam_param_groups

    torch.manual_seed(0)
    spec = [((64, 4), False), ((64, 4), False), ((64, 21), True), ((64, 21), True), ((64, 4), False), ((64, 21), True)]
    init = [torch.randn(s, device="cuda") for s, _ in spec]
    a = [t.clone().requires_grad_() for t in init]
    b = [t.clone().requires_grad_() for t in init]
    head = Adam([{"params": p, **({"lr": 2.226e-2} if conf else {})} for p, (_, conf) in zip(a, spec)], lr=7e-3)
    merged = Adam(_adam_param_groups([(p, conf) for p, (_, conf) in zip(b, spec)], 2.226e-2), lr=7e-3)
    assert len(merged.param_groups) == 2
    for step in range(1, 201):
        for pa, pb in zip(a, b):
            g = torch.randn_like(pa)
            pa.grad, pb.grad = g.clone(), g.clone()
        head.step()
        merged.step()
        if step in (1, 10, 50, 200):
            assert all(torch.equal(x, y) for x, y in zip(a, b)), step
    assert [len(g["params"]) for g in _adam_param_groups([(a[0], False), (a[1], False)], 0.1)] == [2]
    assert _adam_param_groups([(a[2], True)], 0.1) == [{"params": [a[2]], "lr": 0.1}]
