import torch
from torch.optim import Adam

from cutamp.optimization.loop import adam_loop as op
from cutamp.optimization.loop.cuda_graphs import CapturedGraph
from cutamp.optimization.loop.adam_loop import _finite_step
from cutamp.tests.conftest import SpyVis, needs_cuda, run_optimizer, zero_step_plan


def test_a_row_without_a_finite_gradient_keeps_its_values():
    a, b = torch.zeros(3, 2, requires_grad=True), torch.zeros(3, 4, requires_grad=True)
    unused = torch.zeros(3, 1, requires_grad=True)  # no cost reads it, so its gradient is None
    optimizer = Adam([a, b, unused], lr=0.1)
    a.grad, b.grad = torch.ones(3, 2), torch.ones(3, 4)
    b.grad[1, 2] = float("nan")
    held = _finite_step(optimizer, [a, b, unused])
    assert held.tolist() == [False, True, False]
    assert (a[1] == 0).all() and (b[1] == 0).all() and (unused == 0).all()
    assert (a[[0, 2]] != 0).all() and (b[[0, 2]] != 0).all()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()


class _Still:
    """A plan that projects and transfers nothing, has no rollout and costs ``cost``."""

    def __init__(self, cost):
        self.cost = cost

    def project_constraints(self, particles):
        pass

    def transfer_gradients(self, particles):
        pass

    def rollout_fn(self, particles):
        return None

    def __call__(self, rollout, particles):
        return self.cost(rollout, particles)


def test_the_countdown_reads_the_published_cost_at_start_weights():
    from cutamp.optimization.objective.judging import CostReducer
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

    def cost_fn(rollout, particles):
        soft = {"type": "cost", "values": {"preference": x}, "missed": torch.ones(3), "human": torch.zeros(3),
                "score": torch.zeros(3), "rank": torch.zeros(3), "effort": torch.zeros(3),
                "cost_at_start_weights": torch.tensor([0.5, float("nan"), 0.25])}
        return {"Row": {"type": "constraint", "values": {"row": 100 * x}, "weights": {"row": torch.full((3,), 8.0)}},
                "soft": soft}

    body = op._StepBody({"x": x}, _Still(cost_fn), CostReducer({}),
                        lambda cost: torch.zeros(3, dtype=torch.bool), params=[x], keep_vis=False,
                        archive=op._FeasibleArchive({"x": x}, *torch.zeros(5, 3)), judge=torch.tensor(True))
    assert body()[0][2] == 0.25                     # the published total, skipping the NaN row


def test_a_step_that_is_not_judged_leaves_the_record_alone():
    """A step updates the record of valid particles only while the loop's judge flag is set."""
    from cutamp.optimization.objective.judging import CostReducer
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

    def cost_fn(rollout, particles):
        return {"soft": {"type": "cost", "values": {"preference": x}, "missed": torch.ones(3), "human": torch.zeros(3),
                         "score": torch.zeros(3), "rank": torch.zeros(3), "effort": x.detach(),
                         "cost_at_start_weights": torch.zeros(3)}}

    archive = op._FeasibleArchive({"x": x}, *torch.zeros(5, 3))
    body = op._StepBody({"x": x}, _Still(cost_fn), CostReducer({}),
                        lambda cost: torch.tensor([True, False, True]), params=[x], keep_vis=False,
                        archive=archive, judge=torch.tensor(False))
    body()
    assert archive.keys[1].isinf().all() and archive.keys[-1].isinf().all()   # not judged: nothing is kept
    body.judge.fill_(True)
    x.grad = None
    body()
    inf = float("inf")
    assert archive.keys[1].tolist() == [0.0, inf, 0.0] and archive.keys[-1].tolist() == [1.0, inf, 3.0]


class FakeSteps:
    """A stepped plan stand-in around a stepless plan that adds one unread command and counts projections."""
    landing_confs, block_of = frozenset(), {}

    def __init__(self, plan):
        particles = plan.particles
        self.command_names = {0: "step_commands_0"}
        particles["step_commands_0"] = torch.zeros(len(particles["left_q0"]), 1, 3, device="cuda")
        self.plan, self.rollout_fn, self.cost = plan, plan.rollout_fn, plan
        self.refreshes, self.projections, self.stats = 0, 0, {}

    def __getattr__(self, name):  # its particles, world, skeleton and rollout
        return getattr(self.plan, name)

    def __call__(self, rollout, particles):
        return self.cost(rollout, particles)

    def variables(self, particles):
        return self.plan.variables(particles) + [("step_commands_0", False)]

    def project_constraints(self, particles):
        self.projections += 1

    def transfer_gradients(self, particles):
        pass

    def recorded(self):
        return self.plan.recorded()

    def refresh(self, particles, slopes=True):
        self.refreshes += 1

    def step(self, optimizer, params, particles):
        return _finite_step(optimizer, params)


@needs_cuda
def test_the_loop_refreshes_judges_and_keeps_every_posture(world, monkeypatch):
    config = dict(num_opt_steps=12, refresh_interval=5, early_stop_patience=0, cuda_graphs=True,
                  enable_visualizer=False)
    plan = zero_step_plan(world, **config)
    steps = FakeSteps(plan)
    judged, replay = [], CapturedGraph.replay

    def spy(self):
        if self.name == "G_step":
            judged.append(bool(self.body.judge))
        return replay(self)

    monkeypatch.setattr(CapturedGraph, "replay", spy)
    run_optimizer(steps, plan.config)
    assert steps.refreshes == 3            # after steps 4 and 9, then the last one after the restore
    assert steps.projections == 6            # the opening one, three warm-ups, the empty recording and the last
    assert [k for k, on in enumerate(judged) if on] == [0, 5, 10]   # the record is taken on these replays only
    particles = plan.particles
    assert particles["step_commands_0"].requires_grad
    assert all(particles[name].requires_grad for name in plan.block_of)   # every posture stays an Adam variable


@needs_cuda
def test_the_record_and_the_countdown_read_the_rank_the_cost_publishes(world, monkeypatch):
    """The record and the stop rule read the met flag, score, likeness, rank and effort the plan's cost publishes."""
    config = dict(num_opt_steps=12, refresh_interval=5, early_stop_patience=0, cuda_graphs=False,
                  enable_visualizer=False)  # eager: the test reads each call
    plan = zero_step_plan(world, **config)
    assert len(plan.groups) == 4 and plan.level == world.model.people_level(4) > world.model.people_level(2)
    steps = FakeSteps(plan)
    published = []

    def cost(rollout, particles):
        out = plan(rollout, particles)
        published.append(tuple(out["soft"][k] for k in ("missed", "score", "human", "rank", "effort")))
        return out

    steps.cost = cost
    made, observed, stops = [], [], []
    init, observe, should_stop = op._FeasibleArchive.__init__, op._FeasibleArchive.observe, op._EarlyStop.should_stop
    monkeypatch.setattr(op._FeasibleArchive, "__init__",
                        lambda self, p, *keys: (made.append(keys), init(self, p, *keys))[1])
    monkeypatch.setattr(op._FeasibleArchive, "observe",
                        lambda self, p, f, *keys: (observed.append(keys), observe(self, p, f, *keys))[1])
    monkeypatch.setattr(op._EarlyStop, "should_stop",
                        lambda self, *a: (stops.append(a[0]), should_stop(self, *a))[1])
    run_optimizer(steps, plan.config)
    assert len(made) == 1 and len(observed) == 12 and stops == [0, 5, 10]   # a record per step, masked unless judged
    for keys in observed:
        assert any(all(a is b for a, b in zip(keys, row, strict=True)) for row in published)


@needs_cuda
def test_every_posture_holds_its_idle_arm(world):
    """On the two-arm blocks plan, the gradient transfer zeroes each pick, place and retract posture's idle arm only."""
    plan = zero_step_plan(world, enable_visualizer=False)
    p, model = plan.particles, world.model
    postures = {op.arg("q_retract" if op.operator.metadata.action_type == "retract" else "q"): op.operator.metadata.arm
                for op in plan.arm_skeleton if op.operator.metadata.action_type in ("pick", "place", "retract")}
    assert set(postures) == set(plan.block_of) and set(postures.values()) == {"left", "right"}
    plan.rollout(p)  # every posture projected, its J kept
    for name in postures:
        p[name].requires_grad_()
        p[name].grad = torch.ones_like(p[name])
    plan.transfer_gradients(p)
    for name, arm in postures.items():
        idle, own = (model.right_arm, model.left_arm) if arm == "left" else (model.left_arm, model.right_arm)
        assert not p[name].grad[:, idle].any() and p[name].grad[:, own].any(), name


@needs_cuda
def test_rollout_viewer_takes_the_conf_and_the_gripper_state(world):
    """The rollout timeline shows each conf with its hand's gripper closed after a pick and open after a place."""
    from types import SimpleNamespace

    plan = zero_step_plan(world, num_opt_steps=2, early_stop_patience=0, enable_visualizer=False)
    config, skeleton = plan.config, plan.arm_skeleton
    hand_open, hand_closed = world.model.fingers_open, world.model.fingers_closed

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
    dof, state = len(world.model.joint_names), {"left": hand_open, "right": hand_open}
    want = [(dof, (hand_open, hand_open))]
    for action in skeleton:
        metadata = action.operator.metadata
        if metadata.action_type in ("pick", "place"):
            state[metadata.arm] = hand_closed if metadata.action_type == "pick" else hand_open
            want.append((dof, (state["left"], state["right"])))
    assert len(want) > 2 and vis.shown == want
