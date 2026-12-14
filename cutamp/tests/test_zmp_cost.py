"""Tests of the ZMP cost and the balance code in cuRobo's trajopt."""

import gc
import math
from types import SimpleNamespace

import pytest
import torch

from cutamp.tests.conftest import (home_soles, needs_cuda, plan_unbalanceable, scene_planner, straight_path,
                                   transitions)

# A left arm move, raised sideways and forward so the ZMP moves both fore-aft and sideways.
MOVE = {"left_shoulder_roll_joint": 0.8, "left_shoulder_pitch_joint": -0.8}
FLOOR_BUFFERS = ("_tau_buffer", "_forward_cache", "_grad_q_buffer", "_grad_qd_buffer", "_grad_qdd_buffer",
                 "_grad_f_ext_buffer")


def _plan(planner, model, speed=0.0):
    """Returns plan_cspace's result from home to home with ``MOVE``, those joints starting at ``speed`` rad/s."""
    from curobo.types import JointState

    names = list(planner.trajopt_solver.joint_names)
    home = torch.tensor(model.home, device=planner.trajopt_solver.optimizer_rollouts[0].device_cfg.device)[None]
    start, goal = (JointState.from_position(home.clone(), joint_names=names) for _ in range(2))
    for joint, delta in MOVE.items():
        goal.position[0, names.index(joint)] += delta
        start.velocity[0, names.index(joint)] = math.copysign(1, delta) * speed
    return planner.plan_cspace(goal, start, max_attempts=1, around=straight_path(start, goal.position))


def _gate_world(model):
    """Returns a stand-in world with what the balance gate reads: the model, its kinematics and SegmentTorques."""
    from curobo.types import DeviceCfg

    from cutamp.motion.floor_wrench import SegmentTorques
    from cutamp.robots.curobo import get_kinematics

    kin = get_kinematics(model, DeviceCfg())
    from cutamp.robots.curobo import joint_state

    return SimpleNamespace(model=model, kinematics=kin, q_init=torch.tensor(model.home, device=kin.device_cfg.device),
                           segment_torques=SegmentTorques(model, kin.config, 0.0), locked_heading=0.0,
                           joint_state=lambda q, *, heading, kin=kin: joint_state(kin, q, heading, locked=None))


@needs_cuda
def test_planners_capture_and_plan_with_the_zmp_cost(monkeypatch):
    # Trajopt captures the Warp balance kernels into cuRobo's graphs and never runs the PyTorch reference.
    import cutamp._curobo_internals as internals
    from cutamp.motion import floor_wrench, wp_balance
    from cutamp.optimization.objective import balance

    added, add = [], internals.add_extra_cost
    monkeypatch.setattr(internals, "add_extra_cost", lambda p, name, cost: (added.append(name), add(p, name, cost)))
    model, _, planner = scene_planner(use_cuda_graph=True)
    assert added == ["com_polygon", "zmp_polygon"]
    captured, launch = set(), wp_balance._launch

    def spy(kernel, frames, inputs, like):
        if torch.cuda.is_current_stream_capturing():
            captured.add(kernel.key)
        launch(kernel, frames, inputs, like)

    def reference(*args, **kwargs):
        raise AssertionError("trajopt ran the PyTorch reference of its balance code")

    monkeypatch.setattr(wp_balance, "_launch", spy)
    monkeypatch.setattr(floor_wrench, "base_wrench", reference)
    monkeypatch.setattr(floor_wrench, "split_between_soles", reference)
    monkeypatch.setattr(balance, "functional_region_bounds", reference)
    for _ in range(2):  # the first call captures cuRobo's graphs, the second replays them
        assert bool(_plan(planner, model).success.any())
    assert captured == {"floor_wrench_kernel", "floor_wrench_backward_kernel", "com_cost_kernel", "zmp_cost_kernel"}


@pytest.fixture(scope="module")
def eager():
    """Yields the eager planner after one planned segment, with its rollout, knots, plan and gate world."""
    model, soles, planner = scene_planner(use_cuda_graph=False)
    result = _plan(planner, model)
    assert bool(result.success.any())
    rollout = planner.trajopt_solver.optimizer_rollouts[0]
    knots = result.solution.reshape(-1, *result.solution.shape[-2:])[:1].repeat(rollout.batch_size, 1, 1).detach()
    e = SimpleNamespace(model=model, soles=soles, planner=planner, rollout=rollout, knots=knots,
                        plan=result.get_interpolated_plan(), world=_gate_world(model))
    del planner, rollout, result
    yield e
    vars(e).clear()
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def graph():
    """Yields the planner with cuRobo's CUDA graphs on, with its model and home soles."""
    model, soles, planner = scene_planner(use_cuda_graph=True)
    g = SimpleNamespace(model=model, soles=soles, planner=planner)
    del planner
    yield g
    vars(g).clear()
    gc.collect()
    torch.cuda.empty_cache()


def _directions(knots, base):
    """Returns three random unit directions through ``knots``, the last leaving the ``base`` columns still."""
    gen = torch.Generator(device=knots.device).manual_seed(0)
    out = []
    for k in range(3):
        d = torch.randn(knots.shape, device=knots.device, generator=gen)
        if k == 2:
            d[..., base] = 0.0
        out.append(d / d.norm())
    return out


def _slope(functional, knots, d):
    """Returns ``functional``'s slope at ``knots`` along ``d`` by autograd."""
    x = knots.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(functional(x), x)
    return float((grad * d).sum())


def _difference(functional, knots, d, eps):
    """Returns ``functional``'s slope at ``knots`` along ``d`` by central difference over ``eps``."""
    with torch.no_grad():
        return float((functional(knots + eps * d) - functional(knots - eps * d)) / (2 * eps))


@needs_cuda
def test_the_costs_zmp_and_its_distance_are_the_gates(eager):
    # On a shifted, turned stance, the cost's ZMP and distance outside match the gate's frame by frame.
    from curobo._src.cost.cost_base_cfg import BaseCostCfg
    from curobo.types import JointState

    from cutamp.optimization.objective.balance import (
        ZMP_FZ_FLOOR,
        ZmpOverAchievedStanceCost,
        fk_state,
        com_zmp_in_support,
        functional_margins,
    )

    e = eager
    yaw = 0.4
    turn = torch.tensor([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]], device=e.soles.device)
    mid = e.soles[:, :2].mean(0)
    turned = e.soles.clone()
    turned[:, :2] = (e.soles[:, :2] - mid) @ turn.T + mid + torch.tensor([0.03, -0.02], device=e.soles.device)
    turned[:, 2] += yaw
    names = list(e.planner.trajopt_solver.joint_names)
    support = list(e.planner.trajopt_solver.tool_frames).index(e.model.support_link)
    cost = ZmpOverAchievedStanceCost(BaseCostCfg(weight=[1.0], device_cfg=e.rollout.device_cfg), turned, e.model,
                                     support, heading=0.0)
    with torch.no_grad():
        state = e.rollout.evaluate_action(e.knots).state
        js = state.joint_state
        frames = JointState(position=js.position[0], velocity=js.velocity[0], acceleration=js.acceleration[0],
                            joint_names=names)
        force, _, _ = e.world.segment_torques.floor(frames, heading=0.0)
        assert float(force[:, 2].min()) > ZMP_FZ_FLOOR  # the cost divides by F_z itself on every frame
        _, zmp = com_zmp_in_support(e.world, frames, heading=0.0)
        X = (fk_state(e.world, e.world.q_init, heading=0.0).tool_poses
             .get_link_pose(e.model.support_link, make_contiguous=True).get_matrix().reshape(4, 4))
        gate_zmp = zmp @ X[:2, :2].T + X[:2, 3]
        span = gate_zmp.amax(0) - gate_zmp.amin(0)
        assert float(span.min()) > 0.005, span  # fore-aft and sideways
        torch.testing.assert_close(cost.zmp(state)[0], gate_zmp, atol=1e-5, rtol=0)
        _, zmp_margin = functional_margins(e.world, frames, turned, heading=0.0)
        torch.testing.assert_close(cost.outside(state)[0], -zmp_margin, atol=1e-5, rtol=0)


@needs_cuda
def test_a_planned_segment_is_inside_the_region_by_the_gates_measure(eager):
    # Every returned frame of a planned segment is inside the region by the gate's measure.
    from cutamp.robots.curobo import model_frames
    from cutamp.optimization.objective.balance import functional_margins

    e = eager
    com, zmp = functional_margins(e.world, model_frames(e.world.model, e.plan), e.soles, heading=0.0)
    assert float(com.min()) >= 0 and float(zmp.min()) >= 0, (float(com.min()), float(zmp.min()))


@needs_cuda
def test_the_zmp_costs_slope_through_the_knots_matches_finite_differences(eager):
    # The stance is moved 0.3 m ahead so every frame's ZMP lies past the region's back side alone.
    from curobo._src.cost.cost_base_cfg import BaseCostCfg

    from cutamp.optimization.objective.balance import ZmpOverAchievedStanceCost

    e = eager
    ahead = e.soles.clone()
    ahead[:, 0] += 0.3
    cfg = BaseCostCfg(weight=[1.0], device_cfg=e.rollout.device_cfg)
    support = list(e.planner.trajopt_solver.tool_frames).index(e.model.support_link)
    cost = ZmpOverAchievedStanceCost(cfg, ahead, e.model, support, heading=0.0)
    weights = None

    def functional(x):
        nonlocal weights
        outside = cost.outside(e.rollout.evaluate_action(x).state)
        assert float(outside.min()) > 0.1
        if weights is None:
            weights = torch.randn(outside.shape, device=x.device, generator=torch.Generator(x.device).manual_seed(1))
        return (weights * outside).sum()

    # eps 1e-2 keeps float32 rounding out of the difference.
    for d in _directions(e.knots, e.model.base):
        assert _slope(functional, e.knots, d) == pytest.approx(_difference(functional, e.knots, d, 1e-2), rel=1e-3)


@needs_cuda
def test_the_kernels_slopes_through_the_knots_are_the_references(eager):
    # With the stance moved and turned, each kernel's value and knot gradient are its PyTorch reference's.
    from curobo._src.cost.cost_base_cfg import BaseCostCfg

    from cutamp.motion.floor_wrench import make_floor_wrench_fn
    from cutamp.motion.wp_balance import FloorWrench
    from cutamp.optimization.objective.balance import ComOverAchievedStanceCost, ZmpOverAchievedStanceCost
    from cutamp.robots.curobo import TRAJOPT_BALANCE_WEIGHT

    e = eager
    stance = e.soles.clone()
    stance[:, 0] += 0.08
    stance[:, 2] += 0.4
    cfg = BaseCostCfg(weight=[TRAJOPT_BALANCE_WEIGHT], device_cfg=e.rollout.device_cfg)
    names, tools = list(e.planner.trajopt_solver.joint_names), list(e.planner.trajopt_solver.tool_frames)
    com = ComOverAchievedStanceCost(cfg, stance, e.model, heading=0.0)
    zmp = ZmpOverAchievedStanceCost(cfg, stance, e.model, tools.index(e.model.support_link), heading=0.0)
    kp = e.rollout.transition_model.robot_dynamics.kinematics_config
    hook = ([names.index(j) for j in e.model.joint_names[e.model.base]],
            tuple(tools.index(f) for f in e.model.sole_frames),
            tuple(kp.link_name_to_idx_map[f] for f in e.model.sole_frames), kp.num_links)

    def push(fn, *heading):
        return lambda state: fn(state.joint_state, state.cuda_robot_model_state, state.free_joint_torque, *heading)

    pairs = {"floor": (push(FloorWrench(*hook, heading=0.0)), push(make_floor_wrench_fn(*hook), 0.0)),
             "com": (com.forward, com.forward_reference), "zmp": (zmp.forward, zmp.forward_reference),
             "violation": (zmp.violation, zmp.violation_reference)}
    weights = {}

    def evaluate(function, name):
        x = e.knots.clone().requires_grad_(True)
        value = function(e.rollout.evaluate_action(x).state)
        if name not in weights:
            gen = torch.Generator(x.device).manual_seed(3)
            weights[name] = 0.5 + torch.rand(value.shape, device=x.device, generator=gen)
        if name == "violation":
            return value.detach().clone(), None
        (grad,) = torch.autograd.grad((weights[name] * value).sum(), x)
        return value.detach().clone(), grad.detach().clone()

    for name, (kernel, reference) in pairs.items():
        (value, grad), (want, want_grad) = evaluate(kernel, name), evaluate(reference, name)
        assert bool((want != 0).any())
        assert float((value - want).abs().max()) <= 1e-5 * float(want.abs().max()), name
        if grad is not None:
            assert bool((want_grad != 0).any())
            assert float((grad - want_grad).abs().max()) <= 5e-5 * float(want_grad.abs().max()), name


@needs_cuda
def test_the_torques_slope_through_the_knots_counts_the_floors_push(eager, monkeypatch):
    # The torque slope counts the floor push, and has the wrong sign when the push is held fixed.
    from curobo._src.robot.dynamics.dynamics import Dynamics

    e = eager
    weights = None

    def functional(x):
        nonlocal weights
        tau = e.rollout.evaluate_action(x).state.joint_torque
        if weights is None:
            weights = torch.randn(tau.shape, device=tau.device, generator=torch.Generator(tau.device).manual_seed(2))
        return (weights * tau).sum()

    # eps 1e-2 keeps float32 rounding out of the difference.
    directions = _directions(e.knots, e.model.base)
    differences = [_difference(functional, e.knots, d, 1e-2) for d in directions]
    for d, fd in zip(directions, differences):
        assert _slope(functional, e.knots, d) == pytest.approx(fd, rel=1e-2)
    floor = e.rollout.transition_model.floor_dynamics
    monkeypatch.setattr(floor, "compute_inverse_dynamics",
                        lambda js, f_ext=None: Dynamics.compute_inverse_dynamics(floor, js, f_ext=f_ext.detach()))
    held = _slope(functional, e.knots, directions[2])
    assert held * differences[2] < 0, (held, differences[2])


@needs_cuda
def test_the_floor_push_dynamics_is_sized_with_curobos_own(eager):
    # The floor push's Dynamics is resized wherever cuRobo resizes a transition's Dynamics.
    e = eager
    for tm in transitions(e.planner):
        rows = tm.robot_dynamics._tau_buffer.shape[0]
        assert [getattr(tm.floor_dynamics, b).shape[0] for b in FLOOR_BUFFERS] == [rows] * len(FLOOR_BUFFERS)
    tm = e.rollout.transition_model
    batch = tm.batch_size
    try:
        tm.update_batch_size(batch + 2)
        rows = tm.robot_dynamics._tau_buffer.shape[0]
        assert rows == (batch + 2) * tm.horizon
        assert [getattr(tm.floor_dynamics, b).shape[0] for b in FLOOR_BUFFERS] == [rows] * len(FLOOR_BUFFERS)
    finally:
        tm.update_batch_size(batch)


@needs_cuda
def test_only_the_interpolated_success_test_holds_balance(eager):
    # Only the interpolated frames' success test holds the mass centre and ZMP to the functional region.
    e = eager
    ts = e.planner.trajopt_solver
    state = e.rollout.evaluate_action(e.knots).state
    ahead = e.soles.clone()
    ahead[:, 0] += 0.3
    assert "functional_balance" not in ts.metrics_rollout.metrics_constraint_manager.compute_costs(state).names
    interpolated = ts.additional_metrics_rollouts["interpolated_rollout"].metrics_constraint_manager
    try:
        for stance, balanced in ((e.soles, True), (ahead, False)):
            e.planner.set_support_stance(stance)
            found = interpolated.compute_costs(state)
            value = found.values[found.names.index("functional_balance")]
            assert value.shape == (*state.joint_state.position.shape[:2], 1)
            assert bool((value == 0).all()) if balanced else bool((value > 0).all())
    finally:
        e.planner.set_support_stance(e.soles)


@needs_cuda
def test_a_segment_that_starts_while_moving_plans_at_the_first_attempt(graph):
    # A segment that starts with the joints moving plans and starts at the given speed.
    speed = 0.05
    result = _plan(graph.planner, graph.model, speed=speed)
    assert bool(result.success.any())
    plan = result.get_interpolated_plan()
    names = list(plan.joint_names)
    first = plan.velocity.reshape(-1, len(names))[0, [names.index(joint) for joint in MOVE]]
    expected = [math.copysign(1, delta) * speed for delta in MOVE.values()]
    assert first.tolist() == pytest.approx(expected, abs=1e-3)


#: The pre-place conf of the left hand's place approach on the shelf scene, in the model's joint order.
SHELF_PLACE_APPROACH_GOAL = (
    -0.03476, 0.03686, 0.98216, 0.12415, 0.01919, -0.33686, -0.49604, -1.34134, 0.81621, -1.28032, -0.23457, -0.10586,
    0.74904, 0.2, 1.3, 0.0, 0.5, 0.0, 0.0, 0.0, -0.20042, 0.02817, 0.0057, 0.08982, -0.02192, 0.35178, 0.1661,
    -0.18112, -0.10212, 0.03245, 0.35492, 0.35927, -0.18078, 0.01201, 0.02317)


@needs_cuda
def test_the_shelf_place_approach_returns_a_trajectory_inside_the_region():
    # Every delivered frame of the shelf approach is inside the region by the gate and by cuRobo's success test.
    from curobo.types import DeviceCfg, JointState

    from cutamp.robots.curobo import model_frames
    from cutamp.optimization.objective.balance import functional_margins
    from cutamp.problem.utils import load_env, resolve_env_path
    from cutamp.robots import load_t2
    from cutamp.robots.curobo import get_motion_planner
    from cutamp.utils.common import get_world_cfg

    model, dc = load_t2(), DeviceCfg()
    soles = home_soles(model, dc)
    planner = get_motion_planner(model, get_world_cfg(load_env(resolve_env_path("shelf")), include_movables=True),
                                    use_cuda_graph=True, device_cfg=dc, initial_soles=soles, heading=0.0)
    names = list(planner.trajopt_solver.joint_names)
    assert names == list(model.joint_names)
    home = torch.tensor(model.home, device=dc.device)[None]
    goal = torch.tensor(SHELF_PLACE_APPROACH_GOAL, device=dc.device)[None]
    start = JointState.from_position(home, joint_names=names)
    with torch.enable_grad():
        result = planner.plan_cspace(JointState.from_position(goal, joint_names=names), start, max_attempts=20,
                                     around=straight_path(start, goal))
    assert result is not None and bool(result.success.any())
    world = _gate_world(model)
    com, zmp = functional_margins(world, model_frames(world.model, result.get_interpolated_plan()), soles, heading=0.0)
    assert float(com.min()) >= 0 and float(zmp.min()) >= 0, (float(com.min()), float(zmp.min()))
    # The success test's last judgement holds the balance constraint at zero on every frame of some seed.
    judged = planner.trajopt_solver.additional_metrics_rollouts["interpolated_rollout"]
    value = _balance_constraint(judged._compute_metrics_from_state_executor.replay(clone_outputs=False))
    assert bool((value.reshape(value.shape[0], -1) == 0).all(1).any())


@needs_cuda
def test_curobo_fails_a_segment_that_cannot_be_balanced(eager):
    e = eager
    result = plan_unbalanceable(e.planner, e.model, e.soles, max_attempts=2)
    assert result is None or not bool(result.success.any())


def _balance_constraint(metrics) -> torch.Tensor:
    found = metrics.costs_and_constraints.constraints
    return found.values[found.names.index("functional_balance")].clone()


@needs_cuda
def test_captured_success_tests_replay_what_they_compute_eagerly(graph):
    # The interpolated success test's graph replays what it computes eagerly, also after a stance move and a reset.
    from cutamp._curobo_internals import reset_planner

    g = graph
    ts = g.planner.trajopt_solver

    def compare(balanced):
        own = ts.metrics_rollout._compute_metrics_from_action_executor
        assert own._graph is not None
        assert "functional_balance" not in own.replay(clone_outputs=False).costs_and_constraints.constraints.names
        executor = ts.additional_metrics_rollouts["interpolated_rollout"]._compute_metrics_from_state_executor
        assert executor._graph is not None
        replayed = _balance_constraint(executor.replay(clone_outputs=False))
        eager = _balance_constraint(executor._capture_fn(*executor.static_inputs, **executor._capture_fn_kwargs))
        torch.testing.assert_close(replayed, eager)
        assert bool((replayed == 0).all()) if balanced else bool((replayed > 0).all())

    assert bool(_plan(g.planner, g.model).success.any())
    compare(True)
    ahead = g.soles.clone()
    ahead[:, 0] += 0.3
    g.planner.set_support_stance(ahead)
    try:
        compare(False)
    finally:
        g.planner.set_support_stance(g.soles)
    compare(True)
    reset_planner(g.planner)
    assert bool(_plan(g.planner, g.model).success.any())
    compare(True)


def _floor_buffers(planner) -> dict:
    return {(i, b): getattr(tm.floor_dynamics, b).data_ptr() for i, tm in enumerate(transitions(planner))
            for b in FLOOR_BUFFERS}


@needs_cuda
def test_later_plans_leave_the_floor_push_buffers_their_graphs_captured(graph):
    # Later plans and a planner reset leave the floor push's buffers where the graphs captured them.
    from cutamp._curobo_internals import reset_planner

    g = graph
    assert bool(_plan(g.planner, g.model).success.any())
    buffers = _floor_buffers(g.planner)
    result = plan_unbalanceable(g.planner, g.model, g.soles, max_attempts=3)
    assert result is None or not bool(result.success.any())
    assert g.planner._last_planning_attempts == 3
    reset_planner(g.planner)
    assert bool(_plan(g.planner, g.model).success.any())
    assert _floor_buffers(g.planner) == buffers
