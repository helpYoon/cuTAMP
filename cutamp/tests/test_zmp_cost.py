"""The ZMP in cuRobo's trajopt: both robots' planners capture and plan with its cost on, their balance code the Warp
kernels' and never the PyTorch reference's; and on the T2 (the costs are one code for both robots, read through each
robot's model) its ZMP and distance are the balance gate's; the slopes of that cost and of the torques (with the
floor's push) through trajopt's B-spline knots match finite differences, and the kernels' slopes through the knots are
the reference's; trajopt's success tests hold every frame to the functional region, replayed as computed; an arm motion
that starts while the robot still moves plans; and the floor push's second Dynamics keeps the buffers its captured
graphs read."""

import gc
import math
from types import SimpleNamespace

import pytest
import torch

from cutamp.tests.conftest import needs_cuda

# The left arm raised sideways; the T2's also forward, or its ZMP would move only 2.8 mm fore-aft.
MOVES = {"t2": {"left_shoulder_roll_joint": 0.8, "left_shoulder_pitch_joint": -0.8}, "t1": {"Left_Shoulder_Roll": 0.8}}
FLOOR_BUFFERS = ("_tau_buffer", "_forward_cache", "_grad_q_buffer", "_grad_qd_buffer", "_grad_qdd_buffer",
                 "_grad_f_ext_buffer")


def _env(robot):
    from cutamp.problem.utils import load_env, resolve_env_path
    from cutamp.tests.t2_scene import t2_blocks_env

    return t2_blocks_env() if robot == "t2" else load_env(resolve_env_path("blocks"))


def _home_soles(model, device_cfg) -> torch.Tensor:
    """``[2, 3]``: ``model``'s soles at its home, as x, y, yaw."""
    from curobo.types import JointState

    from cutamp.robots.curobo import get_kinematics
    from cutamp.stepping.stance import planar
    from cutamp.utils.common import sole_matrices

    kin = get_kinematics(model, device_cfg)
    home = torch.tensor(model.home, device=device_cfg.device)[None]
    ks = kin.compute_kinematics(JointState.from_position(home, joint_names=list(kin.joint_names)))
    return planar(sole_matrices(ks.tool_poses, model.sole_frames))


def _planner(robot, use_cuda_graph):
    from curobo.types import DeviceCfg

    from cutamp.robots import load_model
    from cutamp.robots.curobo import get_motion_planner
    from cutamp.utils.common import get_world_cfg

    model, dc = load_model(robot), DeviceCfg()
    soles = _home_soles(model, dc)
    planner = get_motion_planner(model, get_world_cfg(_env(robot), include_movables=True),
                                    use_cuda_graph=use_cuda_graph, device_cfg=dc, initial_soles=soles, heading=0.0)
    return model, soles, planner


def _plan(planner, model, robot, speed=0.0):
    """plan_cspace's result from home to home with ``MOVES[robot]``, whose joints already move that way at ``speed``
    rad/s (0: home at rest)."""
    from curobo.types import JointState

    names = list(planner.trajopt_solver.joint_names)
    home = torch.tensor(model.home, device=planner.trajopt_solver.optimizer_rollouts[0].device_cfg.device)[None]
    start, goal = (JointState.from_position(home.clone(), joint_names=names) for _ in range(2))
    for joint, delta in MOVES[robot].items():
        goal.position[0, names.index(joint)] += delta
        start.velocity[0, names.index(joint)] = math.copysign(1, delta) * speed
    return planner.plan_cspace(goal, start, max_attempts=1)


def _unbalanceable(model, soles, planner):
    """``(home, forward, stance)``: both arms raised forward from home, on a stance moved back until home's mass
    centre is 5 mm inside the functional region's front, so the goal's is outside, and at rest there: no path or
    timing between them is balanced."""
    from curobo.types import DeviceCfg, JointState

    from cutamp.optimization.objective.balance import ComOverAchievedStanceCost, ComOverStanceCostCfg

    names = list(planner.trajopt_solver.joint_names)
    home = torch.tensor(model.home, device=soles.device)[None]
    forward = home.clone()
    forward[0, [names.index(j) for j in names if "shoulder_pitch" in j.lower()]] -= 1.5

    def outside(q, stance):  # the mass centre's distance past the region, at rest
        cost = ComOverAchievedStanceCost(ComOverStanceCostCfg(weight=[1.0], device_cfg=DeviceCfg()), stance, model, heading=0.0)
        ks = planner.kinematics.compute_kinematics(JointState.from_position(q, joint_names=names))
        return float(cost.outside(SimpleNamespace(cuda_robot_model_state=SimpleNamespace(robot_com=ks.robot_com[None]),
                                                  joint_state=SimpleNamespace(position=q[None]))))

    back = soles.clone()
    back[:, 0] -= 0.2  # far enough back that the region's front side binds; that side moves with the stance
    stance = soles.clone()
    stance[:, 0] += 0.005 + outside(home, back) - 0.2
    assert outside(home, stance) < 0 < outside(forward, stance)
    return home, forward, stance


def _plan_unbalanceable(planner, model, soles, max_attempts):
    """plan_cspace's result for :func:`_unbalanceable`'s segment, the balance cost on its stance, then back home."""
    from curobo.types import JointState

    home, forward, stance = _unbalanceable(model, soles, planner)
    names = list(planner.trajopt_solver.joint_names)
    planner.set_support_stance(stance)
    try:
        with torch.enable_grad():
            return planner.plan_cspace(JointState.from_position(forward, joint_names=names),
                                       JointState.from_position(home, joint_names=names), max_attempts=max_attempts)
    finally:
        planner.set_support_stance(soles)


def _hooked(planner):
    """Every trajopt transition the floor push is hooked into (test_t1_motion._transitions)."""
    from cutamp.tests.test_t1_motion import _transitions

    return _transitions(planner)


def _gate_world(model):
    """What the balance gate reads of a world: the model, its kinematics at home and SegmentTorques on them."""
    from curobo.types import DeviceCfg

    from cutamp.motion.floor_wrench import SegmentTorques
    from cutamp.robots.curobo import get_kinematics

    kin = get_kinematics(model, DeviceCfg())
    from cutamp.robots.curobo import joint_state

    return SimpleNamespace(model=model, kinematics=kin, q_init=torch.tensor(model.home, device=kin.device_cfg.device),
                           segment_torques=SegmentTorques(model, kin.config), locked_heading=0.0,
                           joint_state=lambda q, *, heading, kin=kin: joint_state(kin, q, heading, locked=None))


@needs_cuda
def test_planners_capture_and_plan_with_the_zmp_cost(monkeypatch):
    # Trajopt's balance code is the Warp kernels (wp_balance), captured into cuRobo's graphs: the first plan launches
    # the floor's push with its gradient, both costs and the success test's constraint while a graph is being
    # captured, and no plan runs the PyTorch reference (its pieces raise here if trajopt calls them).
    import cutamp._curobo_internals as internals
    from cutamp.motion import floor_wrench, wp_balance
    from cutamp.optimization.objective import balance

    added, add = [], internals.add_extra_cost
    monkeypatch.setattr(internals, "add_extra_cost", lambda p, name, cost: (added.append(name), add(p, name, cost)))
    model, _, planner = _planner("t2", use_cuda_graph=True)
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
        assert bool(_plan(planner, model, "t2").success.any())
    assert captured == {"floor_wrench_kernel", "floor_wrench_backward_kernel", "com_cost_kernel", "zmp_cost_kernel"}


@pytest.fixture(scope="module", params=["t2"])
def eager(request):
    """Per robot, its eager planner after one planned segment (``_plan``): ``robot``, ``model``, home ``soles``,
    ``planner``, its first trajopt optimizer ``rollout``, the segment's ``knots`` in each of that rollout's rows, the
    segment's interpolated ``plan`` and the gate's ``world`` (``_gate_world``)."""
    robot = request.param
    model, soles, planner = _planner(robot, use_cuda_graph=False)
    result = _plan(planner, model, robot)
    assert bool(result.success.any())
    rollout = planner.trajopt_solver.optimizer_rollouts[0]
    knots = result.solution.reshape(-1, *result.solution.shape[-2:])[:1].repeat(rollout.batch_size, 1, 1).detach()
    e = SimpleNamespace(robot=robot, model=model, soles=soles, planner=planner, rollout=rollout, knots=knots,
                        plan=result.get_interpolated_plan(), world=_gate_world(model))
    del planner, rollout, result
    yield e
    vars(e).clear()
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module", params=["t2"])
def graph(request):
    """Per robot, its planner with cuRobo's CUDA graphs on: ``robot``, ``model``, home ``soles``, ``planner``."""
    model, soles, planner = _planner(request.param, use_cuda_graph=True)
    g = SimpleNamespace(robot=request.param, model=model, soles=soles, planner=planner)
    del planner
    yield g
    vars(g).clear()
    gc.collect()
    torch.cuda.empty_cache()


def _directions(knots, base):
    """Three random unit directions through ``knots``, the last moving the limbs only (``base``: the base joints'
    columns)."""
    gen = torch.Generator(device=knots.device).manual_seed(0)
    out = []
    for k in range(3):
        d = torch.randn(knots.shape, device=knots.device, generator=gen)
        if k == 2:
            d[..., base] = 0.0
        out.append(d / d.norm())
    return out


def _slope(functional, knots, d):
    """``functional``'s slope at ``knots`` along ``d`` by autograd. Read at once: the gradient's storage is one cuRobo
    reuses on the next backward."""
    x = knots.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(functional(x), x)
    return float((grad * d).sum())


def _difference(functional, knots, d, eps):
    """``functional``'s slope at ``knots`` along ``d`` by central difference over ``eps``."""
    with torch.no_grad():
        return float((functional(knots + eps * d) - functional(knots - eps * d)) / (2 * eps))


@needs_cuda
def test_the_costs_zmp_and_its_distance_are_the_gates(eager):
    # Inside trajopt the ZMP cost reads the floor's wrench from its own rollout state; the gate reads it from
    # SegmentTorques (com_zmp_in_support). On the planned segment's frames, the region on a stance shifted and turned,
    # the two are one point frame by frame, and the cost's distance outside is minus the gate's margin
    # (functional_margins) at each frame's hip height. The segment moves the ZMP fore-aft and sideways.
    from curobo.types import JointState

    from cutamp.optimization.objective.balance import (
        ZMP_FZ_FLOOR,
        ComOverStanceCostCfg,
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
    support = list(e.planner.trajopt_solver.tool_frames).index(e.model.support.link)
    cost = ZmpOverAchievedStanceCost(ComOverStanceCostCfg(weight=[1.0], device_cfg=e.rollout.device_cfg), turned,
                                     e.model, support, names, heading=0.0)
    with torch.no_grad():
        state = e.rollout.evaluate_action(e.knots).state
        js = state.joint_state
        frames = JointState(position=js.position[0], velocity=js.velocity[0], acceleration=js.acceleration[0],
                            joint_names=names)
        force, _, _ = e.world.segment_torques.floor(frames, heading=0.0)
        assert float(force[:, 2].min()) > ZMP_FZ_FLOOR  # the cost divides by F_z itself on every frame
        _, zmp = com_zmp_in_support(e.world, frames, heading=0.0)
        X = (fk_state(e.world, e.world.q_init, heading=0.0).tool_poses
             .get_link_pose(e.model.support.link, make_contiguous=True).get_matrix().reshape(4, 4))
        gate_zmp = zmp @ X[:2, :2].T + X[:2, 3]
        span = gate_zmp.amax(0) - gate_zmp.amin(0)
        assert float(span.min()) > 0.005, span  # fore-aft and sideways
        torch.testing.assert_close(cost.zmp(state)[0], gate_zmp, atol=1e-5, rtol=0)
        _, zmp_margin = functional_margins(e.world, frames, turned, heading=0.0)
        torch.testing.assert_close(cost.outside(state)[0], -zmp_margin, atol=1e-5, rtol=0)


@needs_cuda
def test_a_planned_segment_is_inside_the_region_by_the_gates_measure(eager):
    # cuRobo calls the segment a success only if every frame, its own and the interpolated ones, is inside; read the
    # gate's way (the exact ZMP from SegmentTorques) the returned frames are inside too.
    from cutamp.motion.motion_solver import _model_frames
    from cutamp.optimization.objective.balance import functional_margins

    e = eager
    com, zmp = functional_margins(e.world, _model_frames(e.world, e.plan), e.soles, heading=0.0)
    assert float(com.min()) >= 0 and float(zmp.min()) >= 0, (float(com.min()), float(zmp.min()))


@needs_cuda
def test_the_zmp_costs_slope_through_the_knots_matches_finite_differences(eager):
    # The ZMP is read from the transition's first RNEA pass. With one Dynamics for both passes and the first read
    # under no_grad, this slope is 5.8 times off.
    # The stance is moved 0.3 m ahead so that every frame's ZMP is past the region's back side alone: the distance
    # is smooth there, with no corner between two sides.
    from cutamp.optimization.objective.balance import ComOverStanceCostCfg, ZmpOverAchievedStanceCost

    e = eager
    ahead = e.soles.clone()
    ahead[:, 0] += 0.3
    cfg = ComOverStanceCostCfg(weight=[1.0], device_cfg=e.rollout.device_cfg)
    support = list(e.planner.trajopt_solver.tool_frames).index(e.model.support.link)
    cost = ZmpOverAchievedStanceCost(cfg, ahead, e.model, support, e.planner.trajopt_solver.joint_names, heading=0.0)
    weights = None

    def functional(x):
        nonlocal weights
        outside = cost.outside(e.rollout.evaluate_action(x).state)
        assert float(outside.min()) > 0.1
        if weights is None:
            weights = torch.randn(outside.shape, device=x.device, generator=torch.Generator(x.device).manual_seed(1))
        return (weights * outside).sum()

    # At eps 1e-3 float32 rounds the T1's limbs-only difference by 0.1 % (its slope is 0.27: -1.04e-3 at 1e-3, +2.5e-3
    # at 3e-4); at 1e-2 every direction on both robots agrees with autograd within 0.01 % on the T1.
    for d in _directions(e.knots, e.model.base):
        assert _slope(functional, e.knots, d) == pytest.approx(_difference(functional, e.knots, d, 1e-2), rel=1e-3)


@needs_cuda
def test_the_kernels_slopes_through_the_knots_are_the_references(eager):
    # On the planned segment's own rollout state (cuRobo's B-spline, FK and first RNEA pass, their gradients
    # cuRobo's), the stance turned and moved ahead so that frames lie outside the region: each kernel's value and its
    # gradient in the knots are its PyTorch reference's. Measured, as a share of the largest entry: values
    # within 2.7e-7 and gradients within 5.9e-7 (on the T1's segment 1.3e-6 and 5.9e-7).
    from cutamp.motion.floor_wrench import make_floor_wrench_fn
    from cutamp.motion.wp_balance import FloorWrench
    from cutamp.optimization.objective.balance import (
        ComOverAchievedStanceCost,
        ComOverStanceCostCfg,
        ZmpOverAchievedStanceCost,
    )

    e = eager
    stance = e.soles.clone()
    stance[:, 0] += 0.08
    stance[:, 2] += 0.4
    cfg = ComOverStanceCostCfg(weight=[5.0e5], device_cfg=e.rollout.device_cfg)
    names, tools = list(e.planner.trajopt_solver.joint_names), list(e.planner.trajopt_solver.tool_frames)
    com = ComOverAchievedStanceCost(cfg, stance, e.model, heading=0.0)
    zmp = ZmpOverAchievedStanceCost(cfg, stance, e.model, tools.index(e.model.support.link), names, heading=0.0)
    kp = e.rollout.transition_model.robot_dynamics.kinematics_config
    hook = ([names.index(j) for j in e.model.joint_names[e.model.base]],
            tuple(tools.index(f) for f in e.model.sole_frames),
            tuple(kp.link_name_to_idx_map[f] for f in e.model.sole_frames), kp.num_links)

    def push(fn):
        return lambda state: fn(state.joint_state, state.cuda_robot_model_state, state.free_joint_torque)

    pairs = {"floor": (push(FloorWrench(*hook, heading=0.0)), push(make_floor_wrench_fn(*hook))),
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
    # Trajopt's torque cost reads the second RNEA pass, whose floor push (f_ext) comes from the first. Held fixed in
    # the gradient, the slope is wrong: along the limbs-only direction it has the wrong sign on both robots (T2 -1447
    # against +525, T1 -200.5 against +73.6).
    from curobo._src.robot.dynamics.dynamics import Dynamics

    e = eager
    weights = None

    def functional(x):
        nonlocal weights
        tau = e.rollout.evaluate_action(x).state.joint_torque
        if weights is None:
            weights = torch.randn(tau.shape, device=tau.device, generator=torch.Generator(tau.device).manual_seed(2))
        return (weights * tau).sum()

    # At eps 1e-3 the float32 sum of ~34000 torques rounds the difference by about 2 (one direction's slope is 50); at
    # 1e-2 all three directions agree within 0.3 %.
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
    # The second RNEA pass runs on its own Dynamics (floor_dynamics). Wherever cuRobo sizes a transition's Dynamics
    # (update_batch_size), the floor push's follows, its f_ext gradient buffer included, so no call that fits
    # cuRobo's grows it, inside a captured graph or after one.
    e = eager
    for tm in _hooked(e.planner):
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
    # Trajopt's success test on the interpolated frames (the ones plan_cspace returns and the gate checks) holds the
    # mass centre and the ZMP to the functional region: zero on the planned segment's frames, positive on every frame
    # once the stance is 0.3 m ahead of them. Values are [batch, horizon, 1], as cuRobo's metrics stack them. The
    # success test on trajopt's own frames (metrics_rollout) has no balance constraint: one there fails trajectories
    # whose interpolated frames are inside (the shelf's place approach, by up to 3 mm).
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
@pytest.mark.parametrize("graph", ["t2"], indirect=True)
def test_a_segment_that_starts_while_moving_plans_at_the_first_attempt(graph):
    # An arm motion after a step starts with the joints still moving, up to 0.16 rad/s on the T2's plans.
    # cuRobo times such a start at wrong intervals (_curobo_internals.time_moving_starts), so from this one every
    # lane failed the joint limits, where the same move from rest plans at once. The T1's plan fails without any one of
    # that function's three parts, the T2's without the last. The segment still starts at the given speed.
    speed = 0.05
    result = _plan(graph.planner, graph.model, graph.robot, speed=speed)
    assert bool(result.success.any())
    plan = result.get_interpolated_plan()
    names = list(plan.joint_names)
    first = plan.velocity.reshape(-1, len(names))[0, [names.index(joint) for joint in MOVES[graph.robot]]]
    expected = [math.copysign(1, delta) * speed for delta in MOVES[graph.robot].values()]
    assert first.tolist() == pytest.approx(expected, abs=1e-3)


#: The T2's place approach on shelf (op 4, the left hand taking its block to the shelf), from home to this pre-place
#: conf, in the model's joint order: from a T2 check run (t2_shelf_s0's segment 4), where at cuRobo's own pace its ZMP
#: left the functional region by 19.0 cm.
SHELF_PLACE_APPROACH_GOAL = (
    -0.03476, 0.03686, 0.98216, 0.12415, 0.01919, -0.33686, -0.49604, -1.34134, 0.81621, -1.28032, -0.23457, -0.10586,
    0.74904, 0.2, 1.3, 0.0, 0.5, 0.0, 0.0, 0.0, -0.20042, 0.02817, 0.0057, 0.08982, -0.02192, 0.35178, 0.1661,
    -0.18112, -0.10212, 0.03245, 0.35492, 0.35927, -0.18078, 0.01201, 0.02317)


@needs_cuda
def test_the_shelf_place_approach_returns_a_trajectory_inside_the_region():
    # plan_cspace with _plan_arm_to_conf's 20 attempts, on the T2's planner for shelf (graphs on, the scene's
    # objects where they start: nothing held), returns a segment every delivered frame of which is inside the
    # functional region, by the gate's measure and by cuRobo's success test on those frames. Judged on trajopt's own
    # frames too, the call failed all 20 attempts (13 s) although its first attempt's interpolated frames were inside
    # (CoM 2.70 cm, ZMP 1.37 cm).
    from curobo.types import DeviceCfg, JointState

    from cutamp.motion.motion_solver import _model_frames
    from cutamp.optimization.objective.balance import functional_margins
    from cutamp.problem.utils import load_env, resolve_env_path
    from cutamp.robots import load_model
    from cutamp.robots.curobo import get_motion_planner
    from cutamp.utils.common import get_world_cfg

    model, dc = load_model("t2"), DeviceCfg()
    soles = _home_soles(model, dc)
    planner = get_motion_planner(model, get_world_cfg(load_env(resolve_env_path("shelf")), include_movables=True),
                                    use_cuda_graph=True, device_cfg=dc, initial_soles=soles, heading=0.0)
    names = list(planner.trajopt_solver.joint_names)
    assert names == list(model.joint_names)
    home = torch.tensor(model.home, device=dc.device)[None]
    goal = torch.tensor(SHELF_PLACE_APPROACH_GOAL, device=dc.device)[None]
    with torch.enable_grad():
        result = planner.plan_cspace(JointState.from_position(goal, joint_names=names),
                                     JointState.from_position(home, joint_names=names), max_attempts=20)
    assert result is not None and bool(result.success.any())
    world = _gate_world(model)
    com, zmp = functional_margins(world, _model_frames(world, result.get_interpolated_plan()), soles, heading=0.0)
    assert float(com.min()) >= 0 and float(zmp.min()) >= 0, (float(com.min()), float(zmp.min()))
    # The success test's last judgement, the returned seeds' interpolated frames (TrajOptSolver._finalize_result): the
    # balance constraint is there and zero on every frame of at least one seed.
    judged = planner.trajopt_solver.additional_metrics_rollouts["interpolated_rollout"]
    value = _balance_constraint(judged._compute_metrics_from_state_executor.replay(clone_outputs=False))
    assert bool((value.reshape(value.shape[0], -1) == 0).all(1).any())


@needs_cuda
def test_curobo_fails_a_segment_that_cannot_be_balanced(eager):
    # A success test without balance returns such a segment as a success; the interpolated frames' success test
    # fails it.
    e = eager
    result = _plan_unbalanceable(e.planner, e.model, e.soles, max_attempts=2)
    assert result is None or not bool(result.success.any())


def _balance_constraint(metrics) -> torch.Tensor:
    found = metrics.costs_and_constraints.constraints
    return found.values[found.names.index("functional_balance")].clone()


@needs_cuda
def test_captured_success_tests_replay_what_they_compute_eagerly(graph):
    # The interpolated frames' success test's captured graph holds the balance constraint, read through the floor push
    # and the stance buffers (trajopt's own frames' has none). Replayed on its inputs of the last plan, it gives what
    # its function computes eagerly on the same inputs: after the capture, with the stance moved (the constraint then
    # positive on every frame, so the replay reads the moved stance), and after reset_planner and another plan.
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

    assert bool(_plan(g.planner, g.model, g.robot).success.any())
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
    assert bool(_plan(g.planner, g.model, g.robot).success.any())
    compare(True)


def _floor_buffers(planner) -> dict:
    return {(i, b): getattr(tm.floor_dynamics, b).data_ptr() for i, tm in enumerate(_hooked(planner))
            for b in FLOOR_BUFFERS}


@needs_cuda
def test_later_plans_leave_the_floor_push_buffers_their_graphs_captured(graph):
    # A captured graph reads the floor push's buffers where they were at its capture. Later plans (RRT-seeded attempts
    # on a segment that cannot be balanced, a reset planner, another plan) must not move them.
    from cutamp._curobo_internals import reset_planner

    g = graph
    assert bool(_plan(g.planner, g.model, g.robot).success.any())
    buffers = _floor_buffers(g.planner)
    result = _plan_unbalanceable(g.planner, g.model, g.soles, max_attempts=3)
    assert result is None or not bool(result.success.any())
    assert g.planner._last_planning_attempts == 3
    reset_planner(g.planner)
    assert bool(_plan(g.planner, g.model, g.robot).success.any())
    assert _floor_buffers(g.planner) == buffers
