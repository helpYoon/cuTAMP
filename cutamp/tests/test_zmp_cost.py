"""The ZMP in cuRobo's trajopt: both robots' planners capture and plan with its cost on, and the slopes of that cost
and of the torques (with the floor's push) through trajopt's B-spline knots match finite differences."""

import gc

import pytest
import torch

from cutamp.tests.conftest import needs_cuda

MOVES = {"t2": {"left_shoulder_roll_joint": 0.8}, "t1": {"Left_Shoulder_Roll": 0.8}}  # the left arm raised sideways


def _env(robot):
    from cutamp.problem.utils import load_env, resolve_env_path
    from cutamp.tests.t2_scene import t2_blocks_env

    return t2_blocks_env() if robot == "t2" else load_env(resolve_env_path("blocks_t1"))


def _home_soles(model, device_cfg) -> torch.Tensor:
    """``[2, 3]``: ``model``'s soles at its home, as x, y, yaw."""
    from curobo.types import JointState

    from cutamp.robots.t1 import get_t1_kinematics
    from cutamp.stepping.stance import planar
    from cutamp.utils.common import sole_matrices

    kin = get_t1_kinematics(model, device_cfg)
    home = torch.tensor(model.home, device=device_cfg.device)[None]
    ks = kin.compute_kinematics(JointState.from_position(home, joint_names=list(kin.joint_names)))
    return planar(sole_matrices(ks.tool_poses, model.sole_frames))


def _planner(robot, use_cuda_graph):
    from curobo.types import DeviceCfg

    from cutamp.robots import load_model
    from cutamp.robots.t1 import get_t1_motion_planner
    from cutamp.utils.common import get_world_cfg

    model, dc = load_model(robot), DeviceCfg()
    soles = _home_soles(model, dc)
    planner = get_t1_motion_planner(model, get_world_cfg(_env(robot), include_movables=True),
                                    use_cuda_graph=use_cuda_graph, device_cfg=dc, initial_soles=soles)
    return model, soles, planner


def _plan(planner, model, robot):
    """plan_cspace's result from home at rest to home with ``MOVES[robot]``."""
    from curobo.types import JointState

    names = list(planner.trajopt_solver.joint_names)
    start = torch.tensor(model.home, device=planner.trajopt_solver.optimizer_rollouts[0].device_cfg.device)[None]
    goal = start.clone()
    for joint, delta in MOVES[robot].items():
        goal[0, names.index(joint)] += delta
    return planner.plan_cspace(JointState.from_position(goal, joint_names=names),
                               JointState.from_position(start, joint_names=names), max_attempts=1)


@needs_cuda
@pytest.mark.parametrize("robot", ["t2", "t1"])
def test_planners_capture_and_plan_with_the_zmp_cost(robot, monkeypatch):
    import cutamp._curobo_internals as internals

    added, add = [], internals.add_extra_cost
    monkeypatch.setattr(internals, "add_extra_cost", lambda p, name, cost: (added.append(name), add(p, name, cost)))
    model, _, planner = _planner(robot, use_cuda_graph=True)
    assert added == ["com_polygon", "zmp_polygon"]
    for _ in range(2):  # the first call captures cuRobo's graphs, the second replays them
        assert bool(_plan(planner, model, robot).success.any())


@pytest.fixture(scope="module")
def t2_rollout():
    """The T2's eager planner after one planned segment: its model, home soles, first trajopt optimizer rollout and
    the segment's knots in each of that rollout's rows."""
    model, soles, planner = _planner("t2", use_cuda_graph=False)
    result = _plan(planner, model, "t2")
    assert bool(result.success.any())
    rollout = planner.trajopt_solver.optimizer_rollouts[0]
    knots = result.solution.reshape(-1, *result.solution.shape[-2:])[:1].repeat(rollout.batch_size, 1, 1).detach()
    yield model, soles, planner, rollout, knots
    del planner, rollout, result
    gc.collect()
    torch.cuda.empty_cache()


def _slopes(functional, knots, base, eps=1e-3):
    """``[(autograd, central difference)]``: ``functional``'s slope at ``knots`` along three random unit directions,
    the last moving the limbs only (``base``: the base joints' columns)."""
    x = knots.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(functional(x), x)
    gen = torch.Generator(device=knots.device).manual_seed(0)
    out = []
    for k in range(3):
        d = torch.randn(knots.shape, device=knots.device, generator=gen)
        if k == 2:
            d[..., base] = 0.0
        d /= d.norm()
        with torch.no_grad():
            fd = (functional(knots + eps * d) - functional(knots - eps * d)) / (2 * eps)
        out.append((float((grad * d).sum()), float(fd)))
    return out


@needs_cuda
def test_the_zmp_costs_slope_through_the_knots_matches_finite_differences(t2_rollout):
    # The ZMP is read from the transition's first RNEA pass. Through the floor-push hook as it was (one Dynamics for
    # both passes, the first read under no_grad) this slope was 5.8 times off (the feasibility study, 2026-12-01).
    # The stance is moved 0.3 m ahead so that every frame's ZMP is past the region's back side alone: the distance
    # is smooth there, with no corner between two sides.
    from cutamp.optimization.objective.balance import ComOverStanceCostCfg, ZmpOverAchievedStanceCost

    model, soles, planner, rollout, knots = t2_rollout
    ahead = soles.clone()
    ahead[:, 0] += 0.3
    cfg = ComOverStanceCostCfg(weight=[1.0], device_cfg=rollout.device_cfg)
    support = list(planner.trajopt_solver.tool_frames).index(model.support.link)
    cost = ZmpOverAchievedStanceCost(cfg, ahead, model, support)
    weights = None

    def functional(x):
        nonlocal weights
        outside = cost.outside(rollout.evaluate_action(x).state)
        assert float(outside.min()) > 0.1
        if weights is None:
            weights = torch.randn(outside.shape, device=x.device, generator=torch.Generator(x.device).manual_seed(1))
        return (weights * outside).sum()

    for auto, fd in _slopes(functional, knots, model.base):
        assert auto == pytest.approx(fd, rel=1e-3)


@needs_cuda
def test_the_torques_slope_through_the_knots_counts_the_floors_push(t2_rollout):
    # Trajopt's torque cost reads the second RNEA pass, whose floor push (f_ext) comes from the first. Held fixed in
    # the gradient, the slope was wrong, in one direction of the study with the wrong sign (-0.138 against +4.95).
    model, _, _, rollout, knots = t2_rollout
    weights = None

    def functional(x):
        nonlocal weights
        tau = rollout.evaluate_action(x).state.joint_torque
        if weights is None:
            weights = torch.randn(tau.shape, device=tau.device, generator=torch.Generator(tau.device).manual_seed(2))
        return (weights * tau).sum()

    # At eps 1e-3 the float32 sum of ~34000 torques rounds the difference by about 2 (one direction's slope is 50); at
    # 1e-2 all three directions agree within 0.3 %.
    for auto, fd in _slopes(functional, knots, model.base, eps=1e-2):
        assert auto == pytest.approx(fd, rel=1e-2)
