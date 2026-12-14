import pytest
import torch

from cutamp.optimization.ik import pose_constraints
from cutamp.stepping.chart import chart_key
from cutamp.stepping.stance import UNIT_M, stance_joint_limits
from cutamp.optimization.loop.plan_optimization import targets_of_values
from cutamp.tests.conftest import make_plan, needs_cuda


def pick(plan):
    """Return the pick's posture name, arm, stance, hand target and chart heading at the plan's start."""
    p, op = plan.particles, plan.groups[0][1]
    name = op.arg("q")
    stance = plan.stance_table(p)[name].detach().clone()
    target = targets_of_values(plan.groups, plan.world, plan.pools, p, project=False)[1][0]
    return name, op.operator.metadata.arm, stance, target, p[chart_key(name)].detach().clone()


@needs_cuda
def test_the_projection_returns_the_hand_and_the_soles(stepped_call):
    plan = make_plan(stepped_call)
    name, arm, stance, target, heading = pick(plan)
    q0 = plan.particles[name].detach().clone()
    near = pose_constraints.residuals(plan.world, q0, stance, target, arm, heading=heading)[0].abs().amax(1) < 5e-3  # in reach at start
    assert near.sum() >= 8
    stance[:, 0, 0] += 0.01                                                               # the left sole 1 cm on
    q, jac = pose_constraints.project(plan.world, q0, stance, target, arm, heading=heading)
    assert jac.shape == (16, 18, len(q0[0])) and jac.dtype == torch.float64 and q.dtype == q0.dtype
    lower, upper = stance_joint_limits(stance, *plan.world.joint_limits, plan.world.model, heading=heading)
    assert (q >= lower).all() and (q <= upper).all()

    def on_a_limit(x):
        return (x <= lower + 1e-7) | (x >= upper - 1e-7)

    def left(x, *hand):
        return pose_constraints.residuals(plan.world, x, stance, *hand, heading=heading)[0].abs().amax(1)

    # A row where a joint met a limit on the way may keep a miss that the next projection closes.
    met = (on_a_limit(q) & ~on_a_limit(q0)).any(1)
    assert (near & ~met).sum() >= 1 and left(q, target, arm)[near & ~met].amax() < 1e-4
    again, _ = pose_constraints.project(plan.world, q, stance, target, arm, heading=heading)
    assert left(again, target, arm)[near].amax() < 1e-4
    torch.testing.assert_close(again[near & ~met], q[near & ~met], atol=1e-4, rtol=0)
    q_feet, jac_feet = pose_constraints.project(plan.world, q0, stance, heading=heading)                # a retract: soles only
    assert jac_feet.shape == (16, 12, len(q0[0]))
    met = (on_a_limit(q_feet) & ~on_a_limit(q0)).any(1)
    # .all(), since the selected rows may be none.
    assert (left(q_feet)[near & ~met] < 1e-4).all() and left(q_feet)[near].amax() < UNIT_M
    with pytest.raises(ValueError):
        pose_constraints.residuals(plan.world, q0, stance, target, heading=heading)


@needs_cuda
def test_the_correction_stays_inside_the_joint_limits(stepped_call):
    plan = make_plan(stepped_call)
    name, arm, stance, target, heading = pick(plan)
    q0 = plan.particles[name].detach().clone()
    knee = list(plan.world.model.joint_names).index("left_knee_pitch_joint")
    stance[:, 0, 0] += 0.30                                   # a stance the posture cannot reach in one correction
    lower, upper = stance_joint_limits(stance, *plan.world.joint_limits, plan.world.model, heading=heading)
    q0[:, knee] = upper[:, knee]
    q, jac = pose_constraints.project(plan.world, q0, stance, target, arm, heading=heading)
    assert q.isfinite().all() and (q >= lower).all() and (q <= upper).all()
    assert torch.equal(q[:, knee], upper[:, knee]) and (jac[:, :, knee] == 0).all()


@needs_cuda
def test_a_row_that_is_not_a_number_is_left_alone(stepped_call):
    plan = make_plan(stepped_call)
    name, arm, stance, target, heading = pick(plan)
    q0 = plan.particles[name].detach().clone()
    clean, _ = pose_constraints.project(plan.world, q0, stance, target, arm, heading=heading)
    stance[3] = float("nan")
    q, jac = pose_constraints.project(plan.world, q0, stance, target, arm, heading=heading)
    assert torch.equal(q[3], q0[3]) and (jac[3] == 0).all()
    keep = torch.arange(16, device=q.device) != 3
    torch.testing.assert_close(q[keep], clean[keep])


@needs_cuda
def test_the_kept_gradient_moves_neither_hand_nor_feet(stepped_call):
    plan = make_plan(stepped_call)
    name, arm, stance, target, heading = pick(plan)
    _, jac = pose_constraints.project(plan.world, plan.particles[name].detach().clone(), stance, target, arm, heading=heading)
    g = torch.randn(16, len(plan.world.model.joint_names), generator=torch.Generator().manual_seed(0)).to(jac.device)
    kept, mu = pose_constraints.decompose_gradient(g, jac)
    assert kept.dtype == g.dtype and mu.shape == (16, 18)
    assert (jac @ kept.double()[..., None]).abs().amax() < 1e-5
    g[2, 0] = float("nan")
    kept, mu = pose_constraints.decompose_gradient(g, jac)
    assert kept[2].isnan().any() and (mu[2] == 0).all() and kept[3].isfinite().all()


def slopes(plan, w, move):
    """Return the measured change of ``w . q`` per unit of ``move``, the multipliers and the stance and target."""
    name, arm, stance, target, heading = pick(plan)
    q0, jac = pose_constraints.project(plan.world, plan.particles[name].detach().clone(), stance, target, arm, heading=heading)
    _, mu = pose_constraints.decompose_gradient(w.expand(16, -1).contiguous(), jac)
    d = 1e-3
    moved_stance, moved_target = move(stance.clone(), target.clone(), d)
    q1, _ = pose_constraints.project(plan.world, q0, moved_stance, moved_target, arm, heading=heading)
    return ((q1 - q0) @ w) / d, mu, (stance, target)


@needs_cuda
def test_the_soles_share_is_the_slope_along_the_held_surface(stepped_call):
    plan = make_plan(stepped_call)
    w = torch.randn(len(plan.world.model.joint_names), generator=torch.Generator().manual_seed(1)).cuda()
    for foot, k in ((0, 0), (1, 1), (0, 2)):
        def move(stance, target, d, foot=foot, k=k):
            stance[:, foot, k] += d
            return stance, target
        measured, mu, (stance, _) = slopes(plan, w, move)
        s = stance.clone().requires_grad_(True)
        share = torch.autograd.grad(pose_constraints.stance_transfer(mu, s), s)[0][:, foot, k]
        error = (measured - share.to(measured)).abs() / (share.abs().to(measured) + 1e-3 * w.norm())
        assert error.median() < 0.05


@needs_cuda
def test_the_hands_share_is_the_slope_along_the_held_surface(stepped_call):
    plan = make_plan(stepped_call)
    w = torch.randn(len(plan.world.model.joint_names), generator=torch.Generator().manual_seed(2)).cuda()
    def move(stance, target, d):
        target[:, 0, 3] += d
        return stance, target
    measured, mu, (_, target) = slopes(plan, w, move)
    t = target.clone().requires_grad_(True)
    share = torch.autograd.grad(pose_constraints.target_transfer(mu, t), t)[0][:, 0, 3]
    error = (measured - share.to(measured)).abs() / (share.abs().to(measured) + 1e-3 * w.norm())
    assert error.median() < 0.05


def test_a_share_ignores_a_row_that_is_not_a_number():
    mu = torch.ones(2, 12)
    stance = torch.zeros(2, 2, 3)
    stance[1] = float("nan")
    s = stance.clone().requires_grad_(True)
    grad = torch.autograd.grad(pose_constraints.stance_transfer(mu, s), s)[0]
    assert (grad[0] != 0).any() and (grad[1] == 0).all()
    target = torch.eye(4).repeat(2, 1, 1)
    target[1] = float("nan")
    t = target.clone().requires_grad_(True)
    share = pose_constraints.target_transfer(torch.ones(2, 18), t)
    grad = torch.autograd.grad(share, t)[0]
    assert share.isfinite() and (grad[0] != 0).any() and (grad[1] == 0).all()
    with pytest.raises(ValueError):
        pose_constraints.target_transfer(torch.ones(2, 12), target)          # a retract's soles are not hand rows
