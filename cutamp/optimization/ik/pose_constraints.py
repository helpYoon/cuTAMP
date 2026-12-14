"""Projection of postures onto their hand and sole constraints, and the transfer of their gradients to the goals."""

import torch

from cutamp.optimization.ik.projection import (
    _pose_residual_and_jacobian,
    _sole_residual_and_jacobian,
    _tool_indices,
    stance_sole_goals,
)
from cutamp.stepping.stance import stance_joint_limits

EPS = 1e-8  # Damping added to the diagonal of J Jᵀ.
MAX_CORRECTION = 0.2  # The largest joint move of one pass, in radians or metres on the base's x and y.


@torch.no_grad()
def residuals(world, q: torch.Tensor, stance: torch.Tensor, target: torch.Tensor | None = None,
              arm: str | None = None, *, heading) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the float64 residuals ``r`` and Jacobian ``J`` of the postures ``q``, the hand's 6 rows first if a
    ``target`` is given and then the stance's 12 sole rows."""
    if target is not None and arm is None:
        raise ValueError("a hand target needs its arm")
    kin = world.kinematics_jac
    q = q.contiguous()
    state = kin.compute_kinematics(world.joint_state(q, heading=heading, kin=kin))
    every = torch.ones_like(q)
    frames, sole_idx = _tool_indices(world, kin)
    r, jac = _sole_residual_and_jacobian(state, sole_idx, stance_sole_goals(stance.to(q)), every)
    r, jac = r.to(torch.float64, copy=True), jac.to(torch.float64, copy=True)  # The kinematics reuses its buffers.
    if target is not None:
        is_left = torch.full((len(q),), world.tool_frame_for_arm(arm) == frames[0][0], device=q.device)
        r_hand, jac_hand = _pose_residual_and_jacobian(state, frames, target.to(q), every, is_left)
        r, jac = torch.cat((r_hand.double(), r), 1), torch.cat((jac_hand.double(), jac), 1)
    return r, jac


@torch.no_grad()
def project(world, q: torch.Tensor, stance: torch.Tensor, target: torch.Tensor | None = None,
            arm: str | None = None, *, heading) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``q`` projected onto its :func:`residuals` by two Newton passes inside the stance's joint limits, and
    the second pass's Jacobian."""
    lower, upper = stance_joint_limits(stance.to(q), *world.joint_limits.to(q), model=world.model, heading=heading)
    for _ in range(2):
        r, jac = residuals(world, q, stance, target, arm, heading=heading)
        ok = r.isfinite().all(1) & jac.isfinite().all((1, 2)) & q.isfinite().all(1) & stance.isfinite().all((1, 2))
        r, jac = r.nan_to_num(0.0) * ok[:, None], jac.nan_to_num(0.0) * ok[:, None, None]
        jac = jac * ~((q <= lower + 1e-7) | (q >= upper - 1e-7))[:, None, :]
        eye = torch.eye(jac.shape[1], dtype=jac.dtype, device=jac.device)
        dq = (jac.mT @ torch.linalg.solve_ex(jac @ jac.mT + EPS * eye, r[..., None])[0])[..., 0]
        largest = dq.abs().amax(1, keepdim=True)
        dq = dq * (MAX_CORRECTION / largest.clamp_min(1e-12)).clamp(max=1.0)
        q = torch.where(ok[:, None], (q + dq.to(q)).clamp(lower, upper), q)
    return q, jac


def decompose_gradient(grad: torch.Tensor, jac: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the part of ``grad`` that moves no constraint row of ``jac``, and the float64 multipliers ``mu`` of
    those rows."""
    fine = grad.isfinite().all(1)
    g = torch.where(fine[:, None], grad, 0).double()
    jac = jac.double()
    eye = torch.eye(jac.shape[1], dtype=jac.dtype, device=jac.device)
    mu = torch.linalg.solve_ex(jac @ jac.mT + EPS * eye, jac @ g[..., None])[0][..., 0]
    kept = torch.where(fine[:, None], (g - (jac.mT @ mu[..., None])[..., 0]).to(grad), grad)
    return kept, mu


def stance_transfer(mu: torch.Tensor, stance: torch.Tensor) -> torch.Tensor:
    """Return a scalar whose gradient carries the sole rows' multipliers ``mu`` onto whatever ``stance`` depends on."""
    rows = mu.detach()[:, -12:].reshape(-1, 2, 6)
    soles = torch.cat((rows[..., :2], rows[..., 5:]), -1).to(stance)  # Each sole's x, y and yaw rows.
    fine = stance.isfinite().all((1, 2))
    return (soles * torch.where(fine[:, None, None], stance, 0)).sum()


def target_transfer(mu: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return a scalar whose gradient carries the hand rows' multipliers ``mu`` onto whatever ``target`` depends on."""
    if mu.shape[1] != 18:
        raise ValueError(f"a hand's transfer needs the 18 constraint rows of a pick or place; got {mu.shape[1]}")
    m = mu.detach()[:, :6].to(target)
    target = torch.where(target.isfinite().all((1, 2))[:, None, None], target, 0)
    rot = target[:, :3, :3]
    a = rot @ rot.detach().mT
    theta = 0.5 * torch.stack((a[:, 2, 1] - a[:, 1, 2], a[:, 0, 2] - a[:, 2, 0], a[:, 1, 0] - a[:, 0, 1]), -1)
    return (m[:, :3] * target[:, :3, 3]).sum() + (m[:, 3:] * theta).sum()
