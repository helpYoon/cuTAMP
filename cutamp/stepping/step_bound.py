"""The hard bound that keeps every landing the planner optimizes reachable by the legs."""

from functools import cache, lru_cache

import torch

from cutamp.stepping.stance import STEP_KIN_MARGIN, rel_pose, wrap
from cutamp.stepping.step_set import StepSetGrid, rho, sole_half

MIRROR = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)  # a left-swing command times this is the right swing


@cache
def _const(values, dtype, device):
    """A tensor of ``values`` made once per dtype and device, so a CUDA graph never records a host copy."""
    return torch.tensor(values, dtype=dtype, device=device)


def _axes(yaw):
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((torch.stack((c, s), -1), torch.stack((-s, c), -1)), -2)  # (..., 2 axes, 2)


def travel(c0: torch.Tensor, c: torch.Tensor, rho: float) -> torch.Tensor:
    """The distance between the sole centres of ``c0`` and ``c`` plus ``rho`` times their yaw change."""
    return (c[:, :2] - c0[:, :2]).norm(dim=-1) + rho * wrap(c[:, 2] - c0[:, 2]).abs()


def sole_gap(c: torch.Tensor, half) -> torch.Tensor:
    """The signed separating-axis gap between the planted sole at the origin and the swung sole at ``c``."""
    h = _const(half, c.dtype, c.device)
    aa, ab = _axes(torch.zeros_like(c[..., 2])), _axes(c[..., 2])
    axes = torch.cat((aa, ab), -2)  # (..., 4, 2)
    dist = torch.einsum("...kj,...j->...k", axes, c[..., :2].contiguous()).abs()
    ra = (torch.einsum("...kj,...ij->...ki", axes, aa).abs() * h).sum(-1)
    rb = (torch.einsum("...kj,...ij->...ki", axes, ab).abs() * h).sum(-1)
    return (dist - ra - rb).max(-1).values


def step_range(c_left: torch.Tensor, facts, half, rho: float) -> torch.Tensor:
    """At most 0 where left-swing commands ``c_left`` lie inside the step range ``facts``, sole gap included."""
    x, y, yaw = c_left[:, 0], c_left[:, 1], wrap(c_left[:, 2])
    return torch.stack(
        [
            x.abs() - facts.x_max,
            facts.y_range[0] - y,
            y - facts.y_range[1],
            rho * (facts.yaw_range[0] - yaw),
            rho * (yaw - facts.yaw_range[1]),
            facts.sole_gap - sole_gap(c_left, half),
        ],
        -1,
    ).amax(-1)


class StepBound:
    """A step's kinematic and step-range test on the step set's grid, with every method recordable in a CUDA graph."""

    def __init__(self, grid: StepSetGrid, model, device, dtype=torch.float32):
        self.facts, self.half, self.rho = model.step, sole_half(model), rho(model)
        xs, ys, ps = grid.xs, grid.ys, grid.ps
        self.vol = torch.tensor(grid.sdf, device=device, dtype=dtype)  # [nx, ny, nyaw]
        self.lo = torch.tensor([xs[0], ys[0], ps[0]], device=device, dtype=dtype)
        self.hi = torch.tensor([xs[-1], ys[-1], ps[-1]], device=device, dtype=dtype)
        self.metric = torch.tensor([1.0, 1.0, self.rho], device=device, dtype=dtype)
        self.margin = STEP_KIN_MARGIN
        self.sign = MIRROR.to(device=device, dtype=dtype)

    def _mirror(self, c):
        return c * self.sign

    def _interp(self, cc):
        """The signed distance at ``cc``, trilinearly interpolated by grid_sample, whose last coordinate indexes x."""
        g = 2.0 * (cc - self.lo) / (self.hi - self.lo) - 1.0
        return torch.nn.functional.grid_sample(
            self.vol[None, None],
            g.flip(-1).view(1, -1, 1, 1, 3),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).view(-1)

    def _kin(self, c_left):
        """The kinematic set's signed distance plus ``STEP_KIN_MARGIN`` at the left-swing commands ``c_left``."""
        c = torch.cat([c_left[:, :2], wrap(c_left[:, 2:3])], -1)
        cc = torch.minimum(torch.maximum(c, self.lo), self.hi)
        kin = self._interp(cc) + ((c - cc) * self.metric).norm(dim=-1)  # outside the grid it keeps growing
        return kin + self.margin

    def g(self, c: torch.Tensor, swing_left: torch.Tensor) -> torch.Tensor:
        """At most 0 where the command ``c`` of the foot ``swing_left`` names lands in the step range on a stance
        either foot can swing from."""
        cl = torch.where(swing_left.unsqueeze(-1), c, self._mirror(c))
        kin = torch.maximum(self._kin(cl), self._kin(self._mirror(rel_pose(cl, torch.zeros_like(cl)))))
        return torch.maximum(kin, step_range(cl, self.facts, self.half, self.rho))


@lru_cache(maxsize=8)
def planner_step_bound(model, device, dtype=torch.float32):
    """``model``'s cached :class:`StepBound` on its step set."""
    from cutamp.stepping.step_set import load_step_set

    return StepBound(load_step_set(model), model, device, dtype)


def step_excess(model, before: torch.Tensor, c: torch.Tensor, side: int):
    """How far command ``c`` of sole ``side`` from ``before`` falls short of and passes ``model``'s travel range, and
    its step bound, each allowed at most 0."""
    bounds, (lo, hi) = planner_step_bound(model, c.device, c.dtype), model.step.travel
    foot_left = torch.full((len(c),), side == 0, device=c.device)
    t = travel(rel_pose(before[:, 1 - side], before[:, side]), c, rho(model))
    return lo - t, t - hi, bounds.g(c, foot_left)
