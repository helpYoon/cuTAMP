"""The hard bound of a step: every landing the planner optimizes stays reachable by the legs.

Torch only, fixed loop counts, no host syncs: every method can be recorded in a CUDA graph; its constants are built
once, in ``__init__``, on the device. Ported from the study's ``step_bound.py`` and ``step_bound2.py``.

A command ``c = (x, y, yaw)`` is the pose of the swung sole in the planted sole's frame. The grid is for a left swing; a
right swing is evaluated on the mirror image ``(x, -y, -yaw)`` (the legs are left-right symmetric up to 0.014 rad in the
vendor's hip-yaw limits).

* :meth:`StepBound.g` is the test, allowed where it is at most 0: at least ``STEP_KIN_MARGIN`` inside the kinematic set
  (:mod:`cutamp.stepping.step_set`) for a swing of either foot, so the landed stance is one the legs can stand on and lift
  either foot from (the derived part); and the command inside the range the controller's landing command was trained
  on (:func:`trained_box`, the controller's reach, the model's ``step`` facts), mirrored for a right swing. The trained
  range is tested on the command alone: the other foot's next command from a legal landing may lie outside it.
"""

import math
from functools import cache, lru_cache

import torch

from cutamp.stepping.stance import STEP_KIN_MARGIN, rel_pose
from cutamp.stepping.step_set import StepSetGrid, rho


@cache
def _const(values, dtype, device):
    """A constant made once per (values, dtype, device): building a tensor from Python numbers is a host-to-device
    copy, which a CUDA graph cannot record."""
    return torch.tensor(values, dtype=dtype, device=device)


def _axes(yaw):
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((torch.stack((c, s), -1), torch.stack((-s, c), -1)), -2)  # (..., 2 axes, 2)


def sole_half(model):
    """Half extents of the sole's rectangle: a robot fact, ``sole_box / 2`` of the model."""
    return tuple(float(v) / 2 for v in model.sole_box)


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def travel(c0: torch.Tensor, c: torch.Tensor, rho: float) -> torch.Tensor:
    """``[N]``: the distance of the sole centres plus ``rho`` (m per rad, :func:`~cutamp.stepping.step_set.rho`) times
    the yaw change, for stances ``[N, 3]``."""
    return (c[:, :2] - c0[:, :2]).norm(dim=-1) + rho * wrap(c[:, 2] - c0[:, 2]).abs()


def sole_gap(c: torch.Tensor, half) -> torch.Tensor:
    """``[N]`` m: the separating-axis gap of the two sole rectangles of half extents ``half`` (:func:`sole_half`), the
    planted one at the origin and the swung one at ``c`` ``[N, 3]``. Negative = minus the penetration depth (the
    shortest translation that separates them; exact). Positive = the largest gap along the four face normals: a lower
    bound of the distance, exact when the closest features are a corner and a side."""
    h = _const(half, c.dtype, c.device)
    aa, ab = _axes(torch.zeros_like(c[..., 2])), _axes(c[..., 2])
    axes = torch.cat((aa, ab), -2)  # (..., 4, 2)
    dist = torch.einsum("...kj,...j->...k", axes, c[..., :2].contiguous()).abs()
    ra = (torch.einsum("...kj,...ij->...ki", axes, aa).abs() * h).sum(-1)
    rb = (torch.einsum("...kj,...ij->...ki", axes, ab).abs() * h).sum(-1)
    return (dist - ra - rb).max(-1).values


def trained_box(c_left: torch.Tensor, facts, half, rho: float) -> torch.Tensor:
    """``[N]``: at most 0 inside the range the controller's landing command was trained on (``facts``, a robot's
    :class:`~cutamp.robots.model.StepFacts`), for left-swing commands ``c_left`` ``[N, 3]`` (yaw wrapped first): the
    largest of the x, y and yaw faces' distances (yaw counted at ``rho`` per radian) and the sole gap's shortfall from
    ``facts.sole_gap`` (soles of half extents ``half``)."""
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
    def __init__(self, grid: StepSetGrid, model, device, dtype=torch.float32):
        self.device, self.dtype = device, dtype
        self.facts, self.half, self.rho = model.step, sole_half(model), rho(model)
        xs, ys, ps = grid.xs, grid.ys, grid.ps
        self.vol = torch.tensor(grid.sdf, device=device, dtype=dtype)  # [nx, ny, nyaw]
        self.lo = torch.tensor([xs[0], ys[0], ps[0]], device=device, dtype=dtype)
        self.hi = torch.tensor([xs[-1], ys[-1], ps[-1]], device=device, dtype=dtype)
        self.metric = torch.tensor([1.0, 1.0, grid.rho], device=device, dtype=dtype)
        self.margin = STEP_KIN_MARGIN
        self.sign = torch.tensor([1.0, -1.0, -1.0], device=device, dtype=dtype)  # the mirror

    # ---- the test -------------------------------------------------------------------------------------------------
    def _mirror(self, c):
        return c * self.sign

    def _interp(self, cc):
        """Trilinear interpolation of the signed distance in one call (grid_sample; its last coordinate indexes x)."""
        g = 2.0 * (cc - self.lo) / (self.hi - self.lo) - 1.0
        return torch.nn.functional.grid_sample(
            self.vol[None, None],
            g.flip(-1).view(1, -1, 1, 1, 3),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).view(-1)

    def _kin(self, c_left):
        """The derived part of stances ``[N, 3]`` given as left-swing commands: the kinematic set's signed distance plus
        ``STEP_KIN_MARGIN``."""
        c = torch.cat([c_left[:, :2], wrap(c_left[:, 2:3])], -1)
        cc = torch.minimum(torch.maximum(c, self.lo), self.hi)
        kin = self._interp(cc) + ((c - cc) * self.metric).norm(dim=-1)  # outside the grid it keeps growing
        return kin + self.margin

    def g(self, c: torch.Tensor, swing_left: torch.Tensor) -> torch.Tensor:
        """``[N]``: allowed where at most 0. ``c`` ``[N, 3]`` is the command of the foot ``swing_left`` ``[N]`` names.
        The derived part tests the stance as a left swing and as the other foot's swing; the trained range tests the
        command alone (:func:`trained_box`, on its left-swing equivalent)."""
        cl = torch.where(swing_left.unsqueeze(-1), c, self._mirror(c))
        kin = torch.maximum(self._kin(cl), self._kin(self._mirror(rel_pose(cl, torch.zeros_like(cl)))))
        return torch.maximum(kin, trained_box(cl, self.facts, self.half, self.rho))


@lru_cache(maxsize=8)
def planner_step_bound(model, device, dtype=torch.float32):
    """``model``'s :class:`StepBound` on its step set (:func:`~cutamp.stepping.step_set.load_step_set`), made once per
    model, device and dtype."""
    from cutamp.stepping.step_set import load_step_set

    return StepBound(load_step_set(model), model, device, dtype)
