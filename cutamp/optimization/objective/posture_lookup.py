"""The posture lookup: a table of people's recorded reaches, keyed by hand position, finger direction and stance
shape, returns the whole-body posture they took for that hand pose, written relative to the stance.

The fixed numbers (key scales, neighbour counts, kernel width) were fixed on held-out people, see
docs/superpowers/specs/2026-12-18-human-posture-lookup-design.md, not tuned on planner scenes.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from cutamp.robots.model import RobotModel
from cutamp.stepping.chart import rechart
from cutamp.stepping.stance import into_chart, stance_heading
from cutamp.task_planning.comfort import in_stance

FINGER_SCALE, STANCE_SCALE, NEIGHBOURS, KERNEL_M, SPREAD_NEIGHBOURS = 0.25, 0.5, 8, 0.08, 32


class ReachTable(NamedTuple):
    key: Tensor  # [M, 8]
    posture: Tensor  # [M, dof], stance-relative
    overall_var: Tensor  # [dof], the variance of `posture` over its rows
    fingers_in_tool: Tensor  # [3], the fingers' unit direction in the hand's tool frame


def stance_shape(stances: Tensor, arm: str) -> Tensor:
    """``[B, 2]``: the stagger (the far sole's lead, signed by ``arm``) and the width of ``stances`` ``[B, 2, 3]``."""
    stances = stances.to(torch.float64)
    sole = torch.stack([in_stance(stances, stances[:, i, :2], xp=torch) for i in (0, 1)], 1)
    d = sole[:, 1] - sole[:, 0]
    return torch.stack((d[:, 0] if arm == "right" else -d[:, 0], d[:, 1].abs()), -1)


def reach_key(world_from_ee: Tensor, arm: str, stances: Tensor, fingers_in_tool: Tensor) -> Tensor:
    """``[B, 8]``: the hand's position, the scaled finger direction (both in the stance frame) and the scaled shape."""
    world_from_ee, stances = world_from_ee.to(torch.float64), stances.to(torch.float64)
    xy = in_stance(stances, world_from_ee[:, :2, 3], xp=torch)
    fingers = (world_from_ee[:, :3, :3] @ fingers_in_tool.to(torch.float64)[:, None])[..., 0]
    h = stance_heading(stances[..., 2])
    c, s = h.cos(), h.sin()
    fx, fy = c * fingers[:, 0] + s * fingers[:, 1], c * fingers[:, 1] - s * fingers[:, 0]
    fingers = torch.stack((fx, fy, fingers[:, 2]), -1)
    return torch.cat((xy, world_from_ee[:, 2:3, 3], FINGER_SCALE * fingers, STANCE_SCALE * stance_shape(stances, arm)), -1)


def _centre(stances: Tensor) -> Tensor:
    """``[B, 2]``: the stance centre in the stance chart."""
    stances = stances.to(torch.float64)
    h = stance_heading(stances[..., 2])
    return into_chart(torch.cat((stances[..., :2].mean(1), h[:, None]), -1), h)[:, :2]


def to_stance(q: Tensor, stances: Tensor, *, heading) -> Tensor:
    """``[B, dof]``: posture ``q`` charted at ``heading`` moved into the stance frame of ``stances`` ``[B, 2, 3]``."""
    stances = stances.to(torch.float64)
    out = rechart(q, heading, stance_heading(stances[..., 2]))
    return torch.cat((out[:, :2] - _centre(stances), out[:, 2:]), -1)


def from_stance(rel: Tensor, stances: Tensor, *, heading) -> Tensor:
    """``[B, dof]``: the inverse of :func:`to_stance`, a stance-relative posture charted at ``heading``."""
    stances = stances.to(torch.float64)
    rel = rel.to(torch.float64)
    out = torch.cat((rel[:, :2] + _centre(stances), rel[:, 2:]), -1)
    return rechart(out, stance_heading(stances[..., 2]), heading)


def look_up(table: ReachTable, key: Tensor) -> tuple[Tensor, Tensor]:
    """``[B, dof]`` posture, the kernel-weighted mean of the nearest recorded reaches to ``key`` ``[B, 8]``, and its
    ``[B, dof]`` spread."""
    d = torch.cdist(key.to(torch.float64), table.key)
    near_d, near = d.topk(NEIGHBOURS, largest=False)
    w = (-(near_d / KERNEL_M) ** 2).exp() + 1e-9
    w = w / w.sum(-1, keepdim=True)
    posture = (w[..., None] * table.posture[near]).sum(1)
    wide = d.topk(SPREAD_NEIGHBOURS, largest=False)[1]
    spread = ((table.posture[wide].var(1) + table.overall_var) / 2).sqrt()
    return posture, spread


@lru_cache(maxsize=8)
def _asset(model: RobotModel) -> dict:
    return dict(np.load(model.reaches, allow_pickle=True))


@lru_cache(maxsize=8)
def reach_tables(model: RobotModel, device) -> dict[str, ReachTable]:
    """``{"left", "right"}``: each hand's table of people's recorded reaches in float64 on ``device``, cached per model."""
    z = _asset(model)
    as_tensor = lambda a: torch.tensor(a, dtype=torch.float64, device=device)
    return {s: ReachTable(*(as_tensor(z[f"{n}_{s}"]) for n in ("key", "posture", "overall_var", "fingers_in_tool")))
            for s in ("left", "right")}


@lru_cache(maxsize=8)
def standing_spread(model: RobotModel, device) -> Tensor:
    """``[dof]``: how far each joint moves from standing in people's reaches, in float64 on ``device``, cached per model."""
    return torch.tensor(_asset(model)["standing_spread"], dtype=torch.float64, device=device)
