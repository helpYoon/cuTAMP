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

from cutamp.optimization.objective.balance import (
    COM_INSIDE_MARGIN,
    fk_state, functional_region_planes, physical_support_centroid, plane_violations)
from cutamp.optimization.objective.plan_costs import side_lean
from cutamp.optimization.objective.posture_cost import posture_offset, standing_posture
from cutamp.robots.model import RobotModel, hip_height_percent
from cutamp.stepping.chart import rechart
from cutamp.stepping.stance import into_chart, stance_heading, stance_joint_limits
from cutamp.task_planning.comfort import in_stance

FINGER_SCALE, STANCE_SCALE, NEIGHBOURS, KERNEL_M, SPREAD_NEIGHBOURS = 0.25, 0.5, 8, 0.08, 32


class ReachTable(NamedTuple):
    key: Tensor  # [M, 8]
    posture: Tensor  # [M, dof], stance-relative
    overall_var: Tensor  # [dof], the variance of `posture` over its rows
    fingers_in_tool: Tensor  # [3], the fingers' unit direction in the hand's tool frame


class PostureReference(NamedTuple):
    """The posture people take for a hand pose on a stance, read against a posture charted at the stance's heading."""
    posture: Tensor  # [B, dof] float64, in the chart of the call's heading
    spread: Tensor  # [B, dof] float64, the base's x, y, pitch and roll along the stance's axes
    lean: Tensor  # [B], plan_costs.side_lean of `posture`
    com: Tensor  # [B, 2], world x and y of the mass-centre place


def stance_shape(stances: Tensor, arm: str) -> Tensor:
    """``[B, 2]``: the stagger (how far the reaching ``arm``'s sole is ahead of the other along the stance's heading,
    positive when it is ahead) and the width of ``stances`` ``[B, 2, 3]``."""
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


def standing_reference(model: RobotModel, stances: Tensor, *, heading) -> PostureReference:
    """The reference with no hand pose on ``stances`` ``[B, 2, 3]``: standing charted at ``heading``, people's spread
    about standing, no side lean, the mass centre over the support's centroid."""
    stances = stances.to(torch.float64)
    return PostureReference(standing_posture(model, stances, heading=heading),
                            standing_spread(model, stances.device).expand(len(stances), -1),
                            stances.new_zeros(len(stances)), physical_support_centroid(stances, model.sole_box))


@torch.no_grad()
def mass_centre_place(world, posture: Tensor, stances: Tensor, *, heading) -> Tensor:
    """``[B, 2]``: world x and y of the mass-centre place of ``posture`` ``[B, dof]`` charted at ``heading`` on
    ``stances`` ``[B, 2, 3]``, the posture's own mass centre drawn toward the support's centroid until every side of the
    functional region at its hip height clears it by the balance barrier's band (``COM_INSIDE_MARGIN``, 20 mm), which
    leaves an arm motion's ZMP its swing and the loss's barrier nothing to push against at the aim. Each side's clearance is linear along the way, so
    the place is where the last side short of the margin reaches it. The region is the one at ``posture``'s hip height,
    that is, the reference posture's; the IK and the checker judge the solved posture at its own hip height, so its
    margin can differ from the place's by about a millimetre."""
    model, soles = world.model, stances.to(torch.float64)
    fk = fk_state(world, posture.to(world.kinematics.device_cfg.dtype), heading=heading)
    own = fk.robot_com[..., :2].reshape(len(posture), 2).to(torch.float64)
    centre = physical_support_centroid(soles, model.sole_box)
    planes = functional_region_planes(soles, model.sole_box, hip_height_percent(model, posture))
    at_own, at_centre = (-plane_violations(*planes, p) for p in (own, centre))
    short = COM_INSIDE_MARGIN - at_own
    return own + torch.where(short > 0, short / (at_centre - at_own), 0.0).amax(-1, keepdim=True) * (centre - own)


@torch.no_grad()
def posture_reference(world, q: Tensor, world_from_ee: Tensor, arms, stances: Tensor, *, heading,
                      tables: dict[str, ReachTable] | None = None) -> PostureReference:
    """The reference of postures ``q`` ``[B, dof]`` charted at ``heading`` whose ``arms`` (one, or one per equal row
    block) reach ``world_from_ee`` ``[B, 4, 4]`` on ``stances`` ``[B, 2, 3]``, the idle arm as ``q`` holds it;
    :func:`standing_reference`'s row where the key or the stance is not finite."""
    from cutamp.optimization.ik.projection import _row_layout

    model, rows = world.model, len(q)
    arms = (arms,) if isinstance(arms, str) else tuple(arms)
    tables = reach_tables(model, q.device) if tables is None else tables
    reaching = _row_layout(model, arms, rows, q.shape[1], q.device, torch.bool)[0]
    chart = torch.as_tensor(heading, dtype=torch.float64, device=q.device).expand(rows)
    n = rows // len(arms)
    blocks = [(slice(i * n, (i + 1) * n), arm) for i, arm in enumerate(arms)]
    key = torch.cat([reach_key(world_from_ee[b], arm, stances[b], tables[arm].fingers_in_tool) for b, arm in blocks])
    ok = key.isfinite().all(-1) & stances.isfinite().flatten(1).all(-1)
    key = torch.where(ok[:, None], key, 0.0)  # a finite stand-in, so that the row's lookup and FK stay finite
    rel, spread = (torch.cat(x) for x in zip(*(look_up(tables[arm], key[b]) for b, arm in blocks)))
    posture = torch.where(reaching, from_stance(rel, stances, heading=chart), q.to(torch.float64))
    lower, upper = stance_joint_limits(stances, *world.joint_limits.to(stances), model=model, heading=chart)
    posture = posture.clamp(lower.to(posture), upper.to(posture))
    com = mass_centre_place(world, posture, stances, heading=chart)
    found = PostureReference(posture, spread, side_lean(posture, stances, model, heading=chart), com)
    standing = standing_reference(model, stances, heading=chart)
    return PostureReference(*(torch.where(ok.view(-1, *(1,) * (x.dim() - 1)), x, s) for x, s in zip(found, standing)))


def likeness_cost(q: Tensor, reference: PostureReference, model: RobotModel, arms) -> Tensor:
    """``[B]``: the sum over every joint but the idle arm's of ``q`` ``[B, dof]``'s squared offset from
    ``reference.posture`` in units of ``reference.spread``, ``arms`` as in :func:`posture_reference`. It is the cost of
    a posture charted at its stance's heading (``chart_heading(stances)``); in another chart the base's x, y, pitch and
    roll spreads sit on the wrong axes."""
    from cutamp.optimization.ik.projection import _row_layout

    arms = (arms,) if isinstance(arms, str) else tuple(arms)
    reaching = _row_layout(model, arms, len(q), q.shape[1], q.device, torch.bool)[0]
    return ((posture_offset(q, reference.posture, model) / reference.spread) ** 2 * reaching).sum(-1)
