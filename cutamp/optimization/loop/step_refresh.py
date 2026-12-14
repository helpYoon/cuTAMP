"""A block of steps refreshed on the learned dynamics model, with its landings' slope in the commands."""

from dataclasses import dataclass, fields, is_dataclass


import torch
from torch import Tensor

from cutamp.stepping.landing_predictor import (
    LandingPrediction,
    LandingState,
    intended_pair,
    _wrap,
    prediction_precision,
)
from cutamp.stepping.stance import UNIT_M, abs_pose, rel_pose
from cutamp.stepping.step_bound import planner_step_bound, step_excess

PERTURBATION = 1.0e-3  # m and rad: the distance over which the slope is measured


@dataclass
class BlockRefresh:
    prediction: LandingPrediction  # the n particles' own rows, with their traces
    relative: Tensor       # [n, s, 2, 3] the sole pair after each step in the frame of `anchor`
    slope: Tensor          # [n, s, 2, 3, 3 * s] change of `relative` per unit of each command number
    commands: Tensor       # [n, s, 3] a detached copy of the commands it ran at
    ticks_changed: Tensor  # [n, 3 * s] bool: perturbing that coordinate changed some step's tick count
    copies: LandingPrediction  # all (1 + 3 s) n rows of the rollout: the particles' own, then one set per perturbation
    copy_commands: Tensor      # [(1 + 3 s) n, s, 3] the commands each row of `copies` ran at


def _each(value, fn):
    """``value`` with ``fn`` applied to every tensor inside it, through dataclasses and tuples."""
    if torch.is_tensor(value):
        return fn(value)
    if is_dataclass(value):
        return type(value)(**{f.name: _each(getattr(value, f.name), fn) for f in fields(value)})
    if isinstance(value, tuple):
        return tuple(_each(v, fn) for v in value)
    return value


def _first(value, n):
    """``value`` cut to its first ``n`` rows."""
    return _each(value, lambda x: x[:n].clone())


def _relative(anchor, pairs):
    """``[B, s, 2, 3]`` sole pairs in the frame of the ``[B, 3]`` sole ``anchor``."""
    return rel_pose(anchor[:, None, None].expand_as(pairs).reshape(-1, 3), pairs.reshape(-1, 3)).reshape(pairs.shape)


def _slope(relative, rows):
    """``[n, s, 2, 3, rows - 1]`` from ``[rows * n, s, 2, 3]``: each perturbed set's change from the first set, its yaw
    wrapped, per PERTURBATION."""
    r = relative.reshape(rows, -1, *relative.shape[1:])
    d = r[1:] - r[:1]
    d[..., 2] = _wrap(d[..., 2])
    return (d / PERTURBATION).movedim(0, -1)


def refresh_block(predictor, start: LandingState, order: str, commands: Tensor, anchor: Tensor,
                  previous_slope: Tensor | None = None, *, perturb: bool = True) -> BlockRefresh:
    """Run a block's steps from ``start`` on every particle's commands and, with ``perturb``, measure the landings'
    slope by finite differences."""
    with torch.no_grad(), prediction_precision():
        u = commands.detach().clone()
        n, s = u.shape[:2]
        k = 3 * s
        if not perturb and previous_slope is None:
            raise ValueError("a refresh without perturbations measures no slope: it needs the previous one")
        rows = 1 + k if perturb else 1
        offsets = torch.cat((u.new_zeros(1, k), PERTURBATION * torch.eye(k, dtype=u.dtype, device=u.device)))[:rows]
        big_u = (u.reshape(1, n, k) + offsets[:, None]).reshape(rows * n, s, 3)
        big = LandingState(
            tuple(t.repeat(rows, *([1] * (t.ndim - 1))) for t in start.tensors),
            start.dynamics.repeat(rows, 1),
            start.history_source,
        )
        out = predictor.rollout(big, order, big_u)
        big_anchor = anchor.repeat(rows, 1)
        landed = torch.stack([step.achieved for step in out.steps], 1)
        relative = _relative(big_anchor, landed)
        if not perturb:
            same_ticks = torch.zeros(n, k, dtype=torch.bool, device=u.device)
            return BlockRefresh(out, relative.clone(), previous_slope, u, same_ticks, out, big_u)
        slope = _slope(relative, rows)
        clocks = torch.stack([step.clock for step in out.steps], -1).reshape(rows, n, s)
        ticks_changed = (clocks[1:] != clocks[:1]).any(-1).T
        fallback = previous_slope
        if fallback is None:
            pair, pairs = predictor.model.feet(start.tensors[:6])[0].repeat(rows, 1, 1), []
            for j, foot in enumerate(order):
                pair = intended_pair(pair, "LR".index(foot), big_u[:, j])
                pairs.append(pair)
            fallback = _slope(_relative(big_anchor, torch.stack(pairs, 1)), rows)
        slope = torch.where(ticks_changed[:, None, None, None], fallback, slope)
    return BlockRefresh(_first(out, n), relative[:n].clone(), slope, u, ticks_changed, out, big_u)


@dataclass
class LocalLandingModel:
    """Each block's landings between refreshes: the refreshed relative pose plus the slope times the commands' change,
    placed on the block's anchor sole."""
    orders: tuple[str, ...]          # per pick or place, the feet that step in turn, "" for none
    relative: list[Tensor | None]    # per block [n, s, 2, 3]
    slope: list[Tensor | None]       # per block [n, s, 2, 3, 3 * s]
    at: list[Tensor | None]          # per block [n, s, 3]

    def set(self, block: int, refresh: BlockRefresh) -> None:
        """Write ``refresh``'s landings for ``block``, in place once its tensors exist."""
        for kept, new in ((self.relative, refresh.relative), (self.slope, refresh.slope), (self.at, refresh.commands)):
            if kept[block] is None:
                kept[block] = new.clone()
            else:
                kept[block].copy_(new)

    def stances(self, incoming: Tensor, commands: list[Tensor | None]) -> tuple[list[Tensor | None], list[Tensor]]:
        """``(after_steps, final)``: the world pair after each step of every block, and the pair each pick or place
        stands on."""
        after, final, before = [], [], incoming
        for j, order in enumerate(self.orders):
            if not order:
                after.append(None)
                final.append(before)
                continue
            n, s = commands[j].shape[:2]
            moved = (commands[j] - self.at[j]).reshape(n, 3 * s)
            relative = self.relative[j] + torch.einsum("nsabk,nk->nsab", self.slope[j], moved)
            anchor = before[:, 1 - "LR".index(order[0])]
            world = abs_pose(anchor[:, None, None].expand_as(relative).reshape(-1, 3), relative.reshape(-1, 3))
            after.append(world.reshape(relative.shape))
            final.append(after[-1][:, -1])
            before = final[-1]
        return after, final


def step_rows(model, before: Tensor, c: Tensor, side: int, achieved: Tensor) -> dict[str, Tensor]:
    """One step's legality rows, each its excess over its threshold per ``UNIT_M``."""
    short, past, bound = step_excess(model, before, c, side)
    foot_left = torch.full((len(c),), side == 0, device=c.device)
    landed = planner_step_bound(model, c.device, c.dtype).g(rel_pose(achieved[:, 1 - side], achieved[:, side]),
                                                            foot_left)
    return {"min_travel": short / UNIT_M, "max_travel": past / UNIT_M, "command_bound": bound / UNIT_M,
            "achieved_bound": landed / UNIT_M}


def command_rows(orders, incoming: Tensor, commands: list[Tensor | None], after_steps: list[Tensor | None],
                 model) -> dict[str, Tensor]:
    """The commands' cost rows ``block{j}_step{k}_*``: the positive part of each step's :func:`step_rows`."""
    rows, before = {}, incoming
    for j, order in enumerate(orders):
        if not order:
            continue
        u, landed = commands[j], after_steps[j]
        for k, foot in enumerate(order):
            achieved = landed[:, k]
            for key, value in step_rows(model, before, u[:, k], "LR".index(foot), achieved).items():
                rows[f"block{j}_step{k + 1}_{key}"] = value
            before = achieved
    return {key: value.clamp_min(0) for key, value in rows.items()}
