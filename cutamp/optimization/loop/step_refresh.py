"""One refresh of a block of steps (paper §III-B b): the learned dynamics model and controller run on every particle's
commands, and the slope of the landings with respect to the commands, the landing Jacobian D (Eq. 6), is measured by
finite differences on perturbed rows of the same call. :class:`LocalLandingModel` is Eq. 7."""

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
from cutamp.stepping.step_bound import planner_step_bound, travel
from cutamp.stepping.step_set import rho

PERTURBATION = 1.0e-3  # m and rad: the distance over which the slope is measured


@dataclass
class BlockRefresh:
    prediction: LandingPrediction  # the n particles' own rows, with their traces
    relative: Tensor       # [n, s, 2, 3] the sole pair after each step (world x, y, yaw; the last one at the end of
                           # the settling hold) in the frame of `anchor`
    slope: Tensor          # [n, s, 2, 3, 3 * s] change of `relative` per unit of each command number
    commands: Tensor       # [n, s, 3] the commands it ran at (a detached copy)
    ticks_changed: Tensor  # [n, 3 * s] bool: perturbing that coordinate changed some step's tick count
    copies: LandingPrediction  # all (1 + 3 s) n rows of the rollout: the particles' own, then one set per perturbation
    copy_commands: Tensor      # [(1 + 3 s) n, s, 3] the commands each row of `copies` ran at


def _each(value, fn):
    """``fn`` on every tensor of ``value``, through dataclasses and tuples; strings and ``None`` pass through."""
    if torch.is_tensor(value):
        return fn(value)
    if is_dataclass(value):
        return type(value)(**{f.name: _each(getattr(value, f.name), fn) for f in fields(value)})
    if isinstance(value, tuple):
        return tuple(_each(v, fn) for v in value)
    return value


def _first(value, n):
    """``value`` cut to its first ``n`` rows (:func:`_each`)."""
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
    """Run a block's steps from ``start`` on every particle's commands, values only, and measure their slope.

    One call of ``predictor.rollout``, with its default settling hold, on ``1 + 3 s`` rows per particle: the commands as
    they are, then each command number plus PERTURBATION. ``anchor`` ``[n, 3]`` is the sole that stays planted in the
    block's first step. A landing jumps where a step's tick count changes, so where a perturbation changed one the slope
    entry is ``previous_slope``'s, or with none the slope of a landing exactly as commanded from the start's own feet.
    Every row of the call is kept in ``copies``, for the checks that read their own slope from the copies.

    Without ``perturb`` the call runs the particles' own rows only: the values, with ``previous_slope`` (required) kept
    as the slope and no tick count changed. For a refresh after which no command moves.
    """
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
    """The local landing model (Eq. 7): every block's landings between two refreshes, the relative pose at the
    refresh plus the slope times the commands' movement, placed on the sole that stays planted in the block's first
    step (the anchor frame A_g)."""
    orders: tuple[str, ...]          # per pick or place: the feet that step, in turns ("L", "RL" ...; "" for none)
    relative: list[Tensor | None]    # per block [n, s, 2, 3]
    slope: list[Tensor | None]       # per block [n, s, 2, 3, 3 * s]
    at: list[Tensor | None]          # per block [n, s, 3]

    def set(self, block: int, refresh: BlockRefresh) -> None:
        """Block ``block``'s landings as ``refresh`` measured them, written into the tensors this local landing model
        holds once it holds them: a recorded Adam step reads them at their addresses."""
        for kept, new in ((self.relative, refresh.relative), (self.slope, refresh.slope), (self.at, refresh.commands)):
            if kept[block] is None:
                kept[block] = new.clone()
            else:
                kept[block].copy_(new)

    def stances(self, incoming: Tensor, commands: list[Tensor | None]) -> tuple[list[Tensor | None], list[Tensor]]:
        """``(after_steps, final)``: ``after_steps[j]`` ``[n, s, 2, 3]`` is the world pair after each step of block
        ``j`` (``None`` where it takes no step); ``final[j]`` ``[n, 2, 3]`` is the pair pick or place ``j`` stands on.
        Differentiable in every block's commands and in ``incoming``."""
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


def command_rows(orders, incoming: Tensor, commands: list[Tensor | None], after_steps: list[Tensor | None],
                 model) -> dict[str, Tensor]:
    """The commands' cost rows for ``model``'s robot: per block ``j`` and step ``k`` (1-based) ``block{j}_step{k}_``
    ``min_travel``, ``max_travel``, ``command_bound`` and ``achieved_bound``. Each is the positive part of the row of
    the same name in :func:`cutamp.optimization.loop.plan_optimization.landing_constraint_rows`, so 0 where the
    requirement is met; the landed pairs come from ``after_steps``, a step's reference from the intended pair on the
    pair before it."""
    rows, before = {}, incoming
    for j, order in enumerate(orders):
        if not order:
            continue
        u, landed = commands[j], after_steps[j]
        bounds, (lo, hi), r = planner_step_bound(model, u.device, u.dtype), model.step.travel, rho(model)
        for k, foot in enumerate(order):
            name, side = f"block{j}_step{k + 1}_", "LR".index(foot)
            c = u[:, k]
            foot_left = torch.full((len(c),), side == 0, device=c.device)
            t = travel(rel_pose(before[:, 1 - side], before[:, side]), c, r)
            achieved = landed[:, k]
            rows[name + "min_travel"] = (lo - t) / UNIT_M
            rows[name + "max_travel"] = (t - hi) / UNIT_M
            rows[name + "command_bound"] = bounds.g(c, foot_left) / UNIT_M
            rows[name + "achieved_bound"] = bounds.g(rel_pose(achieved[:, 1 - side], achieved[:, side]), foot_left) / UNIT_M
            before = achieved
    return {key: value.clamp_min(0) for key, value in rows.items()}
