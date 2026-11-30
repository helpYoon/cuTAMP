"""The starting step commands of a plan's candidates: whole paths drawn uniformly over the controller's trained
range of commands, kept where the path is legal, clear of the scene and, by the reach map, reaches its target."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from cutamp.sampling import steps
from cutamp.stepping.landing_predictor import intended_pair
from cutamp.stepping.stance import STEP_TRAVEL, STEP_X_MAX, STEP_Y_RANGE, STEP_YAW_RANGE, rel_pose
from cutamp.stepping.step_bound import planner_step_bound, travel
from cutamp.utils.common import action_4dof_to_mat4x4, check_deadline
from cutamp.stepping.step_validation import obb_gap, object_box


def feet_clear(feet: Tensor, boxes: Tensor, halves: Tensor, foot_half: Tensor) -> Tensor:
    """``[m]`` bool: no foot of ``feet`` ``[m, k, 3]`` (planar sole poses x, y, yaw) overlaps a box of ``boxes``
    ``[m, b, 4, 4]`` (world from box, half extents ``halves`` ``[b, 3]``) by more than 1e-6 m; boxes whose top is at
    most 1e-6 m are ignored. The refresh's own rule (:func:`cutamp.stepping.step_validation.validate_step_geometry`): the foot
    box of half extents ``foot_half`` ``[3]`` lifted to stand on the floor, the same :func:`obb_gap`, skip and
    tolerance, one box at a time as it takes one object at a time."""
    foot = action_4dof_to_mat4x4(torch.cat((feet[..., :2], foot_half[2].to(feet).expand(*feet.shape[:-1], 1),
                                            feet[..., 2:3]), -1))
    clear = torch.ones(feet.shape[0], dtype=torch.bool, device=feet.device)
    for i in range(boxes.shape[1]):
        box, oh = boxes[:, i], halves[i]
        top = box[..., 2, 3] + (box[..., 2, :3].abs() * oh).sum(-1)
        overlap = -obb_gap(foot, foot_half, box[:, None], oh)
        clear &= (torch.where(top[:, None] <= 1e-6, 0.0, overlap).clamp_min(0) <= 1e-6).all(-1)
    return clear


def foot_scene(world, poses: dict, held: dict, n: int, skip=()) -> tuple[torch.Tensor, torch.Tensor]:
    """The refresh's foot scene (:func:`cutamp.stepping.step_validation.validate_step_geometry`) without its carried objects,
    the scene the starting draw keeps the feet clear of: boxes ``[n, b, 4, 4]`` and half extents ``[b, 3]``, float64 on the CPU,
    of ``world.movables + world.statics`` except the objects ``held`` (arm -> (name, grasp)) carries, each posed by
    ``poses`` (name -> ``[n, 4, 4]``) or else ``world.get_object_pose`` and boxed by :func:`object_box`. The refresh
    also tests the object in the hand; the draw cannot, as the hand's pose is not known there.
    Objects named in ``skip`` are left out too."""
    carried = {name for name, _ in held.values()} | set(skip)
    boxes, halves = [], []
    for obj in world.movables + world.statics:
        if obj.name in carried:
            continue
        pose = poses[obj.name] if obj.name in poses else world.get_object_pose(obj)
        box, half = object_box(obj, pose.detach().to("cpu", torch.float64).reshape(-1, 4, 4).expand(n, -1, -1))
        boxes.append(box)
        halves.append(half)
    if not boxes:
        return torch.empty(n, 0, 4, 4, dtype=torch.float64), torch.empty(0, 3, dtype=torch.float64)
    return torch.stack(boxes, 1), torch.stack(halves)


class NoStartingPath(ValueError):
    """No particle found a legal, feet-clear path."""


PATH_CANDIDATES = 64  # whole paths each particle without a path draws per round


def draw_step_paths(orders, incoming: Tensor, reach: list, scenes: list, foot_half: Tensor,
                    deadline: float | None = None) -> tuple[list[Tensor | None], dict]:
    """Each particle's starting step commands: whole paths drawn uniformly over the trained range, in rounds, keeping
    the first that is legal, reaches (``reach``) and keeps the feet clear (``scenes``). Returns ``(commands, info)``."""
    cpu, f64 = torch.device("cpu"), torch.float64
    start = incoming.detach().to(cpu, f64)
    n = len(start)
    s = sum(len(order) for order in orders)
    bound = planner_step_bound(cpu, f64)
    mirror = torch.tensor([1.0, -1.0, -1.0], dtype=f64)
    lo = torch.tensor([-STEP_X_MAX, STEP_Y_RANGE[0], STEP_YAW_RANGE[0]], dtype=f64)
    hi = torch.tensor([STEP_X_MAX, STEP_Y_RANGE[1], STEP_YAW_RANGE[1]], dtype=f64)

    def passes(rows: Tensor, paths: Tensor, with_reach: bool) -> Tensor:
        """``[m]`` bool: the path test of left-swing ``paths`` ``[m, s, 3]`` from the feet of particles ``rows``."""
        pair, left = start[rows], torch.ones(len(rows), dtype=torch.bool)
        ok, heads, landed, ends, i = left.clone(), [], [], [], 0
        for order in orders:
            heads.append(pair if i else None)  # a gap's incoming pair is tested only after the first gap with steps
            soles = []
            for foot in order:
                side, c = "LR".index(foot), paths[:, i]
                command = c if side == 0 else c * mirror
                was = rel_pose(pair[:, 1 - side], pair[:, side])
                moved = travel(was, command)
                # g <= 0 holds sole_gap >= STEP_SOLE_GAP (a term of trained_box)
                ok &= (bound.g(c, left) <= 0) & (moved >= STEP_TRAVEL[0]) & (moved <= STEP_TRAVEL[1])
                pair = intended_pair(pair, side, command)
                soles.append(pair[:, side])
                i += 1
            landed.append(torch.stack(soles, 1) if soles else None)
            ends.append(pair)
        for j, test in enumerate(reach):
            if with_reach and test is not None and ok.any():
                idx = ok.nonzero().squeeze(1)
                ok[idx] = torch.as_tensor(test(ends[j][idx].numpy()), dtype=torch.bool)
        for j, scene in enumerate(scenes):
            if landed[j] is not None and scene is not None and ok.any():
                idx = ok.nonzero().squeeze(1)
                feet = landed[j][idx] if heads[j] is None else torch.cat((heads[j][idx], landed[j][idx]), 1)
                ok[idx] = feet_clear(feet, scene[0][rows[idx]], scene[1], foot_half)
        return ok

    path, own = torch.empty(n, s, 3, dtype=f64), torch.zeros(n, dtype=torch.bool)

    def keep(todo: Tensor, paths: Tensor, with_reach: bool) -> int:
        """Give each particle of ``todo`` its first passing path of ``paths`` ``[len(todo) * PATH_CANDIDATES, s, 3]``;
        how many kept one."""
        hit = passes(todo.repeat_interleave(PATH_CANDIDATES), paths, with_reach).view(len(todo), PATH_CANDIDATES)
        found = hit.any(1)
        path[todo[found]] = paths.view(len(todo), PATH_CANDIDATES, s, 3)[found, hit[found].int().argmax(1)]
        own[todo[found]] = True
        return int(found.sum())

    def candidates(m: int) -> Tensor:
        r = torch.rand(m * PATH_CANDIDATES, s, 3, device=incoming.device, dtype=f64).cpu()
        return lo + r * (hi - lo)

    rounds = 0

    def fill(with_reach: bool) -> None:
        """Rounds of new candidates for the particles without a path, until each has one or a round keeps none (each
        round that goes on kept a path, so at most n rounds)."""
        nonlocal rounds
        kept = True
        while kept and not own.all():
            if rounds:
                check_deadline(deadline, "the step-command draw reached the planner deadline")
            todo = (~own).nonzero().squeeze(1)
            rounds, kept = rounds + 1, keep(todo, candidates(len(todo)), with_reach)

    fill(True)
    reached = bool(own.any())
    if not reached:  # nothing reaches: paths that pass without the reach test
        fill(False)
        if not own.any():
            raise NoStartingPath(f"none of {n} particles found a legal, feet-clear path")
    mine = int(own.sum())
    lacking = (~own).nonzero().squeeze(1)
    if len(lacking):  # the kept paths in turn: each takes the first from its turn on that passes its own test
        kept = path[own]
        queue = (torch.arange(len(lacking))[:, None] + torch.arange(mine)) % mine  # [L, mine] kept rows, search order
        hit = passes(lacking.repeat_interleave(mine), kept.repeat(len(lacking), 1, 1), reached).view(len(lacking), mine)
        first = hit.gather(1, queue).int().argmax(1, keepdim=True)  # 0 where none passes: the plain turn
        path[lacking] = kept[queue.gather(1, first).squeeze(1)]

    out, i = [], 0
    for order in orders:
        if not order:
            out.append(None)
            continue
        u = path[:, i:i + len(order)].clone()
        for k, foot in enumerate(order):
            if foot == "R":
                u[:, k] *= mirror
        out.append(u.to(incoming.device, torch.float32))
        i += len(order)
    return out, {"rounds": rounds, "own": mine, "reached": reached}


# Step candidates drawn per step: the round the draw made before the sets, 128 candidates times 64 paths.
STANCE_DRAWS = 8192


@dataclass(frozen=True)
class StanceSet:
    """The sole pairs a plan's steps so far could have produced: ``pairs`` ``[k, 2, 3]`` (left, right sole poses x, y,
    yaw) and, for each, the ``paths`` ``[k, s, 3]`` of step commands that gave it, in the left-swing convention. Both
    are float64 on the CPU."""

    pairs: Tensor
    paths: Tensor

    @classmethod
    def start(cls, pairs: Tensor) -> "StanceSet":
        """The set of the given pairs (``[2, 3]`` or ``[k, 2, 3]``, any dtype or device) before any step."""
        pairs = pairs.detach().to("cpu", torch.float64).reshape(-1, 2, 3)
        return cls(pairs, torch.empty(len(pairs), 0, 3, dtype=torch.float64))

    def __len__(self) -> int:
        return len(self.pairs)

    def keep(self, mask) -> "StanceSet":
        """The pairs where the bool ``[k]`` ``mask`` (tensor or numpy array) holds, with their paths."""
        mask = torch.as_tensor(mask, dtype=torch.bool)
        return StanceSet(self.pairs[mask], self.paths[mask])


def step_draws(seed: int, index: int) -> tuple[Tensor, Tensor]:
    """The numbers of step number ``index`` of the run seeded ``seed``, a function of the two alone: left-swing
    commands ``[STANCE_DRAWS, 3]`` uniform over the controller's trained box, and ``[STANCE_DRAWS]`` numbers uniform in
    [0, 1) that choose each draw's pair. Float64 on the CPU, from a generator of their own, never torch's global one."""
    g = torch.Generator().manual_seed(int(np.random.SeedSequence([seed, index]).generate_state(1, np.uint64)[0]))
    lo = torch.tensor([-STEP_X_MAX, STEP_Y_RANGE[0], STEP_YAW_RANGE[0]], dtype=torch.float64)
    hi = torch.tensor([STEP_X_MAX, STEP_Y_RANGE[1], STEP_YAW_RANGE[1]], dtype=torch.float64)
    commands = lo + torch.rand(STANCE_DRAWS, 3, generator=g, dtype=torch.float64) * (hi - lo)
    return commands, torch.rand(STANCE_DRAWS, generator=g, dtype=torch.float64)


def stepped(stances: StanceSet, foot: str, seed: int, index: int, scene, foot_half: Tensor) -> StanceSet:
    """The set after step number ``index`` swings ``foot`` (``"L"`` or ``"R"``): each draw of :func:`step_draws` takes
    the pair its number picks and is kept where the step is legal (the step bound and the travel range, as in
    :func:`draw_step_paths`) and the landed sole is clear of ``scene`` (``(boxes [1, b, 4, 4], halves [b, 3])`` or
    ``None``). A kept draw's pair is the picked pair with the swung sole landed, its path the picked path plus the
    command."""
    if not len(stances):
        return StanceSet(stances.pairs, torch.empty(0, stances.paths.shape[1] + 1, 3, dtype=torch.float64))
    c, picks = steps.step_draws(seed, index)
    side = "LR".index(foot)
    pick = (picks * len(stances)).long()
    pair = stances.pairs[pick]
    command = c * torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64) if side else c
    moved = travel(rel_pose(pair[:, 1 - side], pair[:, side]), command)
    bound = planner_step_bound(torch.device("cpu"), torch.float64)
    ok = (bound.g(c, torch.ones(len(c), dtype=torch.bool)) <= 0) & (moved >= STEP_TRAVEL[0]) & (moved <= STEP_TRAVEL[1])
    landed = intended_pair(pair, side, command)
    if scene is not None and ok.any():
        idx = ok.nonzero().squeeze(1)
        ok[idx] = feet_clear(landed[idx, side:side + 1], scene[0].expand(len(idx), -1, -1, -1), scene[1], foot_half)
    return StanceSet(landed[ok], torch.cat((stances.paths[pick[ok]], c[ok][:, None]), 1))


def entering(stances: StanceSet, scene, foot_half: Tensor) -> StanceSet:
    """The pairs of ``stances`` with both soles clear of ``scene``, the test a pair passes to enter a gap whose objects
    stand there; every pair when ``scene`` is ``None``."""
    if scene is None or not len(stances):
        return stances
    boxes = scene[0].expand(len(stances), -1, -1, -1)
    return stances.keep(feet_clear(stances.pairs, boxes, scene[1], foot_half))
