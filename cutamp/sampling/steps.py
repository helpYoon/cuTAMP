"""The starting step commands of a plan's candidates: whole paths drawn uniformly over the controller's trained
range of commands, kept where the path is legal, clear of the scene and, by the reach map, reaches its target."""


import torch
from torch import Tensor

from cutamp.landing_predictor import intended_pair
from cutamp.stance import STEP_TRAVEL, STEP_X_MAX, STEP_Y_RANGE, STEP_YAW_RANGE, rel_pose
from cutamp.step_bound import planner_step_bound, travel
from cutamp.utils.common import check_deadline
from cutamp.step_validation import obb_gap, object_box


def feet_clear(feet: Tensor, boxes: Tensor, halves: Tensor, foot_half: Tensor) -> Tensor:
    """``[m]`` bool: no foot of ``feet`` ``[m, k, 3]`` (planar sole poses x, y, yaw) overlaps a box of ``boxes``
    ``[m, b, 4, 4]`` (world from box, half extents ``halves`` ``[b, 3]``) by more than 1e-6 m; boxes whose top is at
    most 1e-6 m are ignored. The refresh's own rule (:func:`cutamp.step_validation._step_geometry`): the foot box of
    half extents ``foot_half`` ``[3]`` lifted to stand on the floor, the same :func:`obb_gap`, skip and tolerance, one
    box at a time as it takes one object at a time."""
    cos, sin = feet[..., 2].cos(), feet[..., 2].sin()
    foot = torch.zeros(*feet.shape[:-1], 4, 4, dtype=feet.dtype, device=feet.device)
    foot[..., 0, 0], foot[..., 0, 1], foot[..., 1, 0], foot[..., 1, 1] = cos, -sin, sin, cos
    foot[..., 2, 2] = foot[..., 3, 3] = 1.0
    foot[..., :2, 3] = feet[..., :2]
    foot[..., 2, 3] = foot_half[2]
    clear = torch.ones(feet.shape[0], dtype=torch.bool, device=feet.device)
    for i in range(boxes.shape[1]):
        box, oh = boxes[:, i], halves[i]
        top = box[..., 2, 3] + (box[..., 2, :3].abs() * oh).sum(-1)
        overlap = -obb_gap(foot, foot_half, box[:, None], oh)
        clear &= (torch.where(top[:, None] <= 1e-6, 0.0, overlap).clamp_min(0) <= 1e-6).all(-1)
    return clear


def foot_scene(world, poses: dict, held: dict, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The refresh's foot scene (:func:`cutamp.step_validation._step_geometry`) without its carried objects, the scene
    the starting draw keeps the feet clear of: boxes ``[n, b, 4, 4]`` and half extents ``[b, 3]``, float64 on the CPU,
    of ``world.movables + world.statics`` except the objects ``held`` (arm -> (name, grasp)) carries, each posed by
    ``poses`` (name -> ``[n, 4, 4]``) or else ``world.get_object_pose`` and boxed by :func:`object_box`. The refresh
    also tests the object in the hand; the draw cannot, as the hand's pose is not known there."""
    carried = {name for name, _ in held.values()}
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
