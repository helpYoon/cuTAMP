"""Stance sets and the starting step commands of a plan's candidates. A stance set holds the sole pairs a plan's
steps could have produced, each with the path of commands that gave it: legal landings drawn uniformly over the
controller's trained range of commands, by the run's seed and the step's number alone (:func:`stepped`). The plan
search builds the sets node by node; the sampler rebuilds the chosen plan's sets gap by gap from the same start, in
the same scenes and with the same tests (:func:`plan_stances`), so it ends on the search's own set, and gives each
candidate one of its surviving paths that passes the candidate's own test, from the candidate's own feet and in its
own scene (:func:`draw_step_paths`)."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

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
    """The refresh's foot scene (:func:`cutamp.stepping.step_validation.validate_step_geometry`) without its carried
    objects, the scene the stance sets' landings keep clear of, in the plan search and in the sampler, and the one each
    candidate's starting path is tested in: boxes ``[n, b, 4, 4]`` and half extents ``[b, 3]``, float64 on the CPU,
    of ``world.movables + world.statics`` except the objects ``held`` (arm -> (name, grasp)) carries, each posed by
    ``poses`` (name -> ``[n, 4, 4]``) or else ``world.get_object_pose`` and boxed by :func:`object_box`. The refresh
    also tests the object in the hand; the search and the draw cannot, as the hand's pose is not known there.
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
    """The plan's stance sets kept no path to start the candidates on."""


# The draws a step makes, of which its set keeps the legal ones: the size of the sampler's old round, 128
# candidates times 64 paths, which is where the number came from.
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


_MIRROR = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)  # a left-swing command times this is the right swing


def _legal_step(pair: Tensor, side: int, c: Tensor) -> tuple[Tensor, Tensor]:
    """``(legal [m], landed [m, 2, 3])`` for the left-swing commands ``c`` ``[m, 3]`` swinging sole ``side`` (0 left,
    1 right) of the pairs ``pair`` ``[m, 2, 3]``, float64 on the CPU: a step is legal inside the step bound on its
    left-swing command (``g <= 0``, which holds ``sole_gap >= STEP_SOLE_GAP``, a term of the trained box) and with
    its travel inside ``STEP_TRAVEL``; ``landed`` is each pair with the swung sole where its command puts it. The one
    test of a single step, for the sets (:func:`stepped`) and for each candidate's path (:func:`draw_step_paths`)."""
    command = c * _MIRROR if side else c
    moved = travel(rel_pose(pair[:, 1 - side], pair[:, side]), command)
    bound = planner_step_bound(torch.device("cpu"), torch.float64)
    ok = (bound.g(c, torch.ones(len(c), dtype=torch.bool)) <= 0) & (moved >= STEP_TRAVEL[0]) & (moved <= STEP_TRAVEL[1])
    return ok, intended_pair(pair, side, command)


def stepped(stances: StanceSet, foot: str, seed: int, index: int, scene, foot_half: Tensor) -> StanceSet:
    """The set after step number ``index`` swings ``foot`` (``"L"`` or ``"R"``): each draw of :func:`step_draws` takes
    the pair its number picks and is kept where the step is legal (:func:`_legal_step`) and the landed sole is clear
    of ``scene`` (``(boxes [1, b, 4, 4], halves [b, 3])`` or ``None``). A kept draw's pair is the picked pair with the
    swung sole landed, its path the picked path plus the command."""
    if not len(stances):
        return StanceSet(stances.pairs, torch.empty(0, stances.paths.shape[1] + 1, 3, dtype=torch.float64))
    c, picks = step_draws(seed, index)
    side = "LR".index(foot)
    pick = (picks * len(stances)).long()
    ok, landed = _legal_step(stances.pairs[pick], side, c)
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


def plan_stances(start: Tensor, orders, keep: list, shared: list, foot_half: Tensor, seed: int) -> StanceSet:
    """The set a plan's steps end on, from the sole pairs ``start`` (``[2, 3]`` or ``[k, 2, 3]``), built gap by gap as
    the plan search builds it node by node (:class:`cutamp.task_planning.step_task.StepTask`). For each gap ``j``:
    when it has steps and a step came earlier in the plan, the pairs entering it are kept clear of its scene
    ``shared[j]`` (:func:`entering`); then one :func:`stepped` per foot of ``orders[j]``, numbered from 0 over the
    whole plan, in ``shared[j]``; then the pairs ``keep[j]`` holds for, the test of the gap's pick or place (a callable
    on numpy pairs ``[m, 2, 3]`` returning bool ``[m]``, or ``None`` to keep all)."""
    stances, index = StanceSet.start(start), 0
    for order, test, scene in zip(orders, keep, shared):
        if order and index:
            stances = entering(stances, scene, foot_half)
        for foot in order:
            stances = stepped(stances, foot, seed, index, scene, foot_half)
            index += 1
        if test is not None and len(stances):
            stances = stances.keep(test(stances.pairs.numpy()))
    return stances


def path_stances(paths: Tensor, orders, soles: Tensor) -> list[Tensor]:
    """The pair ``[m, 2, 3]`` each left-swing path of ``paths`` ``[m, s, 3]`` stands on at the end of each gap of
    ``orders``, replayed from the standing soles ``soles`` ``[2, 3]`` (x, y, yaw) by :func:`_legal_step`, the draw's
    own step; a gap before the first step ends on the standing soles. Float64 on the CPU. The paths are a stance set's,
    each legal from the standing soles, so legality is not tested again. The grasp choice costs a pick after steps on
    these pairs (:mod:`cutamp.sampling.grasp_choice`)."""
    pair = soles.detach().to("cpu", torch.float64).expand(len(paths), 2, 3)
    paths, ends, i = paths.detach().to("cpu", torch.float64), [], 0
    for order in orders:
        for foot in order:
            pair = _legal_step(pair, "LR".index(foot), paths[:, i])[1]
            i += 1
        ends.append(pair)
    return ends


def draw_step_paths(orders, incoming: Tensor, reach: list, scenes: list, foot_half: Tensor, pool: Tensor,
                    deadline: float | None = None) -> tuple[list[Tensor | None], dict]:
    """Each candidate's starting step commands, a path of ``pool`` ``[k, s, 3]``: the surviving left-swing paths of
    the plan's stance sets (:func:`plan_stances`), of which the first ``n`` are in use for ``n`` candidates. Candidate
    ``i`` takes the first of them, counted from its turn ``i`` mod their number, that passes its own test from its own
    feet ``incoming[i]``: every step legal, each gap's end pair reaching by ``reach`` and the feet clear of the
    candidate's ``scenes`` (which hold the objects it has placed). The sets were built from the standing soles, and a
    candidate's feet are where the controller's hold leaves them, so a path at the edge of legal or of reach can fail
    there. A candidate that passes none takes the path at its turn.

    Returns ``(commands, info)``: per gap, the commands ``[n, len(order), 3]`` float32 on ``incoming``'s device
    (``None`` for a gap without steps), and ``{"paths": k, "own": the candidates whose path passes their own test,
    "turn_kept": the candidates whose path is the one at their turn}``: those that pass their turn's path, and those
    that pass none. An empty pool raises :class:`NoStartingPath`, and a ``deadline`` already passed raises
    ``TimeoutError``."""
    if not len(pool):
        raise NoStartingPath("the plan's stance sets kept no path")
    check_deadline(deadline, "the step-command draw reached the planner deadline")
    cpu, f64 = torch.device("cpu"), torch.float64
    start = incoming.detach().to(cpu, f64)
    n = len(start)
    use = pool[:n].to(cpu, f64)
    m = len(use)

    def passes(rows: Tensor, paths: Tensor) -> Tensor:
        """``[m]`` bool: the path test of left-swing ``paths`` ``[m, s, 3]`` from the feet of candidates ``rows``."""
        pair, ok, heads, landed, ends, i = start[rows], torch.ones(len(rows), dtype=torch.bool), [], [], [], 0
        for order in orders:
            heads.append(pair if i else None)  # a gap's incoming pair is tested only after the first gap with steps
            soles = []
            for foot in order:
                side = "LR".index(foot)
                legal, pair = _legal_step(pair, side, paths[:, i])
                ok &= legal
                soles.append(pair[:, side])
                i += 1
            landed.append(torch.stack(soles, 1) if soles else None)
            ends.append(pair)
        for j, test in enumerate(reach):
            if test is not None and ok.any():
                idx = ok.nonzero().squeeze(1)
                ok[idx] = torch.as_tensor(test(ends[j][idx].numpy()), dtype=torch.bool)
        for j, scene in enumerate(scenes):
            if landed[j] is not None and scene is not None and ok.any():
                idx = ok.nonzero().squeeze(1)
                feet = landed[j][idx] if heads[j] is None else torch.cat((heads[j][idx], landed[j][idx]), 1)
                ok[idx] = feet_clear(feet, scene[0][rows[idx]], scene[1], foot_half)
        return ok

    turn = torch.arange(n) % m
    path = use[turn]
    own = passes(torch.arange(n), path)  # each candidate's own turn first
    lacking, moved = (~own).nonzero().squeeze(1), 0
    if len(lacking) and m > 1:  # then the rest of the pool, for those it failed: each from its turn on
        queue = (turn[lacking, None] + torch.arange(1, m)) % m  # [L, m - 1] paths in use, search order
        hit = passes(lacking.repeat_interleave(m - 1), use[queue.reshape(-1)]).view(len(lacking), m - 1)
        found = hit.any(1)
        path[lacking[found]] = use[queue[found].gather(1, hit[found].int().argmax(1, keepdim=True)).squeeze(1)]
        own[lacking[found]] = True
        moved = int(found.sum())

    out, i = [], 0
    for order in orders:
        if not order:
            out.append(None)
            continue
        u = path[:, i:i + len(order)].clone()
        for k, foot in enumerate(order):
            if foot == "R":
                u[:, k] *= _MIRROR
        out.append(u.to(incoming.device, torch.float32))
        i += len(order)
    return out, {"paths": len(pool), "own": int(own.sum()), "turn_kept": n - moved}
