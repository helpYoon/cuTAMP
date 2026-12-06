"""Candidate stances and the particles' starting step commands (paper §III-A). A set of candidate stances holds the
sole pairs a plan's steps could have produced, each with the path of commands that gave it: legal landings drawn
uniformly over the robot's step range, by the run's seed and the step's number alone (:func:`stepped`). The plan search
builds them node by node; the sampler rebuilds the chosen plan's candidate stances block by block from the same start,
in the same scenes and with the same tests (:func:`plan_stances`), so it ends on the search's own set, and gives each
particle one of its surviving paths that passes the particle's own test, from the particle's own feet and in its own
scene (:func:`draw_step_paths`)."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from cutamp.stepping.landing_predictor import intended_pair
from cutamp.stepping.stance import rel_pose
from cutamp.stepping.step_bound import planner_step_bound, travel
from cutamp.stepping.step_region import inside, load_step_region
from cutamp.stepping.step_set import rho
from cutamp.utils.common import action_4dof_to_mat4x4, check_deadline
from cutamp.stepping.step_validation import obb_gap, object_box


def feet_clear(feet: Tensor, boxes: Tensor, halves: Tensor, foot_half: Tensor) -> Tensor:
    """``[m]`` bool: no foot of ``feet`` ``[m, k, 3]`` (planar sole poses x, y, yaw) overlaps a box of ``boxes`` ``[m,
    b, 4, 4]`` (world from box, half extents ``halves`` ``[b, 3]``) by more than 1e-6 m; boxes whose top is at most 1e-6
    m are ignored. The refresh's own rule (:func:`cutamp.stepping.step_validation.validate_step_geometry`): the foot box
    of half extents ``foot_half`` ``[3]`` lifted to stand on the floor, the same :func:`obb_gap`, skip and tolerance,
    one box at a time as it takes one object at a time."""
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
    objects, the scene the candidate stances' landings keep clear of, in the plan search and in the sampler, and the one
    each particle's starting path is tested in: boxes ``[n, b, 4, 4]`` and half extents ``[b, 3]``, float64 on the CPU,
    of ``world.movables + world.statics`` except the objects ``held`` (arm -> (name, grasp)) carries, each posed by
    ``poses`` (name -> ``[n, 4, 4]``) or else ``world.get_object_pose`` and boxed by :func:`object_box`. The refresh
    also tests the object in the hand; the search and the draw cannot, as the hand's pose is not known there. Objects
    named in ``skip`` are left out too."""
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
    """The plan's candidate stances kept no path to start the particles on."""


# The draws a step makes, of which its set keeps the legal ones: 128 candidates times 64 paths.
STANCE_DRAWS = 8192


@dataclass(frozen=True)
class CandidateStances:
    """The sole pairs a plan's steps so far could have produced: ``pairs`` ``[k, 2, 3]`` (left, right sole poses x, y,
    yaw) and, for each, the ``paths`` ``[k, s, 3]`` of step commands that gave it, in the left-swing convention. Both
    are float64 on the CPU."""

    pairs: Tensor
    paths: Tensor

    @classmethod
    def start(cls, pairs: Tensor) -> "CandidateStances":
        """The set of the given pairs (``[2, 3]`` or ``[k, 2, 3]``, any dtype or device) before any step."""
        pairs = pairs.detach().to("cpu", torch.float64).reshape(-1, 2, 3)
        return cls(pairs, torch.empty(len(pairs), 0, 3, dtype=torch.float64))

    def __len__(self) -> int:
        return len(self.pairs)

    def keep(self, mask) -> "CandidateStances":
        """The pairs where the bool ``[k]`` ``mask`` (tensor or numpy array) holds, with their paths."""
        mask = torch.as_tensor(mask, dtype=torch.bool)
        return CandidateStances(self.pairs[mask], self.paths[mask])


def step_draws(seed: int, index: int, facts) -> tuple[Tensor, Tensor]:
    """The numbers of step number ``index`` of the run seeded ``seed``, a function of the two alone for one robot:
    left-swing commands ``[STANCE_DRAWS, 3]`` uniform over the robot's step range (``facts``, the robot's
    :class:`~cutamp.robots.model.StepFacts`), and ``[STANCE_DRAWS]`` numbers uniform in [0, 1) that choose each draw's
    pair. Float64 on the CPU, from a generator of their own, never torch's global one."""
    g = torch.Generator().manual_seed(int(np.random.SeedSequence([seed, index]).generate_state(1, np.uint64)[0]))
    lo = torch.tensor([-facts.x_max, facts.y_range[0], facts.yaw_range[0]], dtype=torch.float64)
    hi = torch.tensor([facts.x_max, facts.y_range[1], facts.yaw_range[1]], dtype=torch.float64)
    commands = lo + torch.rand(STANCE_DRAWS, 3, generator=g, dtype=torch.float64) * (hi - lo)
    return commands, torch.rand(STANCE_DRAWS, generator=g, dtype=torch.float64)


_MIRROR = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)  # a left-swing command times this is the right swing


def _reachable_step(pair: Tensor, side: int, c: Tensor, model) -> tuple[Tensor, Tensor]:
    """``(reachable [m], landed [m, 2, 3])`` for the left-swing commands ``c`` ``[m, 3]`` swinging sole ``side`` (0
    left, 1 right) of the pairs ``pair`` ``[m, 2, 3]``, float64 on the CPU: inside ``model``'s step bound on the
    left-swing command (``g <= 0``, which holds ``sole_gap >= model.step.sole_gap``, a term of the step range) and
    with its travel inside ``model.step.travel``; ``landed`` is each pair with the swung sole where its command puts
    it."""
    command = c * _MIRROR if side else c
    moved = travel(rel_pose(pair[:, 1 - side], pair[:, side]), command, rho(model))
    bound, (lo, hi) = planner_step_bound(model, torch.device("cpu"), torch.float64), model.step.travel
    ok = (bound.g(c, torch.ones(len(c), dtype=torch.bool)) <= 0) & (moved >= lo) & (moved <= hi)
    return ok, intended_pair(pair, side, command)


def _legal_step(pair: Tensor, side: int, c: Tensor, model) -> tuple[Tensor, Tensor]:
    """``(legal [m], landed [m, 2, 3])``: a step is legal when it is reachable (:func:`_reachable_step`) and its
    command lies inside ``model``'s step region, where the step model accepts a step of that foot from standing
    (:mod:`cutamp.stepping.step_region`). The one test of a single step, for the sets (:func:`stepped`) and for each
    candidate's path (:func:`draw_step_paths`)."""
    ok, landed = _reachable_step(pair, side, c, model)
    return ok & inside(load_step_region(model), side, c), landed


def stepped(stances: CandidateStances, foot: str, seed: int, index: int, scene, foot_half: Tensor,
            model) -> CandidateStances:
    """The set after step number ``index`` swings ``foot`` (``"L"`` or ``"R"``) of ``model``'s robot: each draw of
    :func:`step_draws` takes the pair its number picks and is kept where the step is legal (:func:`_legal_step`) and
    the landed sole is clear of ``scene`` (``(boxes [1, b, 4, 4], halves [b, 3])`` or ``None``). A kept draw's pair is
    the picked pair with the swung sole landed, its path the picked path plus the command."""
    if not len(stances):
        return CandidateStances(stances.pairs, torch.empty(0, stances.paths.shape[1] + 1, 3, dtype=torch.float64))
    c, picks = step_draws(seed, index, model.step)
    side = "LR".index(foot)
    pick = (picks * len(stances)).long()
    ok, landed = _legal_step(stances.pairs[pick], side, c, model)
    if scene is not None and ok.any():
        idx = ok.nonzero().squeeze(1)
        ok[idx] = feet_clear(landed[idx, side:side + 1], scene[0].expand(len(idx), -1, -1, -1), scene[1], foot_half)
    return CandidateStances(landed[ok], torch.cat((stances.paths[pick[ok]], c[ok][:, None]), 1))


def entering(stances: CandidateStances, scene, foot_half: Tensor) -> CandidateStances:
    """The pairs of ``stances`` with both soles clear of ``scene``, the test a pair passes to enter a block whose
    objects stand there; every pair when ``scene`` is ``None``."""
    if scene is None or not len(stances):
        return stances
    boxes = scene[0].expand(len(stances), -1, -1, -1)
    return stances.keep(feet_clear(stances.pairs, boxes, scene[1], foot_half))


def plan_stances(start: Tensor, orders, keep: list, shared: list, foot_half: Tensor, seed: int,
                 model) -> CandidateStances:
    """The set a plan's steps of ``model``'s robot end on, from the sole pairs ``start`` (``[2, 3]`` or ``[k, 2, 3]``),
    built block by block as the plan search builds it node by node (:class:`cutamp.task_planning.step_task.StepTask`).
    For each block ``j``: when it has steps and a step came earlier in the plan, the pairs entering it are kept clear of
    its scene ``shared[j]`` (:func:`entering`); then one :func:`stepped` per foot of ``orders[j]``, numbered from 0 over
    the whole plan, in ``shared[j]``; then the pairs ``keep[j]`` holds for, the test of the block's pick or place (a
    callable on numpy pairs ``[m, 2, 3]`` returning bool ``[m]``, or ``None`` to keep all)."""
    stances, index = CandidateStances.start(start), 0
    for order, test, scene in zip(orders, keep, shared):
        if order and index:
            stances = entering(stances, scene, foot_half)
        for foot in order:
            stances = stepped(stances, foot, seed, index, scene, foot_half, model)
            index += 1
        if test is not None and len(stances):
            stances = stances.keep(test(stances.pairs.numpy()))
    return stances


def draw_step_paths(orders, incoming: Tensor, reach: list, scenes: list, foot_half: Tensor, pool: Tensor, model,
                    deadline: float | None = None) -> tuple[list[Tensor | None], dict]:
    """Each candidate's starting step commands for ``model``'s robot, a path of ``pool`` ``[k, s, 3]``: the surviving
    left-swing paths of the plan's candidate stances (:func:`plan_stances`), of which the first ``n`` are in use for
    ``n`` candidates. Candidate ``i`` takes the first of them, counted from its turn ``i`` mod their number, that passes
    its own test from its own feet ``incoming[i]``: every step legal, each block's end pair reaching by ``reach`` and
    the feet clear of the candidate's ``scenes`` (which hold the objects it has placed). The sets were built from the
    standing soles, and a candidate's feet are where the controller's hold leaves them, so a path at the edge of legal
    or of reach can fail there. A candidate that passes none takes the path at its turn.

    Returns ``(commands, info)``: per block, the commands ``[n, len(order), 3]`` float32 on ``incoming``'s device
    (``None`` for a block without steps), and ``{"paths": k, "own": the candidates whose path passes their own test}``.
    An empty pool raises :class:`NoStartingPath`, and a ``deadline`` already passed raises ``TimeoutError``."""
    if not len(pool):
        raise NoStartingPath("the plan's candidate stances kept no path")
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
            heads.append(pair if i else None)  # a block's incoming pair is tested only after the first block with steps
            soles = []
            for foot in order:
                side = "LR".index(foot)
                legal, pair = _legal_step(pair, side, paths[:, i], model)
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
    lacking = (~own).nonzero().squeeze(1)
    if len(lacking) and m > 1:  # then the rest of the pool, for those it failed: each from its turn on
        queue = (turn[lacking, None] + torch.arange(1, m)) % m  # [L, m - 1] paths in use, search order
        hit = passes(lacking.repeat_interleave(m - 1), use[queue.reshape(-1)]).view(len(lacking), m - 1)
        found = hit.any(1)
        path[lacking[found]] = use[queue[found].gather(1, hit[found].int().argmax(1, keepdim=True)).squeeze(1)]
        own[lacking[found]] = True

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
    return out, {"paths": len(pool), "own": int(own.sum())}
