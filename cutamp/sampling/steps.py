"""Candidate stances and the particles' starting step commands (paper §III-A). A set of candidate stances holds the
sole pairs a plan's steps could have produced, each with the path of commands that gave it: legal landings drawn
over the robot's step range, their foot angle as people's feet point (:func:`step_draws`), by the run's seed and the
step's number alone (:func:`stepped`). The plan search
builds them node by node and hands the chosen plan's set to the sampler, which gives each particle one of its surviving
paths in turn (:func:`draw_step_paths`)."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from cutamp.stepping.landing_predictor import intended_pair
from cutamp.stepping.stance import rel_pose
from cutamp.stepping.step_bound import planner_step_bound, travel
from cutamp.stepping.step_region import inside, load_step_region
from cutamp.stepping.step_set import rho
from cutamp.utils.collision import sphere_to_sphere_overlap
from cutamp.utils.common import action_4dof_to_mat4x4, check_deadline, transform_spheres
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


def body_clear(pairs: Tensor, body: Tensor, world, skip=()) -> Tensor:
    """``[m]`` bool: the standing robot's ``body`` (``[S, 4]`` spheres x, y, z, r in the stance frame,
    :func:`cutamp.stepping.step_validation.standing_body`), carried to the stance frame of each of the sole pairs
    ``pairs`` ``[m, 2, 3]``, touches nothing of ``world``, by the refresh's own two tests on the robot's spheres
    (:func:`cutamp.optimization.ik.projection.collision_penetration`): cuRobo's on the static scene
    (``world.collision_fn``) and the overlap with each movable's spheres where the world has it, the movables named in
    ``skip`` left out. On the world's device."""
    like = world.collision_fn.device_cfg.to_device([0.0])  # cuRobo's device and precision
    pairs, body = pairs.to(like), body.to(like)
    turn = pairs[:, 1, 2] - pairs[:, 0, 2]
    yaw = pairs[:, 0, 2] + 0.5 * torch.atan2(torch.sin(turn), torch.cos(turn))  # half-way from the left sole's
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    middle = pairs[:, :, :2].mean(1)
    spheres = torch.stack((middle[:, :1] + body[:, 0] * c - body[:, 1] * s,
                           middle[:, 1:] + body[:, 0] * s + body[:, 1] * c,
                           body[:, 2].expand(len(pairs), -1), body[:, 3].expand(len(pairs), -1)), -1)
    depth = world.collision_fn(spheres[:, None].contiguous())[:, 0]
    for obj in world.movables:
        if obj.name not in skip:
            there = transform_spheres(world.get_collision_spheres(obj), world.get_object_pose(obj).to(like))
            depth = depth + sphere_to_sphere_overlap(spheres, there.expand(len(pairs), -1, -1))
    return depth <= 1e-6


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
#: The angle between people's two feet at the moment of a reach, toes out positive: its quantiles at 0, 1 ... 100%,
#: in radians (``builders/posture_weights/human_foot_angle.json``: 3,472 BONES-SEED reaches, both soles down; median
#: 24.5 degrees, toes in in 1%).
FOOT_ANGLE_QUANTILES = torch.tensor(json.loads(
    (Path(__file__).resolve().parents[2] / "builders/posture_weights/human_foot_angle.json").read_text()
)["quantiles_rad"], dtype=torch.float64)


@dataclass(frozen=True)
class CandidateStances:
    """The sole pairs a plan's steps so far could have produced: ``pairs`` ``[k, 2, 3]`` (left, right sole poses x, y,
    yaw) and, for each, the ``paths`` ``[k, s, 3]`` of step commands that gave it, in the left-swing convention, and
    the ``charge`` ``[k]``: the metres of stretch the plan search has charged the picks and places along that pair's
    own path (zero when not given). All are float64 on the CPU."""

    pairs: Tensor
    paths: Tensor
    charge: Tensor = None

    def __post_init__(self):
        if self.charge is None:
            object.__setattr__(self, "charge", torch.zeros(len(self.pairs), dtype=torch.float64))

    @classmethod
    def start(cls, pairs: Tensor) -> "CandidateStances":
        """The set of the given pairs (``[2, 3]`` or ``[k, 2, 3]``, any dtype or device) before any step."""
        pairs = pairs.detach().to("cpu", torch.float64).reshape(-1, 2, 3)
        return cls(pairs, torch.empty(len(pairs), 0, 3, dtype=torch.float64))

    def __len__(self) -> int:
        return len(self.pairs)

    def keep(self, mask) -> "CandidateStances":
        """The pairs where the bool ``[k]`` ``mask`` (tensor or numpy array) holds, with their paths and charges."""
        mask = torch.as_tensor(mask, dtype=torch.bool)
        return CandidateStances(self.pairs[mask], self.paths[mask], self.charge[mask])

    def charged(self, metres) -> "CandidateStances":
        """The same pairs, each charged ``metres`` ``[k]`` (tensor or numpy array) more."""
        return CandidateStances(self.pairs, self.paths, self.charge + torch.as_tensor(metres, dtype=torch.float64))

    def cheapest_first(self) -> "CandidateStances":
        """The same pairs by rising charge; pairs of equal charge keep their order."""
        order = torch.argsort(self.charge, stable=True)
        return CandidateStances(self.pairs[order], self.paths[order], self.charge[order])


def step_draws(seed: int, index: int, facts) -> tuple[Tensor, Tensor]:
    """The numbers of step number ``index`` of the run seeded ``seed``, a function of the two alone for one robot:
    left-swing commands ``[STANCE_DRAWS, 3]`` over the robot's step range (``facts``, the robot's
    :class:`~cutamp.robots.model.StepFacts`): x and y uniform, and the yaw, the angle between the two feet after the
    step, as people's feet point at a reach (the draw's uniform number read off :data:`FOOT_ANGLE_QUANTILES`, cut to
    the robot's yaw range; uniform over that range a quarter of the landings stood toes in, people's 1%), and
    ``[STANCE_DRAWS]`` numbers uniform in [0, 1) that choose each draw's pair. Float64 on the CPU, from a generator of their own, never torch's global one."""
    g = torch.Generator().manual_seed(int(np.random.SeedSequence([seed, index]).generate_state(1, np.uint64)[0]))
    lo = torch.tensor([-facts.x_max, facts.y_range[0], facts.yaw_range[0]], dtype=torch.float64)
    hi = torch.tensor([facts.x_max, facts.y_range[1], facts.yaw_range[1]], dtype=torch.float64)
    u = torch.rand(STANCE_DRAWS, 3, generator=g, dtype=torch.float64)
    commands = lo + u * (hi - lo)
    # The yaw: people's distribution cut to the robot's range, so no draw piles up on a bound.
    levels, angles = np.linspace(0.0, 1.0, len(FOOT_ANGLE_QUANTILES)), FOOT_ANGLE_QUANTILES.numpy()
    low, high = np.interp([float(lo[2]), float(hi[2])], angles, levels)
    yaw = np.interp(low + u[:, 2].numpy() * (high - low), levels, angles)
    commands[:, 2] = torch.as_tensor(yaw).clamp(lo[2], hi[2])
    return commands, torch.rand(STANCE_DRAWS, generator=g, dtype=torch.float64)


_MIRROR = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)  # a left-swing command times this is the right swing


def _reachable_step(pair: Tensor, side: int, c: Tensor, model) -> tuple[Tensor, Tensor]:
    """``(reachable [m], landed [m, 2, 3])`` for the left-swing commands ``c`` ``[m, 3]`` swinging sole ``side`` (0
    left, 1 right) of the pairs ``pair`` ``[m, 2, 3]``, float64 on one device: inside ``model``'s step bound on the
    left-swing command (``g <= 0``, which holds ``sole_gap >= model.step.sole_gap``, a term of the step range) and
    with its travel inside ``model.step.travel``; ``landed`` is each pair with the swung sole where its command puts
    it."""
    command = c * _MIRROR.to(c) if side else c
    moved = travel(rel_pose(pair[:, 1 - side], pair[:, side]), command, rho(model))
    bound, (lo, hi) = planner_step_bound(model, c.device, torch.float64), model.step.travel
    ok = (bound.g(c, torch.ones(len(c), dtype=torch.bool, device=c.device)) <= 0) & (moved >= lo) & (moved <= hi)
    return ok, intended_pair(pair, side, command)


def _legal_step(pair: Tensor, side: int, c: Tensor, model) -> tuple[Tensor, Tensor]:
    """``(legal [m], landed [m, 2, 3])``: a step is legal when it is reachable (:func:`_reachable_step`) and its
    command lies inside ``model``'s step region, where the step model accepts a step of that foot from standing
    (:mod:`cutamp.stepping.step_region`). The one test of a single step, for the sets (:func:`stepped`)."""
    ok, landed = _reachable_step(pair, side, c, model)
    return ok & inside(load_step_region(model), side, c), landed


def stepped(stances: CandidateStances, foot: str, seed: int, index: int, scene, foot_half: Tensor,
            model, body=None, device="cpu") -> CandidateStances:
    """The set after step number ``index`` swings ``foot`` (``"L"`` or ``"R"``) of ``model``'s robot: each draw of
    :func:`step_draws` takes the pair its number picks and is kept where the step is legal (:func:`_legal_step`) and
    the landed sole is clear of ``scene`` (``(boxes [1, b, 4, 4], halves [b, 3])`` or ``None``), and, given ``body``
    (:func:`body_clear`'s arguments after the pairs: the spheres, the world, the movables to skip), where the robot
    standing on the landed pair is too: the foot box clears a table top the trunk or a thigh would stand in. A kept
    draw's pair is the picked pair with the swung sole landed, its path the picked path plus the command, its charge
    the picked pair's. The draws are made on the CPU (:func:`step_draws`) and tested on ``device``, the body on the
    world's; the set is on the CPU either way."""
    if not len(stances):
        return CandidateStances(stances.pairs, torch.empty(0, stances.paths.shape[1] + 1, 3, dtype=torch.float64))
    c, picks = step_draws(seed, index, model.step)
    side = "LR".index(foot)
    pick = (picks * len(stances)).long()
    ok, landed = _legal_step(stances.pairs[pick].to(device), side, c.to(device), model)
    if scene is not None and ok.any():
        idx = ok.nonzero().squeeze(1)
        there, boxes, halves = landed[idx], scene[0].to(device), scene[1].to(device)
        clear = feet_clear(there[:, side:side + 1], boxes.expand(len(idx), -1, -1, -1), halves, foot_half.to(device))
        if body is not None:
            clear &= body_clear(there, *body).to(clear.device)
        ok[idx] = clear
    ok, landed = ok.cpu(), landed.cpu()
    return CandidateStances(landed[ok], torch.cat((stances.paths[pick[ok]], c[ok][:, None]), 1),
                            stances.charge[pick[ok]])


def entering(stances: CandidateStances, scene, foot_half: Tensor) -> CandidateStances:
    """The pairs of ``stances`` with both soles clear of ``scene``, the test a pair passes to enter a block whose
    objects stand there; every pair when ``scene`` is ``None``."""
    if scene is None or not len(stances):
        return stances
    boxes = scene[0].expand(len(stances), -1, -1, -1)
    return stances.keep(feet_clear(stances.pairs, boxes, scene[1], foot_half))


def draw_step_paths(orders, pool: Tensor, n: int, device, deadline: float | None = None,
                    first: int = 0) -> tuple[list[Tensor | None], dict]:
    """The starting step commands of ``n`` candidates: candidate ``i`` takes path ``first + i`` mod ``k`` of ``pool``
    ``[k, s, 3]``, the surviving left-swing paths of the plan's candidate stances (``RankedPlan.stances``).

    Returns ``(commands, info)``: per block, the commands ``[n, len(order), 3]`` float32 on ``device`` (``None`` for a
    block without steps), and ``{"paths": k}``. An empty pool raises :class:`NoStartingPath`, and a ``deadline``
    already passed raises ``TimeoutError``."""
    if not len(pool):
        raise NoStartingPath("the plan's candidate stances kept no path")
    check_deadline(deadline, "the step-command draw reached the planner deadline")
    path = pool[(first + torch.arange(n)) % len(pool)]
    out, i = [], 0
    for order in orders:
        if not order:
            out.append(None)
            continue
        u = path[:, i:i + len(order)].clone()
        for k, foot in enumerate(order):
            if foot == "R":
                u[:, k] *= _MIRROR
        out.append(u.to(device, torch.float32))
        i += len(order)
    return out, {"paths": len(pool)}
