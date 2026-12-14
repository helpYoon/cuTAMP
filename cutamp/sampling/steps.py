"""Candidate stances reached by legal drawn steps, and the particles' starting step commands drawn from them."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from cutamp.stepping.landing_predictor import intended_pair
from cutamp.stepping.step_bound import MIRROR, step_excess
from cutamp.stepping.step_region import inside, load_step_region
from cutamp.task_planning.reachability import stance_yaw
from cutamp.utils.collision import sphere_to_sphere_overlap
from cutamp.utils.common import action_4dof_to_mat4x4, check_deadline, transform_spheres
from cutamp.stepping.step_validation import foot_half_extents, foot_object_depth, object_box


def feet_clear(feet: Tensor, boxes: Tensor, halves: Tensor, foot_half: Tensor) -> Tensor:
    """Return ``[m]`` bool, True where no foot of ``feet`` ``[m, k, 3]`` overlaps a box of ``boxes`` by more than
    1e-6 m."""
    foot = action_4dof_to_mat4x4(torch.cat((feet[..., :2], foot_half[2].to(feet).expand(*feet.shape[:-1], 1),
                                            feet[..., 2:3]), -1))
    clear = torch.ones(feet.shape[0], dtype=torch.bool, device=feet.device)
    for i in range(boxes.shape[1]):
        clear &= (foot_object_depth(foot, foot_half, boxes[:, i:i + 1], halves[i]) <= 1e-6).all((-2, -1))
    return clear


def body_clear(pairs: Tensor, body: Tensor, world, skip=()) -> Tensor:
    """Return ``[m]`` bool, True where the standing robot's ``body`` spheres on each sole pair of ``pairs`` touch
    neither the static scene nor a movable outside ``skip``."""
    like = world.collision_fn.device_cfg.to_device([0.0])  # cuRobo's device and precision
    pairs, body = pairs.to(like), body.to(like)
    yaw = stance_yaw(pairs, torch)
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


def foot_scene(world, skip=()) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the boxes ``[1, b, 4, 4]`` and half extents ``[b, 3]``, float64 on the CPU, of the world's objects
    outside ``skip``, which landings keep clear of."""
    boxes, halves = [], []
    for obj in world.movables + world.statics:
        if obj.name in skip:
            continue
        box, half = object_box(obj, world.get_object_pose(obj).detach().to("cpu", torch.float64).reshape(1, 4, 4))
        boxes.append(box)
        halves.append(half)
    if not boxes:
        return torch.empty(1, 0, 4, 4, dtype=torch.float64), torch.empty(0, 3, dtype=torch.float64)
    return torch.stack(boxes, 1), torch.stack(halves)


class NoStartingPath(ValueError):
    """The plan's candidate stances kept no path to start the particles on."""


# The commands drawn per step, of which the legal ones are kept.
STANCE_DRAWS = 8192


@dataclass(frozen=True)
class CandidateStances:
    """The sole pairs a plan's steps so far could have produced, float64 on the CPU."""

    pairs: Tensor  # [k, 2, 3] left and right sole poses x, y, yaw
    paths: Tensor  # [k, s, 3] left-swing step commands that gave each pair
    charge: Tensor = None  # [k] metres of stretch the plan search has charged along each pair's path

    def __post_init__(self):
        if self.charge is None:
            object.__setattr__(self, "charge", torch.zeros(len(self.pairs), dtype=torch.float64))

    @classmethod
    def start(cls, pairs: Tensor) -> "CandidateStances":
        """Return the set of ``pairs``, ``[2, 3]`` or ``[k, 2, 3]``, before any step."""
        pairs = pairs.detach().to("cpu", torch.float64).reshape(-1, 2, 3)
        return cls(pairs, torch.empty(len(pairs), 0, 3, dtype=torch.float64))

    def __len__(self) -> int:
        return len(self.pairs)

    def keep(self, mask) -> "CandidateStances":
        """Return the pairs where the bool ``[k]`` ``mask`` holds, with their paths and charges."""
        mask = torch.as_tensor(mask, dtype=torch.bool)
        return CandidateStances(self.pairs[mask], self.paths[mask], self.charge[mask])

    def charged(self, metres) -> "CandidateStances":
        """Return the same pairs, each charged ``metres`` ``[k]`` more."""
        return CandidateStances(self.pairs, self.paths, self.charge + torch.as_tensor(metres, dtype=torch.float64))

    def cheapest_first(self) -> "CandidateStances":
        """Return the same pairs sorted stably by rising charge."""
        order = torch.argsort(self.charge, stable=True)
        return CandidateStances(self.pairs[order], self.paths[order], self.charge[order])


def step_draws(seed: int, index: int, facts) -> tuple[Tensor, Tensor]:
    """Return step ``index``'s left-swing commands ``[STANCE_DRAWS, 3]`` uniform over the step range ``facts`` and
    ``[STANCE_DRAWS]`` uniform pair choices, from a private generator seeded by ``seed`` and ``index`` alone."""
    g = torch.Generator().manual_seed(int(np.random.SeedSequence([seed, index]).generate_state(1, np.uint64)[0]))
    lo = torch.tensor([-facts.x_max, facts.y_range[0], facts.yaw_range[0]], dtype=torch.float64)
    hi = torch.tensor([facts.x_max, facts.y_range[1], facts.yaw_range[1]], dtype=torch.float64)
    commands = lo + torch.rand(STANCE_DRAWS, 3, generator=g, dtype=torch.float64) * (hi - lo)
    return commands, torch.rand(STANCE_DRAWS, generator=g, dtype=torch.float64)


def reachable_step(pair: Tensor, side: int, c: Tensor, model) -> tuple[Tensor, Tensor]:
    """Return ``(reachable, landed)``: whether each left-swing command ``c`` swinging sole ``side`` of ``pair`` keeps
    inside ``model``'s step bound and travel, and the pair it lands."""
    command = c * MIRROR.to(c) if side else c
    short, past, bound = step_excess(model, pair, command, side)
    return (bound <= 0) & (short <= 0) & (past <= 0), intended_pair(pair, side, command)


def _legal_step(pair: Tensor, side: int, c: Tensor, model) -> tuple[Tensor, Tensor]:
    """Return ``(legal, landed)``, a step being legal when it is reachable and its command lies inside ``model``'s
    step region."""
    ok, landed = reachable_step(pair, side, c, model)
    return ok & inside(load_step_region(model), side, c), landed


def stepped(stances: CandidateStances, foot: str, seed: int, index: int, scene, model, body=None,
            device="cpu") -> CandidateStances:
    """Return the set after step ``index`` swings ``foot``, keeping the drawn steps that are legal and whose landed
    sole, and given ``body`` the standing robot, are clear of ``scene``."""
    if not len(stances):
        return CandidateStances(stances.pairs, torch.empty(0, stances.paths.shape[1] + 1, 3, dtype=torch.float64))
    c, picks = step_draws(seed, index, model.step)
    side = "LR".index(foot)
    pick = (picks * len(stances)).long()
    ok, landed = _legal_step(stances.pairs[pick].to(device), side, c.to(device), model)
    if ok.any():
        idx = ok.nonzero().squeeze(1)
        there, boxes, halves = landed[idx], scene[0].to(device), scene[1].to(device)
        foot_half = torch.tensor(foot_half_extents(model), dtype=torch.float64).to(device)
        clear = feet_clear(there[:, side:side + 1], boxes.expand(len(idx), -1, -1, -1), halves, foot_half)
        if body is not None:
            clear &= body_clear(there, *body).to(clear.device)
        ok[idx] = clear
    ok, landed = ok.cpu(), landed.cpu()
    return CandidateStances(landed[ok], torch.cat((stances.paths[pick[ok]], c[ok][:, None]), 1),
                            stances.charge[pick[ok]])


def entering(stances: CandidateStances, scene, model) -> CandidateStances:
    """Return the pairs of ``stances`` with both soles clear of ``scene``."""
    if not len(stances):
        return stances
    boxes = scene[0].expand(len(stances), -1, -1, -1)
    foot_half = torch.tensor(foot_half_extents(model), dtype=torch.float64)
    return stances.keep(feet_clear(stances.pairs, boxes, scene[1], foot_half))


def draw_step_paths(orders, pool: Tensor, n: int, device, deadline: float | None = None,
                    first: int = 0) -> list[Tensor | None]:
    """Return each block's starting step commands ``[n, len(order), 3]``, or ``None`` for a block without steps, with
    candidate ``i`` taking path ``first + i`` of ``pool`` modulo its length."""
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
                u[:, k] *= MIRROR
        out.append(u.to(device, torch.float32))
        i += len(order)
    return out
