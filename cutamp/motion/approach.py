"""How the hand comes to a pick or a place and leaves it along straight lines."""

import math
from typing import Callable, Literal, Optional, Tuple

import torch

APPROACH_DISTANCE = 0.05
"""m: how far back along the hand's +x a straight insert starts and a back-out ends."""

LIFT_HEIGHT = 0.05
"""m: the straight lift after a pick whose approach is not vertical, and the height a non-vertical place comes in
from."""

VERTICAL_CONE = math.pi / 4
"""The largest angle from straight down at which an approach backs out along its own axis."""

LINE_TOL = 0.005
"""m: the most a straight segment's palm may stray from its line, the IK's position tolerance."""

LINE_BACKTRACK = 0.001
"""m: the most a straight segment's progress along its line may drop."""

LINE_END_TOL = 0.005
"""m: the most a straight segment's last frame may end from the line's end."""

SHIFT_STEPS = 20
"""The most shifts ``clear_shift`` makes before it gives a pose up as boxed in."""

SHIFT_TOL = 1e-6
"""m: the depth ``clear_shift`` counts as clear."""

LINE_SAMPLES = 26
"""How many evenly spaced hand poses ``hand_meets_object`` checks along a straight line, both ends included."""


def near_vertical(approach: torch.Tensor) -> torch.Tensor:
    """Whether each unit approach direction ``approach`` ``[..., 3]`` is within ``VERTICAL_CONE`` of straight down."""
    return -approach[..., 2] >= math.cos(VERTICAL_CONE)


def is_vertical(world_from_ee: torch.Tensor) -> bool:
    """Whether the +x axis of hand pose ``world_from_ee`` is within ``VERTICAL_CONE`` of straight down."""
    return bool(near_vertical(world_from_ee[:3, 0]))


def approach_targets(world_from_ee: torch.Tensor, kind: Literal["pick", "place"]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the hand poses ``(pre, post)`` where the straight insert to ``world_from_ee`` starts and leave ends."""
    back = world_from_ee.clone()
    back[:3, 3] -= APPROACH_DISTANCE * world_from_ee[:3, 0]
    up = world_from_ee.clone()
    up[2, 3] += LIFT_HEIGHT
    vertical = is_vertical(world_from_ee)
    if kind == "pick":
        pre, post = back, back if vertical else up
    else:
        pre, post = back if vertical else up, back
    return pre.clone(), post.clone()


def line_directions(world_from_ee: torch.Tensor,
                    kind: Literal["pick", "place"]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Return the world directions ``(insert, leave)`` of the straight segments, None for along the goal hand's +x."""
    vertical, up = is_vertical(world_from_ee), torch.tensor([0.0, 0.0, 1.0])
    if kind == "pick":
        return None, None if vertical else up
    return None if vertical else -up, None


def clear_shift(collision_fn: Callable[[torch.Tensor], torch.Tensor], spheres: torch.Tensor,
                margin: float) -> Optional[torch.Tensor]:
    """Return the world translation ``[3]`` that moves the margin-grown ``spheres`` out of the scene, or None if none
    is found."""
    grown = spheres.detach().clone()
    grown[:, 3] += margin
    shift = grown.new_zeros(3)
    for _ in range(SHIFT_STEPS + 1):
        query = grown.clone()
        query[:, :3] += shift
        query = query[:, None, None].contiguous().requires_grad_(True)  # one sphere per batch row, for its own depth
        with torch.enable_grad():
            depth = collision_fn(query).reshape(-1)
            if not (depth > SHIFT_TOL).any():
                return shift
            grad = torch.autograd.grad(depth.sum(), query)[0][..., :3].reshape(-1, 3).sum(0)
        if not grad.norm() > 1e-9:
            return None
        shift = shift - depth.max().detach() * grad / grad.norm()
    return None


def hand_meets_object(hand_spheres: torch.Tensor, start: torch.Tensor, end: torch.Tensor,
                      object_spheres: torch.Tensor) -> bool:
    """Whether ``hand_spheres`` meet ``object_spheres`` at any of ``LINE_SAMPLES`` hand poses on the line from
    ``start`` to ``end``."""
    from cutamp.utils.collision import sphere_to_sphere_overlap
    from cutamp.utils.common import transform_spheres

    f = torch.linspace(0, 1, LINE_SAMPLES, device=end.device, dtype=end.dtype)[:, None]
    poses = end.repeat(LINE_SAMPLES, 1, 1)
    poses[:, :3, 3] = start[:3, 3] + f * (end[:3, 3] - start[:3, 3])
    hand = transform_spheres(hand_spheres.to(end), poses)
    return bool((sphere_to_sphere_overlap(hand, object_spheres.to(end)) > 0).any())
