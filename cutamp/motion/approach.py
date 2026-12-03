"""How the hand comes to a pick or a place and leaves it: the straight insert, the lift or back-out, and what counts
as a vertical approach. A default pre or post pose that puts the hand in the static scene is moved clear of it
(``clear_shift``), and its straight segment runs along the line the moved pose gives. The arm-motion stage and the
step validation read it; the placement sampler reads the vertical test."""

import math
from typing import Callable, Literal, Optional, Tuple

import torch

APPROACH_DISTANCE = 0.05
"""m: how far back along the hand's +x a pick's or a place's straight insert starts, and a back-out ends: upstream
cuTAMP's Franka pre-grasp distance."""

LIFT_HEIGHT = 0.05
"""m: the straight lift after a pick whose approach is not vertical, and the height a non-vertical place comes in
from."""

VERTICAL_CONE = math.pi / 4
"""An approach within this angle of straight down backs out along its own axis, which rises at least as fast as it
moves sideways. Any other approach lifts or comes in from above."""

LINE_TOL = 0.005
"""m: the most a straight segment's palm may stray from its line: the IK's own position tolerance
(``scripts/utils.py``'s ``pos_err``)."""

LINE_BACKTRACK = 0.001
"""m: the most a straight segment's progress along its line may drop."""

LINE_END_TOL = 0.005
"""m: the most a straight segment's last frame may end from the line's end."""

SHIFT_STEPS = 20
"""The most shifts ``clear_shift`` makes before it gives a pose up as boxed in."""

SHIFT_TOL = 1e-6
"""m: a depth ``clear_shift`` counts as clear. float32 cannot resolve a smaller move of a coordinate (its spacing is
up to 5e-7 m within 8 m of the origin), and cuRobo's distance leaves the deepest sphere about a nanometre inside after
a shift by its depth. The spheres are grown by the margin, so they end the margin less this clear."""

LINE_SAMPLES = 26
"""How many evenly spaced hand poses ``hand_meets_object`` checks along a straight line, both ends included."""


def near_vertical(approach: torch.Tensor) -> torch.Tensor:
    """``[...]`` bool: whether each approach direction ``approach`` ``[..., 3]`` (a unit vector) is within
    ``VERTICAL_CONE`` of -z."""
    return -approach[..., 2] >= math.cos(VERTICAL_CONE)


def is_vertical(world_from_ee: torch.Tensor) -> bool:
    """Whether the hand's +x (the approach) of ``world_from_ee`` ``[4, 4]`` is within ``VERTICAL_CONE`` of world -z."""
    return bool(near_vertical(world_from_ee[:3, 0]))


def approach_targets(world_from_ee: torch.Tensor, kind: Literal["pick", "place"]) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(pre, post)``: the hand poses ``[4, 4]`` where a pick's or a place's straight insert to ``world_from_ee``
    starts, and where its leave ends.

    ``back`` is ``world_from_ee`` moved ``APPROACH_DISTANCE`` back along its own +x, and ``up`` is it moved
    ``LIFT_HEIGHT`` up world z, each with its rotation. A pick comes in from ``back`` and leaves to ``back`` when its
    approach is vertical (``is_vertical``), else lifts to ``up``. A place comes in from ``back`` when vertical, else
    from ``up``, and always backs out to ``back``."""
    back = world_from_ee.clone()
    back[:3, 3] -= APPROACH_DISTANCE * world_from_ee[:3, 0]
    up = world_from_ee.clone()
    up[2, 3] += LIFT_HEIGHT
    vertical = is_vertical(world_from_ee)
    if kind == "pick":
        pre, post = back, back if vertical else up
    elif kind == "place":
        pre, post = back if vertical else up, back
    else:
        raise ValueError(f"kind must be 'pick' or 'place', got {kind!r}")
    return pre.clone(), post.clone()


def line_directions(world_from_ee: torch.Tensor,
                    kind: Literal["pick", "place"]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """``(insert, leave)``: the world direction ``[3]`` each straight segment of ``approach_targets``' poses runs
    along, None where it runs along the goal hand's own +x. A pick whose approach is not vertical lifts straight up,
    and such a place comes straight down."""
    vertical, up = is_vertical(world_from_ee), torch.tensor([0.0, 0.0, 1.0])
    if kind == "pick":
        return None, None if vertical else up
    if kind == "place":
        return None if vertical else -up, None
    raise ValueError(f"kind must be 'pick' or 'place', got {kind!r}")


def clear_shift(collision_fn: Callable[[torch.Tensor], torch.Tensor], spheres: torch.Tensor,
                margin: float) -> Optional[torch.Tensor]:
    """``[3]``: the world translation that takes the rigid world-frame ``spheres`` ``[S, 4]``, each grown by
    ``margin`` (m), out of the scene to within ``SHIFT_TOL``; zeros where they are clear already. None where they are still in contact after
    ``SHIFT_STEPS`` shifts, or where the scene gives no direction out.

    ``collision_fn`` is the scene's summed penetration depth (m) of ``[batch, horizon, n, 4]`` spheres, ``[batch,
    horizon]`` and differentiable: ``TAMPWorld.collision_fn``, cuRobo's sphere distance. Each shift moves every sphere
    together, by the deepest sphere's depth against the gradient of the summed depth."""
    grown = spheres.detach().clone()
    grown[:, 3] += margin
    shift = grown.new_zeros(3)
    for _ in range(SHIFT_STEPS + 1):
        query = grown.clone()
        query[:, :3] += shift
        query = query[:, None, None].contiguous().requires_grad_(True)  # one sphere a batch row: per-sphere depths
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
    """Whether the hand's spheres ``hand_spheres`` ``[n, 4]`` (in the frame of the hand poses) overlap the
    world-frame ``object_spheres`` ``[m, 4]`` anywhere on the straight line from hand pose ``start`` ``[4, 4]`` to
    ``end``, the hand at ``end``'s rotation throughout, at ``LINE_SAMPLES`` poses."""
    from cutamp.utils.collision import sphere_to_sphere_overlap
    from cutamp.utils.common import transform_spheres

    f = torch.linspace(0, 1, LINE_SAMPLES, device=end.device, dtype=end.dtype)[:, None]
    poses = end.repeat(LINE_SAMPLES, 1, 1)
    poses[:, :3, 3] = start[:3, 3] + f * (end[:3, 3] - start[:3, 3])
    hand = transform_spheres(hand_spheres.to(end), poses)
    return bool((sphere_to_sphere_overlap(hand, object_spheres.to(end)) > 0).any())
