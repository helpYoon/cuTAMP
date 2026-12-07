"""How far outside the comfort region a hand target is: the one measure of comfort.

The region (:class:`~cutamp.robots.model.ComfortReach`) belongs to a stance and is drawn in its frame
(:func:`~cutamp.task_planning.reachability.stance_frame`). At a height it is the union of

- the arm-alone part: the slice of the sphere about the acting arm's standing shoulder, ahead of the shoulders' line,
  on the arm's side of the midline and to ``FRONT_OUTER_DEG`` to the reaching side, carried by a trunk turn of up to
  ``region.turn`` either way about the stance's origin; above and below the sphere it is the shoulder's point;
- the low part, at and below ``region.low_top``: the disc of people's pick spot, which no turn carries. Where it
  exists and the sphere does not, it is the whole region.

:func:`outside` is the horizontal distance to that union, 0 inside. It is a preference's measure: nothing is invalid
for being outside. The plan search reads it in numpy and the optimizer's cost in torch (``xp``), so the code branches on
no value: the optimizer's step is recorded as a CUDA graph.
"""

import math

import numpy as np

from cutamp.robots.model import FRONT_OUTER_DEG, ComfortReach

_SIDE = {"left": 1.0, "right": -1.0}
_OUTER = (math.cos(math.radians(FRONT_OUTER_DEG)), math.sin(math.radians(FRONT_OUTER_DEG)))
#: The grid of trunk turns the swept distance is the least over. ponytail: a grid, not the closed form; half a step is
#: 4 mm of error a metre from the stance's middle. Refine it or solve the turn if the measure must be finer.
_TURN_STEP = math.radians(0.5)
_EPS = 1e-18  # under torch's square roots and a segment's length: no division by zero, no infinite gradient


def _length(xp, squared):
    """The square root of a squared length. Under torch its gradient is finite at 0 (and the length 0 there)."""
    return np.sqrt(squared) if xp is np else xp.sqrt(squared + _EPS) - math.sqrt(_EPS)


def _heights(xp, z, like):
    """``z`` as an array beside the targets' ``like``; under torch made on the device (no copy from the host: the
    optimizer's recorded step cannot replay one)."""
    if xp is np:
        return np.asarray(z, dtype=float)
    return z if xp.is_tensor(z) else xp.full_like(like, z)


def _to_segment(xp, x, y, ax, ay, bx, by):
    """The distance from the points ``(x, y)`` to the segment from ``(ax, ay)`` to ``(bx, by)``."""
    dx, dy = bx - ax, by - ay
    t = xp.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + _EPS), 0.0, 1.0)
    return _length(xp, (x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2)


def _to_front(xp, x, y, sy, a):
    """The distance from ``(x, y)`` to the arm-alone part: ``x`` ahead of the shoulders' line, ``y`` from the midline
    toward the acting arm, the shoulder at ``(0, sy)``, the slice's radius ``a``. The part is convex (three half planes
    and a disc), so outside it the distance is the least to its edges."""
    low = xp.clip(sy - a, 0.0, None)  # where the edge on the shoulders' line starts: the midline, or the disc's end
    reach = _length(xp, xp.clip(a * a - sy * sy, 0.0, None))  # how far ahead the slice meets the midline
    ox, oy = a * _OUTER[0], sy + a * _OUTER[1]  # where the outer edge meets the arc
    d = xp.minimum(_to_segment(xp, x, y, 0.0, low, 0.0, sy),  # the shoulders' line
                   xp.minimum(_to_segment(xp, x, y, 0.0, low, reach, low),  # the midline (a point where a <= sy)
                              _to_segment(xp, x, y, 0.0, sy, ox, oy)))  # the outer edge
    ry = y - sy
    from_shoulder = _length(xp, x * x + ry * ry)
    # the arc runs counterclockwise from its end at the midline (or straight inward) to the outer edge: under 180 deg
    on_arc = (reach * ry + (sy - low) * x >= 0) & (x * _OUTER[1] - ry * _OUTER[0] >= 0)
    d = xp.where(on_arc, xp.minimum(d, xp.abs(from_shoulder - a)), d)
    inside = (x >= 0) & (y >= 0) & (ry * _OUTER[0] <= x * _OUTER[1]) & (from_shoulder <= a)
    return xp.where(inside, 0.0, d)


def _spot(region: ComfortReach, z):
    """The low part's disc at heights ``z``: ``(ahead of the ankles' midpoint, to the acting arm's side, radius)``,
    between the rows of ``region.spots`` by height and held beyond them."""
    out = list(region.spots[0][1:])
    for (z0, *lo), (z1, *hi) in zip(region.spots, region.spots[1:]):
        w = ((z - z0) / (z1 - z0)).clip(0.0, 1.0)
        out = [o + w * (h - l) for o, l, h in zip(out, lo, hi)]
    return out


def _parts(region: ComfortReach, arm: str, local, z, low, xp):
    """What both measures start from: the target mirrored to the left arm's side, the shoulder, the slice's squared
    radius, and for the low part (None for a region without one) the target's metres from the disc's centre, the
    disc's radius and where it exists."""
    sx, sy, sz = region.shoulders[arm]
    x, y = local[..., 0], local[..., 1] * _SIDE[arm]
    z = _heights(xp, z, x)
    slice2 = region.radius ** 2 - (sz - z) ** 2
    spot = None
    if region.spots:
        ahead, side, radius = _spot(region, z)
        lx, ly = (x, y) if low is None else (low[..., 0], low[..., 1] * _SIDE[arm])
        spot = _length(xp, (lx - region.ankle_x - ahead) ** 2 + (ly - side) ** 2), radius, z <= region.low_top
    return x, y, sx, sy * _SIDE[arm], slice2, spot


def low_centre(region: ComfortReach, arm: str, z: float):
    """The centre ``(x, y)`` of ``arm``'s low part at height ``z`` in the stance frame; None where the region has no low
    part at that height."""
    if not region.spots or z > region.low_top:
        return None
    ahead, side, _ = _spot(region, np.asarray(z, dtype=float))
    return region.ankle_x + float(ahead), _SIDE[arm] * float(side)


def outside(region: ComfortReach, arm: str, local, z, xp=np, low=None):
    """``[k]`` horizontal metres from the targets ``local`` ``[k, 2]`` (stance frame) at heights ``z`` above the soles
    (a number or ``[k]``) to ``arm``'s comfort region, 0 inside. ``xp`` is ``numpy`` or ``torch``; under torch the
    measure carries its gradient to ``local``. ``low`` ``[k, 2]`` is the target the low part is measured to where it
    is another (the plan search measures each part to its own nearest point of a target's box)."""
    x, y, sx, sy, slice2, spot = _parts(region, arm, local, z, low, xp)
    a = _length(xp, xp.clip(slice2, 0.0, None))
    grid = (-region.turn, region.turn, 2 * math.ceil(region.turn / _TURN_STEP - 1e-9) + 1)
    turns = np.linspace(*grid) if xp is np else xp.linspace(*grid, dtype=local.dtype, device=local.device)
    c, s = xp.cos(turns)[:, None], xp.sin(turns)[:, None]
    # the target turned by minus each turn about the stance's origin, then from the shoulders' line
    front = xp.amin(_to_front(xp, c * x + s * y - sx, c * y - s * x, sy, a), 0)
    if spot is None:
        return front
    centre, radius, exists = spot
    disc = (centre - radius).clip(0.0, None)
    return xp.where(exists, xp.where(slice2 > 0, xp.minimum(front, disc), disc), front)


def centre_distance(region: ComfortReach, arm: str, local, z, xp=np, low=None):
    """``[k]`` horizontal metres from the targets to the nearest centre of the region's parts at ``z``: the standing
    shoulder, people's low pick spot. The shoulder's where neither part exists. No turn carries a centre. ``low`` as
    :func:`outside`'s."""
    x, y, sx, sy, slice2, spot = _parts(region, arm, local, z, low, xp)
    shoulder = _length(xp, (x - sx) ** 2 + (y - sy) ** 2)
    if spot is None:
        return shoulder
    centre, _, exists = spot
    return xp.where(exists, xp.where(slice2 > 0, xp.minimum(shoulder, centre), centre), shoulder)


def in_stance(pairs, xy, xp=np):
    """The world points ``xy`` ``[k, 2]`` in the frames of the sole pairs ``[k, 2, 3]``
    (:func:`~cutamp.task_planning.reachability.stance_frame`); under torch, differentiable in the pairs."""
    left, right = pairs[..., 0, 2], pairs[..., 1, 2]
    turn = right - left
    yaw = left + 0.5 * xp.arctan2(xp.sin(turn), xp.cos(turn))
    c, s = xp.cos(yaw), xp.sin(yaw)
    dx, dy = xy[..., 0] - pairs[..., 0].mean(-1), xy[..., 1] - pairs[..., 1].mean(-1)
    return xp.stack([c * dx + s * dy, c * dy - s * dx], -1)
