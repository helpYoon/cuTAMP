"""How far a hand target lies outside a stance's comfort region, measured in numpy or in torch."""

import math

import numpy as np

from cutamp.robots.model import FRONT_OUTER_DEG, ComfortReach
from cutamp.task_planning.reachability import stance_yaw

_SIDE = {"left": 1.0, "right": -1.0}  # the sign that mirrors each arm's side onto the left
_OUTER = (math.cos(math.radians(FRONT_OUTER_DEG)), math.sin(math.radians(FRONT_OUTER_DEG)))  # the outer edge's heading
#: The spacing of the trunk turns the distance is least over.
#: ponytail: solve the turn in closed form instead of on this grid if the measure must be finer.
_TURN_STEP = math.radians(0.5)
_EPS = 1e-18  # keeps torch's square roots and divisions finite at zero


def _length(xp, squared):
    """The square root of a squared length, with a finite gradient at 0 under torch."""
    return np.sqrt(squared) if xp is np else xp.sqrt(squared + _EPS) - math.sqrt(_EPS)


def _heights(xp, z, like):
    """``z`` as an array beside ``like``, built on its device under torch without a host copy."""
    if xp is np:
        return np.asarray(z, dtype=float)
    return z if xp.is_tensor(z) else xp.full_like(like, z)


def _to_segment(xp, x, y, ax, ay, bx, by):
    """The distance from the points ``(x, y)`` to the segment from ``(ax, ay)`` to ``(bx, by)``."""
    dx, dy = bx - ax, by - ay
    t = xp.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + _EPS), 0.0, 1.0)
    return _length(xp, (x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2)


def _to_front(xp, x, y, sy, a):
    """The distance from ``(x, y)`` to the arm-alone part, the shoulder at ``(0, sy)`` and the slice's radius ``a``."""
    low = xp.clip(sy - a, 0.0, None)  # where the edge on the shoulders' line starts
    reach = _length(xp, xp.clip(a * a - sy * sy, 0.0, None))  # how far ahead the slice meets the midline
    ox, oy = a * _OUTER[0], sy + a * _OUTER[1]  # where the outer edge meets the arc
    d = xp.minimum(_to_segment(xp, x, y, 0.0, low, 0.0, sy),  # the shoulders' line
                   xp.minimum(_to_segment(xp, x, y, 0.0, low, reach, low),  # the midline
                              _to_segment(xp, x, y, 0.0, sy, ox, oy)))  # the outer edge
    ry = y - sy
    from_shoulder = _length(xp, x * x + ry * ry)
    # whether the point's nearest point on the circle lies on the slice's arc
    on_arc = (reach * ry + (sy - low) * x >= 0) & (x * _OUTER[1] - ry * _OUTER[0] >= 0)
    d = xp.where(on_arc, xp.minimum(d, xp.abs(from_shoulder - a)), d)
    inside = (x >= 0) & (y >= 0) & (ry * _OUTER[0] <= x * _OUTER[1]) & (from_shoulder <= a)
    return xp.where(inside, 0.0, d)


def _spot(region: ComfortReach, z):
    """The low part's disc ``(ahead, side, radius)`` at heights ``z``, interpolated in ``region.spots``."""
    out = list(region.spots[0][1:])
    for (z0, *lo), (z1, *hi) in zip(region.spots, region.spots[1:]):
        w = ((z - z0) / (z1 - z0)).clip(0.0, 1.0)
        out = [o + w * (h - l) for o, l, h in zip(out, lo, hi)]
    return out


def _parts(region: ComfortReach, arm: str, local, z, low, xp):
    """The inputs both measures share: the target mirrored to the left, the shoulder, the slice's squared radius and
    the low part."""
    sx, sy, sz = region.shoulders[arm]
    x, y = local[..., 0], local[..., 1] * _SIDE[arm]
    z = _heights(xp, z, x)
    slice2 = region.radius ** 2 - (sz - z) ** 2
    ahead, side, radius = _spot(region, z)
    lx, ly = (x, y) if low is None else (low[..., 0], low[..., 1] * _SIDE[arm])
    spot = _length(xp, (lx - region.ankle_x - ahead) ** 2 + (ly - side) ** 2), radius, z <= region.low_top
    return x, y, sx, sy * _SIDE[arm], slice2, spot


def low_centre(region: ComfortReach, arm: str, z: float):
    """The centre ``(x, y)`` of ``arm``'s low part at height ``z`` in the stance frame, or None where there is none."""
    if z > region.low_top:
        return None
    ahead, side, _ = _spot(region, np.asarray(z, dtype=float))
    return region.ankle_x + float(ahead), _SIDE[arm] * float(side)


def outside(region: ComfortReach, arm: str, local, z, xp=np, low=None):
    """The ``[k]`` horizontal metres from the stance-frame targets ``local`` (``low`` for the low part, if given) at
    heights ``z`` to ``arm``'s comfort region, 0 inside."""
    x, y, sx, sy, slice2, spot = _parts(region, arm, local, z, low, xp)
    a = _length(xp, xp.clip(slice2, 0.0, None))
    grid = (-region.turn, region.turn, 2 * math.ceil(region.turn / _TURN_STEP - 1e-9) + 1)
    turns = np.linspace(*grid) if xp is np else xp.linspace(*grid, dtype=local.dtype, device=local.device)
    c, s = xp.cos(turns)[:, None], xp.sin(turns)[:, None]
    # the targets turned back by each trunk turn, relative to the shoulders' line
    front = xp.amin(_to_front(xp, c * x + s * y - sx, c * y - s * x, sy, a), 0)
    centre, radius, exists = spot
    disc = (centre - radius).clip(0.0, None)
    return xp.where(exists, xp.where(slice2 > 0, xp.minimum(front, disc), disc), front)


def centre_distance(region: ComfortReach, arm: str, local, z, low=None):
    """The ``[k]`` horizontal metres from the targets to the nearest centre of the region's parts at ``z``, or to the
    shoulder where neither part exists."""
    x, y, sx, sy, slice2, spot = _parts(region, arm, local, z, low, np)
    shoulder = _length(np, (x - sx) ** 2 + (y - sy) ** 2)
    centre, _, exists = spot
    return np.where(exists, np.where(slice2 > 0, np.minimum(shoulder, centre), centre), shoulder)


def in_stance(pairs, xy, xp=np):
    """The world points ``xy`` ``[k, 2]`` in the stance frames of the sole pairs ``[k, 2, 3]``."""
    yaw = stance_yaw(pairs, xp)
    c, s = xp.cos(yaw), xp.sin(yaw)
    dx, dy = xy[..., 0] - pairs[..., 0].mean(-1), xy[..., 1] - pairs[..., 1].mean(-1)
    return xp.stack([c * dx + s * dy, c * dy - s * dx], -1)
