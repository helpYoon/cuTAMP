"""Charts a posture's base coordinates are written in, each the world frame turned about its origin by a heading."""

from __future__ import annotations

import roma
import torch
from torch import Tensor

from cutamp.motion.floor_wrench import base_axes
from cutamp.stepping.stance import stance_heading, wrap

#: The chart heading of room coordinates: the world frame itself.
ROOM = 0.0


_KEY = "@heading"


def chart_key(name: str) -> str:
    """The particles' key that holds posture ``name``'s chart heading."""
    return name + _KEY


def room_postures(particles: dict) -> dict:
    """A shallow copy of ``particles`` with every charted posture in room coordinates and its heading entry dropped."""
    out = dict(particles)
    for key, heading in particles.items():
        if key.endswith(_KEY):
            out[key[:-len(_KEY)]] = to_room(particles[key[:-len(_KEY)]], heading)
            del out[key]
    return out


def heading_of(particles: dict, name: str) -> Tensor:
    """The chart heading of posture ``name`` in ``particles``."""
    return particles[chart_key(name)]


def charted(particles: dict, name: str, heading):
    """Posture ``name`` of ``particles`` rewritten in the chart of ``heading``."""
    return rechart(particles[name], heading_of(particles, name), heading)


def chart_heading(stances: Tensor) -> Tensor:
    """The chart heading of a posture standing on ``stances`` ``[..., 2, 3]``, which is the soles' mean heading."""
    return stance_heading(stances[..., 2])


def into_chart(planar: Tensor, heading: Tensor) -> Tensor:
    """The world floor pose ``planar`` in the chart of ``heading``, turned by ``-heading`` about the origin."""
    heading = torch.as_tensor(heading, dtype=planar.dtype, device=planar.device)
    c, s = heading.cos(), heading.sin()
    x, y = planar[..., 0], planar[..., 1]
    yaw = torch.where(heading == 0, planar[..., 2], wrap(planar[..., 2] - heading))
    return torch.stack((c * x + s * y, -s * x + c * y, yaw), -1)


def angular_axes(angles: Tensor) -> Tensor:
    """The axes of the base's pitch, roll and yaw joints as columns, so the trunk's angular velocity is this times their
    rates."""
    return torch.stack(base_axes(angles[..., 0], angles[..., 1]), -1)


def trunk_angles(R: Tensor) -> Tensor:
    """The pitch, roll and yaw of ``R = Ry(pitch) Rx(roll) Rz(yaw)``, with the roll in [-pi/2, pi/2]."""
    roll = torch.atan2(-R[..., 1, 2], torch.linalg.vector_norm(R[..., 1, :2], dim=-1))
    pitch = torch.atan2(R[..., 0, 2], R[..., 2, 2])
    yaw = torch.atan2(R[..., 1, 0], R[..., 1, 1])
    return torch.stack((pitch, roll, yaw), -1)


def _rz(angle: Tensor) -> Tensor:
    c, s, o, i = angle.cos(), angle.sin(), torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack((c, -s, o, s, c, o, o, o, i), -1).reshape(*angle.shape, 3, 3)


def _axes_rate(angles: Tensor, rates: Tensor) -> Tensor:
    """The time derivative of :func:`angular_axes` along ``rates``, times ``rates``."""
    return (torch.func.jvp(angular_axes, (angles,), (rates,))[1] @ rates[..., None])[..., 0]


def _solve(axes: Tensor, b: Tensor) -> Tensor:
    """``axes^-1 b`` for 3 x 3 ``axes``, by the adjugate row by row so a non-finite row touches no other."""
    a0, a1, a2 = axes.unbind(-1)
    rows = torch.stack((torch.linalg.cross(a1, a2), torch.linalg.cross(a2, a0), torch.linalg.cross(a0, a1)), -2)
    return (rows * b[..., None, :]).sum(-1) / (a0 * rows[..., 0, :]).sum(-1, keepdim=True)


def rechart(q: Tensor, from_heading, to_heading, qd: Tensor | None = None, qdd: Tensor | None = None):
    """Posture ``q``, with optional rates ``qd`` and accelerations ``qdd``, moved from the chart of ``from_heading`` to
    the chart of ``to_heading``."""
    if qdd is not None and qd is None:
        raise ValueError("an acceleration needs its velocity")
    given = (q, qd, qdd)
    if isinstance(from_heading, (int, float)) and isinstance(to_heading, (int, float)) and from_heading == to_heading:
        return q if qd is None else tuple(x for x in given if x is not None)
    q = q.to(torch.float64)
    delta = (torch.as_tensor(from_heading, dtype=torch.float64, device=q.device)
             - torch.as_tensor(to_heading, dtype=torch.float64, device=q.device)).expand(q.shape[:-1])
    turn = _rz(delta)

    def turned(v):
        return (turn @ v[..., None])[..., 0]

    angles = q[..., 3:6]
    new_angles = trunk_angles(turn @ roma.euler_to_rotmat("YXZ", angles))
    out = [torch.cat((turned(q[..., :3]), new_angles, q[..., 6:]), -1)]
    if qd is not None:
        qd = qd.to(torch.float64)
        axes, new_axes = angular_axes(angles), angular_axes(new_angles)
        rates = qd[..., 3:6]
        new_rates = _solve(new_axes, turned((axes @ rates[..., None])[..., 0]))
        out.append(torch.cat((turned(qd[..., :3]), new_rates, qd[..., 6:]), -1))
        if qdd is not None:
            qdd = qdd.to(torch.float64)
            spin_rate = (axes @ qdd[..., 3:6, None])[..., 0] + _axes_rate(angles, rates)
            new_acc = _solve(new_axes, turned(spin_rate) - _axes_rate(new_angles, new_rates))
            out.append(torch.cat((turned(qdd[..., :3]), new_acc, qdd[..., 6:]), -1))
    out = [torch.where((delta == 0)[..., None], old, new.to(old.dtype)) for old, new in zip(given, out)]
    return out[0] if qd is None else tuple(out)


def to_room(q: Tensor, heading, qd: Tensor | None = None):
    """:func:`rechart` from the chart of ``heading`` to room coordinates (heading 0)."""
    return rechart(q, heading, 0.0, qd)


def from_room(q: Tensor, heading, qd: Tensor | None = None, qdd: Tensor | None = None):
    """:func:`rechart` from room coordinates (heading 0) to the chart of ``heading``."""
    return rechart(q, 0.0, heading, qd, qdd)
