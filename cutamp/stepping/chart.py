"""The chart a posture's base numbers are written in.

On a robot with a heading joint (``RobotModel.heading_joint``, the T2) a posture's six base numbers (x, y, z, pitch,
roll, yaw) are the trunk's pose in the world frame turned by the posture's *chart heading* about the world's origin:
``world_from_trunk = Rz(heading) [x, y, z; Ry(pitch) Rx(roll) Rz(yaw)]``. The planner keeps each posture in the chart
of the stance it stands on (:func:`chart_heading`), so the posture cost's weights, the IK's step sharing and the base
limits lie along the robot's own forward and sideways whichever way it faces. Heading 0 is the world frame itself
("room coordinates"), which the step model, a run's recorded postures and the viewer read; a motion plan's arm
segments leave in their stance's chart, the heading saved beside them. A robot without the joint (the T1)
has every chart heading 0. This module owns the conversion; all of it is torch, batched over leading dimensions.
"""

from __future__ import annotations

import roma
import torch
from torch import Tensor

from cutamp.motion.floor_wrench import base_axes
from cutamp.stepping.stance import stance_heading

#: The chart heading of room coordinates: the world frame itself.
ROOM = 0.0


_KEY = "@heading"


def chart_key(name: str) -> str:
    """The particles' entry that holds posture ``name``'s chart heading ``[n]``, beside the posture itself, so
    whatever snapshots or restores the particles takes it along."""
    return name + _KEY


def room_postures(particles: dict, headings: bool = True) -> dict:
    """A copy of ``particles`` (a candidate's row or the whole batch) with every charted posture in room coordinates
    and its heading entry 0, or without ``headings`` dropped: what leaves the planner for a reader of room
    coordinates. The other entries are shared."""
    out = dict(particles)
    for key, heading in particles.items():
        if key.endswith(_KEY):
            out[key[:-len(_KEY)]] = to_room(particles[key[:-len(_KEY)]], heading)
            if headings:
                out[key] = torch.zeros_like(heading)
            else:
                del out[key]
    return out


def heading_of(model, particles: dict, name: str) -> Tensor:
    """``[...]``: the chart heading of posture ``name`` of ``particles`` (``[..., dof]``): its entry
    (:func:`chart_key`). On a robot without a heading joint there is one chart, 0, whether or not the particles
    carry the entry (a hand-built set need not)."""
    if model.heading_joint is None:
        return torch.zeros_like(particles[name][..., 0])
    return particles[chart_key(name)]


def charted(model, particles: dict, name: str, heading):
    """Posture ``name`` of ``particles`` in the chart of ``heading``, from the chart its own entry says it is in."""
    return rechart(particles[name], heading_of(model, particles, name), heading)


def chart_heading(model, stances: Tensor) -> Tensor:
    """``[...]``: the chart heading of a posture that stands on ``stances`` ``[..., 2, 3]`` (each sole's x, y, yaw):
    the soles' mean heading (:func:`~cutamp.stepping.stance.stance_heading`) where ``model`` has a heading joint,
    else 0."""
    h = stance_heading(stances[..., 2])
    return h if model.heading_joint is not None else torch.zeros_like(h)


def into_chart(planar: Tensor, heading: Tensor) -> Tensor:
    """``[..., 3]``: the floor pose ``planar`` (x, y, yaw in the world) in the chart of ``heading`` ``[...]``: turned
    by ``-heading`` about the world's origin, the yaw wrapped to [-pi, pi). At heading 0 the pose comes back as it
    was given, to the bit."""
    heading = torch.as_tensor(heading, dtype=planar.dtype, device=planar.device)
    c, s = heading.cos(), heading.sin()
    x, y = planar[..., 0], planar[..., 1]
    yaw = torch.remainder(planar[..., 2] - heading + torch.pi, 2 * torch.pi) - torch.pi
    yaw = torch.where(heading == 0, planar[..., 2], yaw)
    return torch.stack((c * x + s * y, -s * x + c * y, yaw), -1)


def angular_axes(angles: Tensor) -> Tensor:
    """The chart's axes of the base's serial pitch (y), roll (x), yaw (z) joints, as the columns of ``[..., 3, 3]``:
    the trunk's angular velocity is this times the three joints' rates."""
    return torch.stack(base_axes(angles[..., 0], angles[..., 1]), -1)


def trunk_angles(R: Tensor) -> Tensor:
    """``[..., 3]``: pitch, roll, yaw of the rotation ``R = Ry(pitch) Rx(roll) Rz(yaw)`` ``[..., 3, 3]``, the roll in
    [-pi/2, pi/2] (the model's joint box keeps it inside). atan2 avoids asin at the poles."""
    roll = torch.atan2(-R[..., 1, 2], torch.linalg.vector_norm(R[..., 1, :2], dim=-1))
    pitch = torch.atan2(R[..., 0, 2], R[..., 2, 2])
    yaw = torch.atan2(R[..., 1, 0], R[..., 1, 1])
    return torch.stack((pitch, roll, yaw), -1)


def _rz(angle: Tensor) -> Tensor:
    c, s, o, i = angle.cos(), angle.sin(), torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack((c, -s, o, s, c, o, o, o, i), -1).reshape(*angle.shape, 3, 3)


def _axes_rate(angles: Tensor, rates: Tensor) -> Tensor:
    """``[..., 3]``: the time derivative of :func:`angular_axes` along ``rates``, times ``rates``."""
    return (torch.func.jvp(angular_axes, (angles,), (rates,))[1] @ rates[..., None])[..., 0]


def _solve(axes: Tensor, b: Tensor) -> Tensor:
    """``axes^-1 b`` for the 3 x 3 ``axes`` ``[..., 3, 3]`` and ``b`` ``[..., 3]``, by the adjugate, elementwise: a
    row that is not finite stays so and touches no other (torch's batched solve raises on such a batch on the
    GPU)."""
    a0, a1, a2 = axes.unbind(-1)
    rows = torch.stack((torch.linalg.cross(a1, a2), torch.linalg.cross(a2, a0), torch.linalg.cross(a0, a1)), -2)
    return (rows * b[..., None, :]).sum(-1) / (a0 * rows[..., 0, :]).sum(-1, keepdim=True)


def rechart(q: Tensor, from_heading, to_heading, qd: Tensor | None = None, qdd: Tensor | None = None):
    """The posture ``q`` ``[..., dof]`` written in the chart of ``from_heading``, in the chart of ``to_heading`` (each
    ``[...]`` or a number, rad): the same trunk in the world, exactly. Its x, y are turned by ``from - to`` and its
    rotation becomes ``Rz(from - to) Ry(pitch) Rx(roll) Rz(yaw)``, read back as pitch, roll, yaw
    (:func:`trunk_angles`); z and every joint past the base are untouched. With ``qd`` (and ``qdd``) the base's
    velocity (and acceleration) are converted with it, the headings being constant in time, and the result is the
    tuple ``(q, qd)`` (or ``(q, qd, qdd)``). Computed in float64, returned in ``q``'s dtype; a row whose two headings
    are equal comes back as it was given, to the bit (two equal plain numbers: the very tensors given, with no work
    done). Rows are independent: a row that is not finite stays so and touches no other."""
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


def to_room(q: Tensor, heading, qd: Tensor | None = None, qdd: Tensor | None = None):
    """:func:`rechart` from the chart of ``heading`` to room coordinates (heading 0)."""
    return rechart(q, heading, 0.0, qd, qdd)


def from_room(q: Tensor, heading, qd: Tensor | None = None, qdd: Tensor | None = None):
    """:func:`rechart` from room coordinates (heading 0) to the chart of ``heading``."""
    return rechart(q, 0.0, heading, qd, qdd)
