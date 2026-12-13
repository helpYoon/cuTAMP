"""Where cuRobo's RRT looks for a path between two postures: near a curve between them, with the arms first.

cuRobo's RRT draws each sample uniformly over every joint's limits, the trunk and legs included, and joins the two
postures through one such sample, so its path swings the whole body (soles a median 0.5 to 0.7 m off the stance)
and trajopt, which starts from it, keeps part of the swing. :func:`near_line_samples` pulls each uniform
sample toward the line::

    sample_j = line_j + a * c_j * (uniform_j - line_j)

``a`` widens the draw from 1 / max_iterations at the RRT's first step to 1 at its last nominal one, so the search
leaves the line only as far as it has to. ``c_j`` (:func:`sole_shares`) is joint j's share of the uniform spread:
1 for a joint that moves no sole (the arms), and for the others what moves a sole by the sole's width over the
joint's whole range, the distance at which a displaced sole can stop overlapping its own stance footprint.

The line is the straight one in joint space unless the planning call gives a curve. On the straight line the trunk
and leg joints all move in proportion, which holds no sole: a foot dipped 5 to 62 mm under the floor on four
recorded arm motions, and the RRT's own check refused 21 to 24 of every 24 samples drawn around it for hitting the
floor. The motion stage gives its direct path (``motion_solver._direct_supported_path``, whose leg and base joints
hold both soles on the stance): 17 to 24 of 24 first-step samples around it passed. The feet of the returned path
are still held by trajopt's sole tracking and the balance gate, not by the RRT.
"""

import torch
from curobo.types import JointState

from cutamp.robots.model import RobotModel
from cutamp.utils.common import sole_matrices


def near_line_samples(uniform: torch.Tensor, starts: torch.Tensor, goals: torch.Tensor, step: int,
                      shares: torch.Tensor, lows: torch.Tensor, highs: torch.Tensor,
                      max_iterations: int, curve: torch.Tensor | None = None) -> torch.Tensor:
    """cuRobo's ``uniform`` samples ``[B, S, D]`` (inside ``lows``, ``highs`` ``[D]``) of the RRT's growth step
    ``step`` (from 0), pulled toward each lane's own line from ``starts`` to ``goals`` (``[B, D]``) by ``shares``
    ``[D]``, or, where given, toward ``curve`` (``[K, D]`` postures from the start to the goal, every lane's; a row
    outside the limits counts as the limit). A sample's point on the line is the fraction of the way its own first
    coordinate lies between that joint's limits (on the curve, that fraction of the way along its rows): cuRobo's
    sample sequence has no spare coordinate, and this keeps it the only random source, so same-seed runs repeat.
    Every result lies between two points inside the limits, so inside them."""
    u = (uniform[..., :1] - lows[0]) / (highs[0] - lows[0])
    if curve is None:
        line = starts[:, None] + u * (goals - starts)[:, None]
    else:
        curve = torch.minimum(torch.maximum(curve.to(uniform), lows), highs)
        x = u.squeeze(-1) * (len(curve) - 1)
        k = x.floor().long().clamp(max=len(curve) - 2)
        line = torch.lerp(curve[k], curve[k + 1], (x - k)[..., None])
    a = min(1.0, (step + 1) / max_iterations)
    return line + a * shares * (uniform - line)


def sole_shares(kinematics, model: RobotModel, lows: torch.Tensor, highs: torch.Tensor) -> torch.Tensor:
    """``[D]``: each joint's share ``min(1, W / (lever * range))`` of the uniform spread. ``lever`` is how far a unit
    move of the joint (1 rad, or 1 m of the trunk's position) moves the farthest corner of either sole at
    ``model.home`` (the corners of ``model.sole_box``, so a joint that only turns a sole counts), ``range`` the
    joint's ``highs - lows``, and ``W`` the sole's width. ``kinematics`` is a cuRobo Kinematics in the model's joint
    order whose tool frames include the soles."""
    names = list(kinematics.joint_names)
    home = torch.tensor(model.home, device=lows.device, dtype=lows.dtype)
    length, width = model.sole_box
    box = torch.tensor([[x * length / 2, y * width / 2, 0.0] for x in (-1, 1) for y in (-1, 1)],
                       device=lows.device, dtype=lows.dtype)
    delta = 1e-3
    q = home + delta * torch.cat([torch.zeros_like(home)[None], torch.eye(len(home)).to(home)])  # home, then a row a joint
    poses = kinematics.compute_kinematics(JointState.from_position(q, joint_names=names)).tool_poses
    soles = sole_matrices(poses, model.sole_frames, len(q)).to(box)  # [D + 1, 2, 4, 4]
    corners = (soles[..., None, :3, 3] + box @ soles[..., :3, :3].transpose(-1, -2)).flatten(1, 2)  # [D + 1, 8, 3]
    lever = (corners[1:] - corners[:1]).norm(dim=-1).amax(dim=-1) / delta
    return (width / (lever * (highs - lows)).clamp_min(1e-12)).clamp(max=1.0)
