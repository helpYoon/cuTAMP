"""Samples for cuRobo's RRT drawn near a curve between two postures, the arms freer than the legs and trunk."""

import torch
from curobo.types import JointState

from cutamp.robots.model import RobotModel
from cutamp.task_planning.reachability import CORNER_SIGNS
from cutamp.utils.common import sole_matrices


def near_line_samples(uniform: torch.Tensor, step: int, shares: torch.Tensor, lows: torch.Tensor,
                      highs: torch.Tensor, max_iterations: int, curve: torch.Tensor) -> torch.Tensor:
    """Return cuRobo's ``uniform`` RRT samples of growth ``step`` pulled toward ``curve`` by each joint's ``shares``."""
    u = (uniform[..., :1] - lows[0]) / (highs[0] - lows[0])
    curve = torch.minimum(torch.maximum(curve.to(uniform), lows), highs)
    x = u.squeeze(-1) * (len(curve) - 1)
    k = x.floor().long().clamp(max=len(curve) - 2)
    line = torch.lerp(curve[k], curve[k + 1], (x - k)[..., None])
    a = min(1.0, (step + 1) / max_iterations)
    return line + a * shares * (uniform - line)


def sole_shares(kinematics, model: RobotModel, lows: torch.Tensor, highs: torch.Tensor) -> torch.Tensor:
    """Return each joint's share ``[D]`` of the uniform spread: the sole width over how far its whole range moves a
    sole corner, at most 1."""
    names = list(kinematics.joint_names)
    home = torch.tensor(model.home, device=lows.device, dtype=lows.dtype)
    length, width = model.sole_box
    box = torch.tensor([[x * length / 2, y * width / 2, 0.0] for x, y in CORNER_SIGNS],
                       device=lows.device, dtype=lows.dtype)
    delta = 1e-3
    q = home + delta * torch.cat([torch.zeros_like(home)[None], torch.eye(len(home)).to(home)])  # home, then one per joint
    poses = kinematics.compute_kinematics(JointState.from_position(q, joint_names=names)).tool_poses
    soles = sole_matrices(poses, model.sole_frames, len(q)).to(box)  # [D + 1, 2, 4, 4]
    corners = (soles[..., None, :3, 3] + box @ soles[..., :3, :3].transpose(-1, -2)).flatten(1, 2)  # [D + 1, 8, 3]
    lever = (corners[1:] - corners[:1]).norm(dim=-1).amax(dim=-1) / delta
    return (width / (lever * (highs - lows)).clamp_min(1e-12)).clamp(max=1.0)
