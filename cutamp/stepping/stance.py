"""Sole conventions and planar frame transforms, in meters and radians."""

import json
import math
from functools import lru_cache

import torch

UNIT_M = 0.005  # m, the planner's position tolerance and the unit of a length row.
UNIT_RAD = 0.05  # rad, the planner's rotation tolerance and the unit of an angle row.
STEP_KIN_MARGIN = 0.03  # m, the margin a landing keeps inside the kinematic set, the size of its grid's error.
STEP_LIFT = 0.025  # m, the swung sole's height in the lifted step set.


def planar(soles: torch.Tensor) -> torch.Tensor:
    """The floor pose (x, y, yaw) of each sole matrix in ``soles`` ``[..., 4, 4]``."""
    return torch.cat((soles[..., :2, 3], torch.atan2(soles[..., 1, 0], soles[..., 0, 0]).unsqueeze(-1)), dim=-1)


def stance_heading(yaw: torch.Tensor) -> torch.Tensor:
    """The two soles' mean heading from their yaws ``yaw`` ``[..., 2]``."""
    return torch.atan2(yaw.sin().mean(-1), yaw.cos().mean(-1))


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def atan2_wrap(a, xp=torch):
    """The angles ``a`` wrapped to (-pi, pi] with ``xp``'s arctan2, for torch or numpy."""
    return xp.arctan2(xp.sin(a), xp.cos(a))


def into_chart(planar: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    """The world floor pose ``planar`` in the chart of ``heading``, turned by ``-heading`` about the origin."""
    heading = torch.as_tensor(heading, dtype=planar.dtype, device=planar.device)
    c, s = heading.cos(), heading.sin()
    x, y = planar[..., 0], planar[..., 1]
    yaw = torch.where(heading == 0, planar[..., 2], wrap(planar[..., 2] - heading))
    return torch.stack((c * x + s * y, -s * x + c * y, yaw), -1)


def rel_pose(planted: torch.Tensor, sole: torch.Tensor) -> torch.Tensor:
    """``sole``'s floor pose ``[N, 3]`` in ``planted``'s frame, with the yaw wrapped."""
    d = sole[:, :2] - planted[:, :2]
    c, s = torch.cos(planted[:, 2]), torch.sin(planted[:, 2])
    yaw = sole[:, 2] - planted[:, 2]
    return torch.stack(
        [c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], atan2_wrap(yaw)], -1
    )


def abs_pose(planted: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """The world pose of ``c``, given in ``planted``'s frame, the inverse of :func:`rel_pose` up to the yaw's wrap."""
    cs, sn = torch.cos(planted[:, 2]), torch.sin(planted[:, 2])
    return torch.stack(
        [
            planted[:, 0] + cs * c[:, 0] - sn * c[:, 1],
            planted[:, 1] + sn * c[:, 0] + cs * c[:, 1],
            planted[:, 2] + c[:, 2],
        ],
        -1,
    )

@lru_cache(maxsize=None)  # never evicted, so the tensors keep the addresses a recorded projection reads
def _base_reach(path, device, dtype):
    """Each sole's base reach box centre and half sizes in its own frame, and the base margin, read from ``path``."""
    data = json.loads(path.read_text())
    reach = torch.tensor(data["sole_base_xy"], device=device, dtype=dtype)
    return reach.mean(-1), (reach[..., 1] - reach[..., 0]) * 0.5, data["base_margin"]


def stance_joint_limits(soles, lower, upper, model, *, heading):
    """The joint limits of a posture in the chart of ``heading`` on ``soles``, its base x, y box the two legs' reach
    boxes intersected."""
    center, radius, padding = _base_reach(model.asset_root / "sole_base_reach.json", soles.device, soles.dtype)
    soles = into_chart(soles, torch.as_tensor(heading, dtype=soles.dtype, device=soles.device)[..., None])
    yaw = soles[..., 2]
    c, s = yaw.cos(), yaw.sin()
    rot = torch.stack((c, -s, s, c), -1).reshape(*yaw.shape, 2, 2)
    xy = soles[..., :2] + (rot @ center.unsqueeze(-1)).squeeze(-1)
    extents = (rot.abs() @ radius.unsqueeze(-1)).squeeze(-1)
    lo = (1000 * ((xy - extents).amax(-2) - padding)).floor() / 1000
    hi = (1000 * ((xy + extents).amin(-2) + padding)).ceil() / 1000
    leading = soles.shape[:-2]
    return torch.cat((lo, lower[2:].expand(*leading, -1)), -1), torch.cat((hi, upper[2:].expand(*leading, -1)), -1)
