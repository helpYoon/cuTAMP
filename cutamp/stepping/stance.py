"""Sole command conventions and planar frame transforms, in meters and radians. A robot's range of step commands is
its model's (``RobotModel.step``)."""

import json
from functools import lru_cache

import torch

UNIT_M = 0.005  # m; the planner's position tolerance (default_constraint_to_tol pos_err): one unit of a length row
UNIT_RAD = 0.05  # rad; the planner's rotation tolerance (default_constraint_to_tol rot_err): one unit of an angle row
STEP_KIN_MARGIN = 0.03  # m; measured: the kinematic grid's error
STEP_LIFT = 0.025  # m; placeholder: the study's tested height of the swung sole in the lifted set


def planar(soles: torch.Tensor) -> torch.Tensor:
    """``[..., 3]``: the floor pose (x, y, yaw) of each sole matrix of ``soles`` ``[..., 4, 4]``."""
    return torch.cat((soles[..., :2, 3], torch.atan2(soles[..., 1, 0], soles[..., 0, 0]).unsqueeze(-1)), dim=-1)


def stance_heading(yaw: torch.Tensor) -> torch.Tensor:
    """``[...]``: the two soles' mean heading, of their yaws ``yaw`` ``[..., 2]``."""
    return torch.atan2(yaw.sin().mean(-1), yaw.cos().mean(-1))


def rel_pose(planted: torch.Tensor, sole: torch.Tensor) -> torch.Tensor:
    """``[N, 3]``: ``sole``'s floor pose (x, y, yaw) in ``planted``'s frame, yaw wrapped to [-pi, pi). Torch,
    differentiable."""
    d = sole[:, :2] - planted[:, :2]
    c, s = torch.cos(planted[:, 2]), torch.sin(planted[:, 2])
    yaw = sole[:, 2] - planted[:, 2]
    return torch.stack(
        [c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], torch.atan2(torch.sin(yaw), torch.cos(yaw))], -1
    )


def abs_pose(planted: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """``[N, 3]``: the pose ``c`` (in ``planted``'s frame) in the world; the inverse of :func:`rel_pose` up to the yaw's
    wrap. Torch, differentiable."""
    cs, sn = torch.cos(planted[:, 2]), torch.sin(planted[:, 2])
    return torch.stack(
        [
            planted[:, 0] + cs * c[:, 0] - sn * c[:, 1],
            planted[:, 1] + sn * c[:, 0] + cs * c[:, 1],
            planted[:, 2] + c[:, 2],
        ],
        -1,
    )

@lru_cache(maxsize=None)  # never evicted: a recorded constraint projection reads these at their addresses
def _base_reach(path, device, dtype):
    """``(center, radius, padding)``: each sole's base reach box, its centre and half sizes in that sole's frame
    ``[2, 2]``, and the base margin, from the reach file ``path``."""
    data = json.loads(path.read_text())
    reach = torch.tensor(data["sole_base_xy"], device=device, dtype=dtype)
    return reach.mean(-1), (reach[..., 1] - reach[..., 0]) * 0.5, data["base_margin"]


def stance_joint_limits(soles, lower, upper, model, *, heading):
    """Transport both leg reach boxes into the base's XY and intersect them for each stance ``soles`` ``[..., 2, 3]``
    (x, y, yaw in the world): the limits of a posture written in the chart of ``heading`` (``[...]`` or a number,
    :mod:`cutamp.stepping.chart`), whose base x and y run along that chart. The boxes are ``model``'s
    (``sole_base_reach.json`` in its ``asset_root``)."""
    from cutamp.stepping.chart import into_chart  # here: chart reads this module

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
