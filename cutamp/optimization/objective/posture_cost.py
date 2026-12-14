"""The human posture cost: each joint's squared move from the standing posture, times its weight from the model."""

from functools import lru_cache

import torch

from cutamp.robots.model import RobotModel
from cutamp.stepping.chart import into_chart
from cutamp.stepping.stance import stance_heading, wrap


@lru_cache(maxsize=8)
def posture_scale(model: RobotModel, device) -> torch.Tensor:
    """``[dof]``: ``1 / sqrt(weight)`` per joint in float64 on ``device``, cached per model object."""
    return torch.tensor(model.posture_weights, dtype=torch.float64, device=device).rsqrt()


@lru_cache(maxsize=8)
def _home(model: RobotModel, device) -> torch.Tensor:
    """``[dof]``: the model's home in float64 on ``device``, cached so that a recorded Adam step copies nothing from
    the host."""
    return torch.tensor(model.home, dtype=torch.float64, device=device)


def standing_posture(model: RobotModel, stances: torch.Tensor, *, heading) -> torch.Tensor:
    """``[B, dof]``: home moved and turned onto each of ``stances`` ``[B, 2, 3]``, in the chart of ``heading``."""
    stances = stances.to(torch.float64)
    home = _home(model, stances.device)
    ix, iy, ip, ir, iw = (model.base_index(a) for a in ("x", "y", "pitch", "roll", "yaw"))
    mid_x = model.home_mid_x
    seen = into_chart(torch.cat((stances[..., :2].mean(1), stance_heading(stances[..., 2])[:, None]), -1), heading)
    c, h = seen[:, :2], seen[:, 2]
    ch, sh = h.cos(), h.sin()
    dx, dy = home[ix] - mid_x, home[iy]
    out = home.repeat(stances.shape[0], 1)
    out[:, ix] = c[:, 0] + ch * dx - sh * dy
    out[:, iy] = c[:, 1] + sh * dx + ch * dy
    out[:, iw] = home[iw] + h
    p0, r0 = home[ip], home[ir]
    out[:, ip] = p0 * ch + r0 * sh
    out[:, ir] = r0 * ch - p0 * sh
    return out


def posture_offset(q: torch.Tensor, standing: torch.Tensor, model: RobotModel) -> torch.Tensor:
    """``[B, dof]``: ``q - standing`` with the base yaw wrapped to [-pi, pi)."""
    d = q.to(torch.float64) - standing
    i = model.base_index("yaw")
    d[:, i] = wrap(d[:, i])
    return d


def posture_cost(q: torch.Tensor, stances: torch.Tensor, model: RobotModel, *, heading) -> torch.Tensor:
    """``[B]``: the sum over joints of ``weight * posture_offset ** 2`` for ``q`` ``[B, dof]`` on ``stances``."""
    d = posture_offset(q, standing_posture(model, stances, heading=heading), model)
    return (d ** 2 / posture_scale(model, d.device) ** 2).sum(-1)
