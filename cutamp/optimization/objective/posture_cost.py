"""The human posture cost: each joint's move from the standing posture, squared, times a weight fitted to human reach
data (``human_posture.json`` beside each robot's cuRobo YAML, :attr:`RobotModel.posture_weights`). All float64."""

from functools import lru_cache

import torch
from curobo.config_io import load_yaml

from cutamp.robots.model import RobotModel
from cutamp.stepping.stance import stance_heading


@lru_cache(maxsize=8)
def posture_scale(model: RobotModel, device) -> torch.Tensor:
    """``[dof]`` float64 on ``device``: ``1 / sqrt(weight)`` per joint. Cached on the model's identity (the dataclass
    is frozen with ``eq=False``), so a ``dataclasses.replace`` copy has its own."""
    return torch.tensor(model.posture_weights, dtype=torch.float64, device=device).rsqrt()


@lru_cache(maxsize=8)
def _home_mid_x(model: RobotModel) -> float:
    return float(load_yaml(str(model.cfg_path))["cutamp"]["home_mid_sole"][0])


def standing_posture(model: RobotModel, stances: torch.Tensor) -> torch.Tensor:
    """``[B, dof]``: home carried from the home stance (centre ``(home_mid_sole[0], 0)``, heading 0) to each of
    ``stances`` ``[B, 2, 3]`` (the soles' x, y, yaw). The stance's centre ``c`` is the mean of the soles' xy and its
    heading ``h`` is :func:`stance_heading` of their yaws. The base goes to ``(x, y) = c + R(h) (home_xy - c0)`` and
    ``yaw = home_yaw + h``; ``(pitch, roll) = (p0 cos h + r0 sin h, r0 cos h - p0 sin h)``; z and every other joint
    stay at home's.

    The shift and the turn are exact. The tilt is turned as a small-angle vector, first-order in the tilt: that is
    exact for both robots today (the T1's home lean is zero; the T2 stands only on its home stance, where h = 0)."""
    stances = stances.to(torch.float64)
    names = model.joint_names
    home = torch.tensor(model.home, dtype=torch.float64, device=stances.device)
    ix, iy, iz, ip, ir, iw = (names.index(f"base_j_{a}") for a in ("x", "y", "z", "pitch", "roll", "yaw"))
    mid_x = _home_mid_x(model)
    c = stances[..., :2].mean(1)
    h = stance_heading(stances[..., 2])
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
    """``[B, dof]``: ``q - standing``, the base yaw wrapped to [-pi, pi)."""
    d = q.to(torch.float64) - standing
    i = model.joint_names.index("base_j_yaw")
    d[:, i] = torch.remainder(d[:, i] + torch.pi, 2 * torch.pi) - torch.pi
    return d


def posture_cost(q: torch.Tensor, stances: torch.Tensor, model: RobotModel) -> torch.Tensor:
    """``[B]``: the sum over joints of ``weight * posture_offset ** 2``, ``q`` ``[B, dof]`` on ``stances`` ``[B, 2, 3]``."""
    d = posture_offset(q, standing_posture(model, stances), model)
    return (d ** 2 / posture_scale(model, d.device) ** 2).sum(-1)
