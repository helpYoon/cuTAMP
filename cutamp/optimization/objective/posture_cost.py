"""The human posture cost: each joint's move from the standing posture, squared, times a weight fitted to human reach
data (``human_posture.json`` beside each robot's cuRobo YAML, :attr:`RobotModel.posture_weights`). All float64.

Research it rests on: Zhang, Kuo and Chaffin 1998 (J Biomech 31:1035) and Zhang and Chaffin 2000 (Ergonomics
43:1314), weighted least squares reproducing seated reaches with one weight per body segment; Zou et al. 2011 (Digital
Human Modeling symposium), a weighted joint displacement from a neutral posture, weights from human standing reaches;
Kaminski, Bock and Gentile 1995 (Exp Brain Res 106:457) and Mark et al. 1997 (JEP:HPP 23:1365), people reach with the
arm first and lean before the arm's limit; Sha and Thomas 2011 (arXiv:1108.1940), hand error alone is not how people
reach. The human data is this project's own measurement on BONES-SEED. No published weights for arm against trunk
were found: the weights are this project's own fit (builders/posture_weights/fit.py).
"""

from functools import lru_cache

import torch
from curobo.config_io import load_yaml

from cutamp.robots.model import RobotModel
from cutamp.stepping.chart import into_chart
from cutamp.stepping.stance import stance_heading


@lru_cache(maxsize=8)
def posture_scale(model: RobotModel, device) -> torch.Tensor:
    """``[dof]`` float64 on ``device``: ``1 / sqrt(weight)`` per joint. Cached on the model's identity (the dataclass
    is frozen with ``eq=False``), so a ``dataclasses.replace`` copy has its own."""
    return torch.tensor(model.posture_weights, dtype=torch.float64, device=device).rsqrt()


@lru_cache(maxsize=8)
def _home(model: RobotModel, device) -> torch.Tensor:
    """``[dof]`` float64 on ``device``: the model's home. Cached like :func:`posture_scale`, so a repeat call copies
    nothing from the host: the Adam loop's recorded step reads the cost, and a recording refuses such a copy."""
    return torch.tensor(model.home, dtype=torch.float64, device=device)


@lru_cache(maxsize=8)
def _home_mid_x(model: RobotModel) -> float:
    return float(load_yaml(str(model.cfg_path))["cutamp"]["home_mid_sole"][0])


def standing_posture(model: RobotModel, stances: torch.Tensor, *, heading) -> torch.Tensor:
    """``[B, dof]``: home carried from the home stance (centre ``(home_mid_sole[0], 0)``, heading 0) to each of
    ``stances`` ``[B, 2, 3]`` (the soles' x, y, yaw in the world), written in the chart of ``heading`` (``[B]`` or a
    number; :mod:`cutamp.stepping.chart`). The stance's centre ``c`` is the mean of the soles' xy and its heading
    ``h`` is :func:`stance_heading` of their yaws, both seen from the chart (:func:`~cutamp.stepping.chart.into_chart`):
    in the stance's own chart ``h`` is 0 and the posture is home moved to the stance. The base goes to ``(x, y) = c +
    R(h) (home_xy - c0)`` and ``yaw = home_yaw + h``; ``(pitch, roll) = (p0 cos h + r0 sin h, r0 cos h - p0 sin h)``;
    z and every other joint stay at home's.

    The shift and the turn are exact. The tilt is turned as a small-angle vector, first-order in the tilt: exact on
    the T1, whose home lean is zero, and at h = 0; on the T2 (home's trunk 0.05 rad back), over every heading, within
    1.7e-5 rad of home's turned up axis, its yaw within 6.3e-4 rad of the turned pose's (measured)."""
    stances = stances.to(torch.float64)
    names = model.joint_names
    home = _home(model, stances.device)
    ix, iy, iz, ip, ir, iw = (names.index(f"base_j_{a}") for a in ("x", "y", "z", "pitch", "roll", "yaw"))
    mid_x = _home_mid_x(model)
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
    """``[B, dof]``: ``q - standing``, the base yaw wrapped to [-pi, pi)."""
    d = q.to(torch.float64) - standing
    i = model.joint_names.index("base_j_yaw")
    d[:, i] = torch.remainder(d[:, i] + torch.pi, 2 * torch.pi) - torch.pi
    return d


def posture_cost(q: torch.Tensor, stances: torch.Tensor, model: RobotModel, *, heading) -> torch.Tensor:
    """``[B]``: the sum over joints of ``weight * posture_offset ** 2``, ``q`` ``[B, dof]`` (each in the chart of
    ``heading``, ``[B]`` or a number) on ``stances`` ``[B, 2, 3]``."""
    d = posture_offset(q, standing_posture(model, stances, heading=heading), model)
    return (d ** 2 / posture_scale(model, d.device) ** 2).sum(-1)
