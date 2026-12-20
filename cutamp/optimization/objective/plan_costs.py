"""A stepped plan's requirement weights, the straight lines that carry a step's checks between refreshes, and the plan's
preferences."""

import math

import torch
from curobo.types import JointState
from torch import Tensor

from cutamp.stepping.stance import UNIT_M, stance_heading
from cutamp.optimization.loop.step_refresh import PERTURBATION

GROWTH = 2.0  # the factor a violated requirement's weight grows by at each refresh
WEIGHT_CAP = 1e6  # a row's largest weight, in multiples of the weight it starts at


def _trunk_angles(q: Tensor, stance: Tensor, model, heading) -> tuple[Tensor, Tensor, Tensor]:
    """The base's pitch and roll in postures ``q`` and the mean heading of ``stance``, in the chart of ``heading``."""
    p = q[..., model.base_index("pitch")]
    r = q[..., model.base_index("roll")]
    return p, r, stance_heading(stance[..., 2].to(q)) - heading


def side_lean(q: Tensor, stance: Tensor, model, *, heading) -> Tensor:
    """The side lean ``[...]`` of postures ``q`` on ``stance`` from home's, positive toward the robot's left."""
    return side_lean_at(*_trunk_angles(q, stance, model, heading), model)


def side_lean_at(p: Tensor, r: Tensor, h: Tensor, model) -> Tensor:
    """:func:`side_lean` of the base's pitch ``p`` and roll ``r`` on the stance heading ``h``."""
    _, home_roll = model.home_lean
    return -h.sin() * r.cos() * p.sin() + h.cos() * -r.sin() + math.sin(home_roll)


def trunk_up(p: Tensor, r: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
    """The trunk's up axis's part along the stance heading ``h`` and its vertical part, for base pitch ``p`` and roll
    ``r``."""
    return h.cos() * r.cos() * p.sin() - h.sin() * r.sin(), r.cos() * p.cos()


def forward_lean(q: Tensor, stance: Tensor, model, *, heading) -> Tensor:
    """The forward lean ``[...]`` in radians of postures ``q`` on ``stance`` from home's, positive for a bow."""
    home_pitch, _ = model.home_lean
    return torch.atan2(*trunk_up(*_trunk_angles(q, stance, model, heading))) - home_pitch


def joint_effort(world, q: Tensor, *, heading) -> Tensor:
    """``[n, H]``: the sum over non-base joints of (static torque / limit)² for postures ``q`` ``[n, H, dof]``."""
    torques = world.segment_torques
    rows = q.reshape(-1, q.shape[-1]).contiguous()
    rest = torch.zeros_like(rows)
    charts = torch.as_tensor(heading, dtype=q.dtype, device=q.device).expand(q.shape[:-1]).reshape(-1)
    tau = torques(JointState(position=rows, velocity=rest, acceleration=rest.clone(),
                             joint_names=list(world.model.joint_names)), heading=charts)
    return (tau[:, torques.limbs] / torques.effort[torques.limbs]).square().sum(-1).reshape(q.shape[:-1])


def plan_rank(off_centre: Tensor) -> Tensor:
    """Whole units of a plan's worst ``off_centre`` distance. At 0 the mass centre sits at its aim: the plan is
    centred, which a met plan must be."""
    return (off_centre / UNIT_M).floor()


def plan_score(likeness: Tensor, off_centre: Tensor) -> Tensor:
    """A plan's preferences as one number, smaller first: the whole units of its worst posture's ``likeness`` cost (one
    unit is one joint one of people's spreads off) and of its worst ``off_centre`` distance, added. These are the
    loss's own two preferences on the body, at the loss's own exchange rate."""
    return likeness.floor() + (off_centre / UNIT_M).floor()


def plan_missed(likeness: Tensor, rank: Tensor, level: float) -> Tensor:
    """1 where a plan is not met, else 0, the first key of the plan order. A plan is met when it is centred (``rank``
    0) and its worst posture's ``likeness`` cost is at or under people's ``level`` for its number of reaches. A key
    that is not a number is not met."""
    return (~((rank == 0) & (likeness <= level))).to(likeness)


def lines(values: Tensor, n: int, ticks_changed: Tensor, finite: Tensor) -> tuple[Tensor, Tensor]:
    """``(value [n, K], slope [n, K, c])``: each check's value on the particles' own rows of ``values`` and its slope
    per command from the perturbed copies, zero where a tick count changed or a value is not finite."""
    sets, trusted = values.reshape(-1, n, values.shape[-1]), finite.reshape(-1, n)
    slope = ((sets[1:] - sets[:1]) / PERTURBATION).permute(1, 2, 0)
    keep = (~ticks_changed & trusted[1:].T & trusted[:1].T)[:, None] & slope.isfinite()
    return sets[0].nan_to_num(0.0, posinf=0.0, neginf=0.0), torch.where(keep, slope, 0.0)


def start_weight(cost_type: str, name: str, reducer) -> float:
    """The weight a row starts at: its configured multiplier, else 1."""
    multiplier = reducer._get_multiplier(cost_type, name)
    return 1.0 if multiplier is None else multiplier


class RequirementWeights:
    """A weight per particle and row for every requirement, in tensors written in place for a recorded Adam step."""

    def __init__(self, reducer, checker):
        self.reducer, self.checker = reducer, checker
        self.weight, self.start, self.violated = {}, {}, {}

    def apply(self, cost: dict) -> None:
        """Writes the weights into ``cost`` and records which rows are violated."""
        for cost_type, entry in cost.items():
            if entry["type"] != "constraint":
                continue
            entry["weights"] = weights = {}
            for name, values in entry["values"].items():
                key = (cost_type, name)
                if key not in self.weight or self.weight[key].shape != values.shape:
                    self.start[key] = start_weight(cost_type, name, self.reducer)
                    self.weight[key] = torch.full_like(values.detach(), self.start[key])
                tolerance = self.checker.get_tol(cost_type, name)
                violated = (values.detach() - tolerance / 2).clamp_min(0) > 0
                if key in self.violated and self.violated[key].shape == violated.shape:
                    self.violated[key].copy_(violated)
                else:
                    self.violated[key] = violated
                weights[name] = self.weight[key]

    def grow(self) -> None:
        """Multiplies the violated rows' weights by ``GROWTH``, up to their cap."""
        for key, violated in self.violated.items():
            cap = WEIGHT_CAP * self.start[key]
            self.weight[key].copy_(torch.where(violated, self.weight[key] * GROWTH, self.weight[key]).clamp_max(cap))

    @torch.no_grad()
    def total_at_start(self, cost: dict) -> Tensor:
        """The reducer's total ``[n]`` of ``cost`` with every requirement row at the weight it started at."""
        return self.reducer({kind: {**entry, "weights": {name: self.start[(kind, name)] for name in entry["values"]}}
                             if entry["type"] == "constraint" else entry for kind, entry in cost.items()})
