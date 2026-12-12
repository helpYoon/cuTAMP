"""The weights of the requirements a stepped plan keeps as costs (Eq. 10's w_r, grown for violated requirements), the
straight lines that carry a step's checks between refreshes, and the plan's preferences."""

import math

import torch
from curobo.types import JointState
from torch import Tensor

from cutamp.stepping.stance import UNIT_M, UNIT_RAD, stance_heading
from cutamp.optimization.loop.step_refresh import PERTURBATION

GROWTH = 2.0  # a violated requirement's weight at each refresh
WEIGHT_CAP = 1e6  # times the weight a row starts at
RANK_BASE = 4096.0  # one unit of side lean outranks this many units of off centre


def _trunk_angles(q: Tensor, stance: Tensor, model, heading) -> tuple[Tensor, Tensor, Tensor]:
    """The base's own pitch and roll in postures ``q`` (each in the chart of ``heading``) and the mean heading of
    ``stance`` (:func:`stance_heading`) seen from that chart: the "world" below is the chart's.

    With R = Ry(pitch) Rx(roll) Rz(yaw) (:func:`~cutamp.robots.model.trunk_pose_from_q`) the trunk's up axis in the
    world is R e_z = (sin p cos r, -sin r, cos p cos r): the base's yaw does not turn it, and its pitch and roll are
    about world axes, not the heading's. Home standing on a stance turned to heading h has its up axis turned by
    Rz(h), so in that heading's frame it keeps home's own parts: sin p0 cos r0 forward, -sin r0 to the left, cos p0
    cos r0 up (p0, r0: ``model.home_lean``). The leans are measured from it (:func:`side_lean`,
    :func:`forward_lean`)."""
    p = q[..., model.joint_names.index("base_j_pitch")]
    r = q[..., model.joint_names.index("base_j_roll")]
    return p, r, stance_heading(stance[..., 2].to(q)) - heading


def side_lean(q: Tensor, stance: Tensor, model, *, heading) -> Tensor:
    """The side lean ``[...]`` of postures ``q`` ``[..., dof]`` (each in the chart of ``heading``, ``[...]`` or a
    number) on ``stance`` ``[..., 2, 3]`` (each sole's x, y, yaw),
    measured from home's: the part of the trunk's up axis along the left of the two soles' mean heading, less the part
    of home's up axis turned to that heading (+ sin of home's roll; :func:`_trunk_angles`). A sine where home stands
    upright; 0 at home on a stance of any heading. Positive toward the robot's left."""
    p, r, h = _trunk_angles(q, stance, model, heading)
    _, home_roll = model.home_lean
    return -h.sin() * r.cos() * p.sin() + h.cos() * -r.sin() + math.sin(home_roll)


def forward_lean(q: Tensor, stance: Tensor, model, *, heading) -> Tensor:
    """The forward lean ``[...]`` in radians of postures ``q`` (each in the chart of ``heading``), measured from
    home's: the trunk's up axis tipped along the two soles'
    mean heading, the angle of its part along the heading over its vertical part, less that angle of home's up axis
    turned to that heading, which is home's pitch (:func:`_trunk_angles`). 0 at home on a stance of any heading.
    Positive forward (a bow), negative leaning back. An angle, not a sine as :func:`side_lean`'s: a sine is 0 again
    with the trunk upside down, and past 90 degrees its slope points there (blocks folded a place 120 degrees back
    on it)."""
    p, r, h = _trunk_angles(q, stance, model, heading)
    home_pitch, _ = model.home_lean
    return torch.atan2(h.cos() * r.cos() * p.sin() - h.sin() * r.sin(), r.cos() * p.cos()) - home_pitch


def joint_effort(world, q: Tensor, *, heading) -> Tensor:
    """Joint effort ``[n, H]`` of postures ``q`` ``[n, H, dof]`` (each in the chart of ``heading``, ``[n, H]`` or a
    number): at rest, each joint outside the base its torque
    (``world.segment_torques``) over its limit, squared, summed. The torque model gives no gradient, so where ``q``
    requires one the value carries its slope by central differences of ``h`` on every joint, all ``1 + 2 dof`` rows of
    every posture in one call."""
    torques, dof, h = world.segment_torques, q.shape[-1], 1e-3
    joints = torques.limbs
    flat = q.detach().reshape(-1, dof)
    rows = flat
    charts = torch.as_tensor(heading, dtype=q.dtype, device=q.device).expand(q.shape[:-1]).reshape(-1)
    if q.requires_grad:
        nudge = torch.eye(dof, device=q.device, dtype=q.dtype) * h
        rows = torch.cat((flat, (flat[:, None] + nudge).flatten(0, 1), (flat[:, None] - nudge).flatten(0, 1)))
        charts = torch.cat((charts, charts.repeat_interleave(dof).repeat(2)))
    rows = rows.contiguous()
    rest = torch.zeros_like(rows)
    tau = torques(JointState(position=rows, velocity=rest, acceleration=rest.clone(),
                             joint_names=list(world.model.joint_names)), heading=charts)
    effort = (tau[:, joints] / torques.effort[joints]).square().sum(-1)
    value = effort[:len(flat)].reshape(q.shape[:-1])
    if not q.requires_grad:
        return value
    up, down = effort[len(flat):].reshape(2, *q.shape)
    slope = (up - down) / (2 * h)
    return value.detach() + ((q - q.detach()) * slope).sum(-1)


def plan_rank(lean: Tensor, off_centre: Tensor) -> Tensor:
    """Whole units of a plan's worst side ``lean`` (radians), then of its worst ``off_centre`` (metres), in strict
    order, smaller first: 0 where both are under one unit, which is what ends the Adam loop
    (:meth:`cutamp.optimization.loop.adam_loop._EarlyStop.should_stop`), and, after the human posture cost and the
    :func:`plan_score`, the third key of the order a plan's valid rows are tried in
    (:attr:`cutamp.optimization.loop.plan_result.PlanRow.order`)."""
    return (lean / UNIT_RAD).floor() * RANK_BASE + (off_centre / UNIT_M).floor().clamp(max=RANK_BASE - 1)


def plan_score(lean: Tensor, off_centre: Tensor, bow: Tensor) -> Tensor:
    """A plan's preferences as one number, smaller first: whole units of its worst side ``lean``, of its worst
    ``off_centre`` and of its worst forward lean ``bow`` (radians, metres, radians), added. It is the Adam loop's stop
    rule's measure and, after the human posture cost, the second key of the order a plan's valid rows are tried in
    (:attr:`cutamp.optimization.loop.plan_result.PlanRow.order`). Added, not in strict order: in a strict order one
    unit of an earlier preference outweighs any amount of a later one, and a plan folded 117 degrees back won on 15 mm
    of centring (blocks)."""
    return (lean / UNIT_RAD).floor() + (off_centre / UNIT_M).floor() + (bow / UNIT_RAD).floor()


def lines(values: Tensor, n: int, ticks_changed: Tensor, finite: Tensor) -> tuple[Tensor, Tensor]:
    """Each check's value and slope in the commands, from ``values`` ``[(1 + c) n, K]``: the ``K`` checks on the
    particles' own rows (set 0), then on each copy with command coordinate ``k`` perturbed by ``PERTURBATION`` (set
    ``k + 1``).

    Returns ``(value [n, K], slope [n, K, c])``: set 0 with entries not finite as zero, and each copy's change from it
    per ``PERTURBATION``, zero where that perturbation changed a tick count (``ticks_changed`` ``[n, c]``), where the
    particle's own row or the copy is not ``finite`` (``[(1 + c) n]``), or where the change is not finite."""
    sets, trusted = values.reshape(-1, n, values.shape[-1]), finite.reshape(-1, n)
    slope = ((sets[1:] - sets[:1]) / PERTURBATION).permute(1, 2, 0)
    keep = (~ticks_changed & trusted[1:].T & trusted[:1].T)[:, None] & slope.isfinite()
    return sets[0].nan_to_num(0.0, posinf=0.0, neginf=0.0), torch.where(keep, slope, 0.0)


def start_weight(cost_type: str, name: str, reducer) -> float:
    """The weight a row starts at: 0 for a pose-constraint row, one per unit for the rows measured in metres, else the
    configured multiplier (1 where there is none)."""
    if cost_type == "KinematicConstraint":
        return 0.0
    if (cost_type, name) in (("Motion", "self_collision"), ("Motion", "retract_self_collision")):
        return 1 / UNIT_M
    multiplier = reducer._get_multiplier(cost_type, name)
    return 1.0 if multiplier is None else multiplier


class RequirementWeights:
    """A weight per particle and row for every requirement in the cost. :meth:`apply` writes them into the cost and
    remembers which rows are violated; :meth:`grow` doubles the weights of those, once per refresh;
    :meth:`total_at_start` is the cost's total with every requirement at the weight it started at. A row's weight and
    its violated flags keep their tensors and are written in place: a recorded Adam step reads them at their
    addresses."""

    def __init__(self, reducer, checker):
        self.reducer, self.checker = reducer, checker
        self.weight, self.start, self.violated = {}, {}, {}

    def apply(self, cost: dict) -> None:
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
        for key, violated in self.violated.items():
            cap = WEIGHT_CAP * self.start[key]
            self.weight[key].copy_(torch.where(violated, self.weight[key] * GROWTH, self.weight[key]).clamp_max(cap))

    @torch.no_grad()
    def total_at_start(self, cost: dict) -> Tensor:
        """The reducer's total ``[n]`` of ``cost``, after :meth:`apply`, with every requirement row at the weight it
        started at and the entries that are not requirements as they are."""
        return self.reducer({kind: {**entry, "weights": {name: self.start[(kind, name)] for name in entry["values"]}}
                             if entry["type"] == "constraint" else entry for kind, entry in cost.items()})
