"""The weights of the requirements a stepped plan keeps as costs, the straight lines that
carry a step's checks between refreshes, and the plan's preferences."""

import torch
from curobo.types import JointState
from torch import Tensor

from cutamp.stepping.stance import UNIT_M, UNIT_RAD, stance_heading
from cutamp.optimization.loop.step_refresh import NUDGE

GROWTH = 2.0  # a violated requirement's weight at each refresh
WEIGHT_CAP = 1e6  # times the weight a row starts at
RANK_BASE = 4096.0  # one unit of side lean outranks this many units of off centre


def _trunk_angles(q: Tensor, stance: Tensor, model) -> tuple[Tensor, Tensor, Tensor]:
    """The base's pitch and roll in postures ``q``, each less home's (``model.home_lean``: zero on the T1, the T2's
    trunk 0.05 rad back), and the mean heading of ``stance`` (:func:`stance_heading`). The difference is the lean
    from home's exactly only while the stance's heading is 0 and home's roll is 0, as on every model today
    (``RobotModel.home_lean`` says why)."""
    home_pitch, home_roll = model.home_lean
    p = q[..., model.joint_names.index("base_j_pitch")] - home_pitch
    r = q[..., model.joint_names.index("base_j_roll")] - home_roll
    return p, r, stance_heading(stance[..., 2].to(q))


def side_lean(q: Tensor, stance: Tensor, model) -> Tensor:
    """The sine of the side lean ``[...]`` of postures ``q`` ``[..., dof]`` on ``stance`` ``[..., 2, 3]`` (each sole's
    x, y, yaw), measured from home's: the trunk's own up axis (``base_j_pitch``, ``base_j_roll``, less home's) along the
    left of the two soles' mean heading. Positive toward the robot's left."""
    p, r, h = _trunk_angles(q, stance, model)
    return -h.sin() * r.cos() * p.sin() + h.cos() * -r.sin()


def forward_lean(q: Tensor, stance: Tensor, model) -> Tensor:
    """The forward lean ``[...]`` in radians, measured from home's: the trunk's up axis (the base's pitch and roll less
    home's) tipped along the two soles' mean heading, the angle of its part along the heading over its vertical part.
    Positive forward (a bow), negative leaning back. An angle, not a sine as :func:`side_lean`'s: a sine is 0 again
    with the trunk upside down, and past 90 degrees its slope points there (blocks_t1 folded a place 120 degrees back
    on it, 2026-11-25)."""
    p, r, h = _trunk_angles(q, stance, model)
    return torch.atan2(h.cos() * r.cos() * p.sin() - h.sin() * r.sin(), r.cos() * p.cos())


def joint_effort(world, q: Tensor) -> Tensor:
    """Joint effort ``[n, H]`` of postures ``q`` ``[n, H, dof]``: at rest, each joint outside the base its torque
    (``world.segment_torques``) over its limit, squared, summed. The torque model gives no gradient, so where ``q``
    requires one the value carries its slope by central differences of ``h`` on every joint, all ``1 + 2 dof`` rows of
    every posture in one call."""
    torques, dof, h = world.segment_torques, q.shape[-1], 1e-3
    joints = torques.limbs
    flat = q.detach().reshape(-1, dof)
    rows = flat
    if q.requires_grad:
        nudge = torch.eye(dof, device=q.device, dtype=q.dtype) * h
        rows = torch.cat((flat, (flat[:, None] + nudge).flatten(0, 1), (flat[:, None] - nudge).flatten(0, 1)))
    rows = rows.contiguous()
    rest = torch.zeros_like(rows)
    tau = torques(JointState(position=rows, velocity=rest, acceleration=rest.clone(),
                             joint_names=list(world.model.joint_names)))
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
    (:meth:`cutamp.optimization.loop.adam_loop._BestSnapshot.should_stop`), and, after the :func:`plan_score` and the
    human posture cost, the third key of the order a plan's valid rows are tried in
    (:attr:`cutamp.optimization.loop.plan_result.PlanRow.order`)."""
    return (lean / UNIT_RAD).floor() * RANK_BASE + (off_centre / UNIT_M).floor().clamp(max=RANK_BASE - 1)


def plan_score(lean: Tensor, off_centre: Tensor, bow: Tensor) -> Tensor:
    """A plan's preferences as one number, smaller first: whole units of its worst side ``lean``, of its worst
    ``off_centre`` and of its worst forward lean ``bow`` (radians, metres, radians), added. It is the Adam loop's stop
    rule's measure and the first key of the order a plan's valid rows are tried in
    (:attr:`cutamp.optimization.loop.plan_result.PlanRow.order`; the user, 2026-11-25 and again 2026-11-30): in a
    strict order one unit of an earlier preference outweighs any amount of a later one, and a plan folded 117 degrees
    back won on 15 mm of centring (blocks_t1, 2026-11-25)."""
    return (lean / UNIT_RAD).floor() + (off_centre / UNIT_M).floor() + (bow / UNIT_RAD).floor()


def lines(values: Tensor, n: int, ticks_changed: Tensor, finite: Tensor) -> tuple[Tensor, Tensor]:
    """Each check's value and slope in the commands, from ``values`` ``[(1 + c) n, K]``: the ``K`` checks on the
    particles' own rows (block 0), then on each copy with command number ``k`` nudged by ``NUDGE`` (block ``k + 1``).

    Returns ``(value [n, K], slope [n, K, c])``: block 0 with entries not finite as zero, and each copy's change from it
    per ``NUDGE``, zero where that nudge changed a tick count (``ticks_changed`` ``[n, c]``), where the particle's own
    row or the copy is not ``finite`` (``[(1 + c) n]``), or where the change is not finite."""
    blocks, trusted = values.reshape(-1, n, values.shape[-1]), finite.reshape(-1, n)
    slope = ((blocks[1:] - blocks[:1]) / NUDGE).permute(1, 2, 0)
    keep = (~ticks_changed & trusted[1:].T & trusted[:1].T)[:, None] & slope.isfinite()
    return blocks[0].nan_to_num(0.0, posinf=0.0, neginf=0.0), torch.where(keep, slope, 0.0)


def start_weight(cost_type: str, name: str, reducer) -> float:
    """The weight a row starts at: 0 for a held row, one per unit for the rows measured in metres, else the configured
    multiplier (1 where there is none)."""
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
                tolerance = self.checker._get_tol(cost_type, name)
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
