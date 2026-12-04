"""The inputs and outputs of a plan's optimization, and the judging of its final candidates into rows
(:func:`final_rows`)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from cutamp.domain.constraints import FunctionalStability, KinematicConstraint, NoLeanBack, StepCommand, StepTests
from cutamp.optimization.loop.step_refresh import _each
from cutamp.optimization.objective.balance import functional_region_planes, margin_from_support_planes
from cutamp.optimization.objective.judging import all_satisfied
from cutamp.optimization.objective.posture_cost import posture_cost
from cutamp.robots.model import hip_height_percent
from cutamp.stepping.step_validation import StepStateAdapter

if TYPE_CHECKING:
    from cutamp.stepping.landing_predictor import LandingState


@dataclass
class PlanInputs:
    """An optional observed landing state, with its controller history and dynamics context, to plan the steps from."""

    initial_state: LandingState | None = None


@dataclass
class PlanRow:
    index: int
    particle: dict
    soft_cost: float
    metrics: dict
    motion_plan: object | None = None
    evidence: Callable[[], dict] | None = None
    # (adapter, the row's saved refresh), for the arm-motion check; the adapter is None on a robot that cannot step.
    motion_inputs: tuple | None = None

    @property
    def max_center_distance_m(self) -> float:
        """Worst planned pick/place CoM distance to the physical support centroid, in meters."""
        return max(self.metrics["com_center_distances_m"])

    @property
    def order(self) -> tuple[float, float, float, float]:
        """The arm-motion check's order of valid rows, smaller first (the user, 2026-11-30): score, human_cost, rank,
        joint_effort. The summed score (``plan_score``) comes first: it keeps a deep fold from winning on centring."""
        return self.metrics["score"], self.metrics["human_cost"], self.metrics["rank"], self.metrics["joint_effort"]


@dataclass
class PlanResult:
    """Rows that passed final same-particle checks, even if no requested motion connected."""

    rows: list[PlanRow]
    endpoint_ok: torch.Tensor | None
    status: str
    reason: str | None = None
    diagnostics: dict = field(default_factory=dict)


def furthest_endpoint(endpoint_ok):
    """Largest number of consecutive manipulation endpoints reached on a single row."""
    if endpoint_ok is None:
        return None
    flags = torch.as_tensor(endpoint_ok)
    if flags.dtype != torch.bool or flags.ndim != 2:
        raise ValueError("Endpoint feedback must be a [particles, manipulations] Boolean mask")
    if flags.shape[0] == 0:
        return None
    return int(flags.long().cumprod(dim=1).sum(dim=1).amax())


def _take(value, i, device):
    """Detach a selected trajectory, retaining its batch axis and metadata."""
    return _each(value, lambda x: x[i : i + 1].detach().to(device))


def _evidence(adapter, predictions):
    from cutamp.stepping.step_validation import model_step_record

    def render():
        gaps = {}
        for j, (start, commands, pred, preparation) in predictions.items():
            gaps[str(j)] = []
            for k, step in enumerate(pred.steps):
                gaps[str(j)].append(model_step_record(adapter, start, step, commands[:, k], preparation=preparation))
                start, preparation = step.terminal, None
        return gaps

    return render


def _endpoints(plan, masks, n):
    """``[n, gaps]`` bool: each pick or place's requirements met, as today's stepped route attributes them, with
    the balance row, the retract sole rows on their gap, each ``gap{j}_`` command row on gap ``j`` and the refresh
    tests on every gap."""
    ep = torch.ones(n, len(plan.groups), dtype=torch.bool, device=plan.incoming.device)
    retracts = [name for name, _, _ in plan.cost_function.retract_info]
    for key, value in masks[KinematicConstraint.type].items():
        if key.startswith("retract_sole_"):
            value = value.reshape(n, len(retracts), 2).all(-1)
            for r, name in enumerate(retracts):
                ep[:, plan.gap_of[name]] &= value[:, r]
            continue
        if key.startswith("sole_"):
            value = value.reshape(n, len(plan.groups), 2).all(-1)
        ep &= value
    for key, value in masks[StepCommand.type].items():
        ep[:, int(key[len("gap"):key.index("_")])] &= value.reshape(n, -1).all(1)
    ep &= masks[StepTests.type]["refresh_tests"][:, None]
    ep &= masks[NoLeanBack.type]["lean_back"][:, None]
    m, retract_index, placed_count = -1, 0, {}
    timeline = [op for op in plan.arm_skeleton if op.operator.metadata.action_type in ("pick", "place", "retract")]
    for t, op in enumerate(timeline):
        kind = op.operator.metadata.action_type
        if kind != "retract":
            m += 1
            for key in ("joint_limit", "self_collision"):
                ep[:, m] &= masks["Motion"][key][:, m]
        else:
            for key in ("retract_joint_limit", "retract_self_collision"):
                ep[:, m] &= masks["Motion"][key][:, retract_index]
            retract_index += 1
        if kind == "place":
            surface = op.arg("surface")
            k = placed_count.get(surface, 0)
            for suffix in ("_in_xy", "_support"):
                ep[:, m] &= masks["StablePlacement"][surface + suffix][:, k]
            placed_count[surface] = k + 1
        ep[:, m] &= masks["Collision"][f"{t}_movables"][:, 0] & masks["Collision"]["robot_to_world"][:, t]
        ep[:, m] &= masks[FunctionalStability.type][op.arg("q_retract" if kind == "retract" else "q")]
    return ep


def _gap_records(plan, particles, i):
    """Per pick or place, row ``i``: its order as the proposal wrote it, its commands, and from the last refresh
    the pair it stands on and its final landing errors (a gap without steps stands on the pair before it)."""
    records, before = [], plan.incoming[i]
    for j, order in enumerate(plan.orders):
        record = {"order": order or "none", "commands": []}
        if j in plan.last:
            _, _, prediction, _ = plan.last[j]
            before = prediction.steps[-1].achieved[i]
            record.update(commands=particles[plan.command_names[j]][i].tolist(),
                          final_xy_error_m=prediction.final_xy_error[i].tolist(),
                          final_yaw_error_deg=prediction.final_yaw_error[i].rad2deg().tolist())
        record["achieved"] = before.tolist()
        records.append(record)
    return records


def final_rows(plan, particles: dict, reducer, checker) -> PlanResult:
    """The rows ``plan`` (a ``PlanOptimization``) hands to the motion stage, after the loop's last refresh: one
    evaluation without a gradient, one :class:`PlanRow` per particle the checker passes, its report with the side
    lean, joint effort and human posture cost of each pick and place and its place among valid rows
    (:attr:`PlanRow.order`). ``human_costs``: per pick and place posture (those of ``plan.gap_of`` that hold the hand
    on a target), its :func:`~cutamp.optimization.objective.posture_cost.posture_cost` on its own stance
    (``plan.stance_table``); ``human_cost``: their maximum. Each row's ``motion_inputs`` is the adapter and the row's
    saved refresh, for the motion stage; it stays out of ``diagnostics``. A robot that cannot step has no stepping
    model, so no adapter: its rows' ``motion_inputs`` are ``(None, {})`` (no steps, so nothing saved), they have no
    ``evidence``, and their reports leave out the stepping model's ``deployment_sha256``, ``checkpoint_sha256``,
    ``normalized_dynamics`` and ``step_lag``."""
    n = len(particles["left_q0"])
    sole_box = plan.world.model.sole_box
    with torch.no_grad():
        rollout = plan.rollout(particles)
        costs = plan(rollout, particles)
        masks = checker.get_full_mask(costs)
        passed = all_satisfied(masks)
        soft = reducer.soft_costs(costs)
        published = costs["soft"]  # the cost's per-posture values (PlanOptimization.__call__)
        at_start = published["cost_at_start_weights"]  # the weights grow; reported at their start
        ep = _endpoints(plan, masks, n)
        # Each posture's mass centre inside its stance's functional stability region, at its own hip height.
        q = torch.stack([particles[name] for name in rollout["conf_params"]], 1)
        margin = margin_from_support_planes(rollout["com_xy"], *functional_region_planes(
            published["stances"], sole_box, hip_height_percent(plan.world.model, q)))
        center, bow, efforts = published["distance"], published["bow"], published["effort_per_posture"]
        lean = published["lean"].clamp(-1, 1).asin()
        rank, worst_effort = published["rank"], published["effort"]
        joints = range(len(plan.world.model.joint_names))
        arms = [*joints[plan.world.model.left_arm], *joints[plan.world.model.right_arm]]
        move = torch.stack([(particles[name] - start)[:, arms].abs().amax(-1)
                            for name, start in plan.start_postures.items()], 1).amax(1)
        # Each pick and place posture's human posture cost on its own stance, after the rollout's put-back.
        stances = plan.stance_table(particles)
        human = {name: posture_cost(particles[name], stances[name], plan.world.model).tolist()
                 for name in plan.gap_of if plan._holds_hand(name)}
    stepping = plan.world.model.can_step
    adapter = StepStateAdapter(plan.predictor, plan.world.model) if stepping else None
    rows = []
    # One copy of each of the last refresh's tensors to the host; each row's slice is cut there, not on the device.
    host = {j: _each(trace, lambda x: x.detach().to("cpu")) for j, trace in plan.last.items()}
    for i in torch.where(passed)[0].tolist():
        particle = {key: value[i].detach().clone() for key, value in particles.items()}
        margins = margin[i].tolist()
        human_costs = {name: costs[i] for name, costs in human.items()}
        report = dict(
            com_margins_m=margins,
            com_center_distances_m=center[i].tolist(),
            min_com_margin_m=min(margins),
            side_lean_rad=lean[i].tolist(),
            forward_lean_rad=bow[i].tolist(),
            joint_efforts=efforts[i].tolist(),
            joint_effort=float(worst_effort[i]),
            human_costs=human_costs,
            human_cost=max(human_costs.values()),
            rank=float(rank[i]),
            score=float(published["score"][i]),
            cost=float(at_start[i]),
            largest_arm_joint_move_rad=float(move[i]),
            gaps=_gap_records(plan, particles, i),
            model_feasible=True,
            sole_box_m=list(sole_box),
            com_center_weight=plan.config.com_center_weight,
            independent_motion="untested",
        )
        if stepping:
            report.update(
                deployment_sha256=plan.predictor.metadata["deployment_sha256"],
                checkpoint_sha256=plan.predictor.metadata["checkpoint_sha256"],
                normalized_dynamics=plan._dynamics[i].tolist(),
                step_lag=plan.config.step_lag if plan.config.step_lag is not None else plan.world.model.step.lag,
            )
        if plan.config.curobo_plan:
            report["motion_validation"] = "unattempted"
        saved = {j: _take(trace, i, "cpu") for j, trace in host.items()}
        rows.append(PlanRow(i, particle, float(soft[i]), report,
                            evidence=_evidence(adapter, saved) if stepping else None, motion_inputs=(adapter, saved)))
    if rows:
        return PlanResult(rows, ep, "model_feasible")
    best = int((ep.sum(1) * -1e6 + at_start.nan_to_num(1e6)).argmin())
    failures = [f"{kind}.{key}" for kind, items in masks.items() for key, mask in items.items()
                if not mask[best].all()]
    # How many particles fail each requirement, the requirements every particle meets left out.
    counts = {f"{kind}.{key}": int((~mask.reshape(n, -1).all(1)).sum()) for kind, items in masks.items()
              for key, mask in items.items()}
    return PlanResult(rows, ep, "unresolved", "no particle met all applicable constraints",
                      {"row": best, "failed_constraints": failures,
                       "failure_counts": {key: count for key, count in counts.items() if count}})
