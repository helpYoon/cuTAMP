"""A plan optimization's result rows and the final judging of its particles into them."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from cutamp.domain.constraints import FunctionalStability, KinematicConstraint, NoLeanBack, StepCommand, StepTests
from cutamp.optimization.loop.step_refresh import _each
from cutamp.optimization.objective.balance import functional_region_planes, margin_from_support_planes
from cutamp.optimization.objective.judging import all_satisfied
from cutamp.robots.model import hip_height_percent
from cutamp.stepping.chart import chart_key, to_room
from cutamp.stepping.step_validation import model_step_record


@dataclass
class PlanRow:
    index: int
    particle: dict
    soft_cost: float
    metrics: dict
    motion_plan: object | None = None
    # (adapter, the row's saved refresh), for the arm-motion check and the model evidence.
    motion_inputs: tuple | None = None

    @property
    def max_center_distance_m(self) -> float:
        """Worst planned pick/place CoM distance to its reference's mass-centre place, in meters."""
        return max(self.metrics["com_center_distances_m"])

    @property
    def order(self) -> tuple[bool, float, float, float, float]:
        """The key the arm-motion check tries valid rows in, smaller first, as the Adam loop's record compares them:
        not met, score, human cost, rank, joint effort."""
        m = self.metrics
        return not m["met"], m["score"], m["human_cost"], m["rank"], m["joint_effort"]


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


def model_evidence(adapter, predictions) -> dict:
    """Per block of ``predictions``, the replay record of each of its predicted steps."""
    blocks = {}
    for j, (start, commands, pred, preparation) in predictions.items():
        blocks[str(j)] = []
        for k, step in enumerate(pred.steps):
            blocks[str(j)].append(model_step_record(adapter, start, step, commands[:, k], preparation=preparation))
            start, preparation = step.terminal, None
    return blocks


def _endpoints(plan, masks, n):
    """``[n, blocks]`` bool: whether each pick or place meets the requirements counted on its block."""
    ep = torch.ones(n, len(plan.groups), dtype=torch.bool, device=plan.incoming.device)
    retracts = plan.cost_function.retract_info
    for key, value in masks[KinematicConstraint.type].items():
        if key.startswith("retract_sole_"):
            value = value.reshape(n, len(retracts), 2).all(-1)
            for r, name in enumerate(retracts):
                ep[:, plan.block_of[name]] &= value[:, r]
            continue
        if key.startswith("sole_"):
            value = value.reshape(n, len(plan.groups), 2).all(-1)
        ep &= value
    for key, value in masks[StepCommand.type].items():
        ep[:, int(key[len("block"):key.index("_")])] &= value.reshape(n, -1).all(1)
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


def _block_records(plan, particles, i):
    """Per pick or place, row ``i``'s step order, commands, the pair it stands on and its final landing errors."""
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
    """Judge ``plan``'s particles after the last refresh into a :class:`PlanResult` of passing rows with their reports,
    or the failure reasons when none passes."""
    n = len(particles["left_q0"])
    sole_box = plan.world.model.sole_box
    with torch.no_grad():
        rollout = plan.rollout(particles)
        costs = plan(rollout, particles)
        masks = checker.get_full_mask(costs)
        passed = all_satisfied(masks)
        soft = reducer.soft_costs(costs)
        published = costs["soft"]  # the cost's per-posture values
        at_start = published["cost_at_start_weights"]  # the total cost at the starting weights
        ep = _endpoints(plan, masks, n)
        # Each posture's CoM margin inside its stance's functional stability region.
        margin = margin_from_support_planes(rollout["com_xy"], *functional_region_planes(
            published["stances"], sole_box, hip_height_percent(plan.world.model, rollout["confs"])))
        center, bow, efforts = published["distance"], published["bow"], published["effort_per_posture"]
        lean = published["lean"].clamp(-1, 1).asin()
        rank, worst_effort = published["rank"], published["effort"]
        # Each pick and place posture's human posture cost on its own stance, and its reference posture.
        human = {name: cost.tolist() for name, cost in published["human_costs"].items()}
        # Cloned, since the cost publishes views of the plan's kept references, which the next refresh rewrites.
        references = {name: posture.clone() for name, posture in published["reference_postures"].items()}
    rows = []
    # The last refresh's tensors, copied to the host once and sliced per row there.
    host = {j: _each(trace, lambda x: x.detach().to("cpu")) for j, trace in plan.last.items()}
    for i in torch.where(passed)[0].tolist():
        particle = {key: value[i].detach().clone() for key, value in particles.items()}
        margins = margin[i].tolist()
        human_costs = {name: costs[i] for name, costs in human.items()}
        report = dict(
            com_margins_m=margins,
            # Each pick and place posture's CoM distance from its reference's mass-centre place (not the support's
            # centre), and its side lean minus its reference's side lean (not absolute); forward lean is absolute.
            com_center_distances_m=center[i].tolist(),
            min_com_margin_m=min(margins),
            side_lean_rad=lean[i].tolist(),
            forward_lean_rad=bow[i].tolist(),
            joint_efforts=efforts[i].tolist(),
            joint_effort=float(worst_effort[i]),
            # The likeness cost (distance from the reference in units of people's spread), per posture and the worst.
            human_costs=human_costs,
            human_cost=max(human_costs.values()),
            # Each pick and place posture in room coordinates.
            postures={name: to_room(particle[name], particle[chart_key(name)]).tolist() for name in human_costs},
            reference_postures={name: to_room(references[name][i], particle[chart_key(name)]).tolist()
                                for name in human_costs},
            rank=float(rank[i]),
            score=float(published["score"][i]),
            # Met: centred (rank 0) and the worst posture's likeness at or under people's level for the plan's reaches.
            met=not bool(published["missed"][i]),
            people_level=plan.level,
            cost=float(at_start[i]),
            gaps=_block_records(plan, particles, i),
            model_feasible=True,
            sole_box_m=list(sole_box),
            deployment_sha256=plan.predictor.metadata["deployment_sha256"],
            checkpoint_sha256=plan.predictor.metadata["checkpoint_sha256"],
            step_lag=plan.world.model.step.lag,
        )
        if plan.config.curobo_plan:
            report["motion_validation"] = "unattempted"
        saved = {j: _take(trace, i, "cpu") for j, trace in host.items()}
        rows.append(PlanRow(i, particle, float(soft[i]), report, motion_inputs=(plan.adapter, saved)))
    if rows:
        return PlanResult(rows, ep, "model_feasible")
    best = int((ep.sum(1) * -1e6 + at_start.nan_to_num(1e6)).argmin())
    failures = [f"{kind}.{key}" for kind, items in masks.items() for key, mask in items.items()
                if not mask[best].all()]
    # How many particles fail each requirement.
    counts = {f"{kind}.{key}": int((~mask.reshape(n, -1).all(1)).sum()) for kind, items in masks.items()
              for key, mask in items.items()}
    return PlanResult(rows, ep, "unresolved", "no particle met all applicable constraints",
                      {"row": best, "failed_constraints": failures,
                       "failure_counts": {key: count for key, count in counts.items() if count}})
