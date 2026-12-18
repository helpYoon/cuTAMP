"""The grasp choice: each standing pick's grasps ordered by how far their pick postures are from people's."""

from time import monotonic
from typing import NamedTuple

import torch

from cutamp.optimization.ik.projection import settled_posture
from cutamp.optimization.objective.balance import hand_poses
from cutamp.optimization.objective.posture_lookup import likeness_cost, posture_reference
from cutamp.stepping.chart import chart_heading, from_room
from cutamp.stepping.stance import planar
from cutamp.utils.common import curobo_pose_error, grasp_7dof_to_mat4x4
from cutamp.utils.plan_structure import obj_from_tool


class GraspCosts(NamedTuple):
    """A pick's grasps, each costed by the posture the planner settles on for it."""

    cost: torch.Tensor
    """``[K]`` float64: the likeness cost of each grasp's pick posture to people's for its hand pose."""
    reached: torch.Tensor
    """``[K]`` bool: the hand reaches the grasp's target in that posture, within the planner's tolerances."""


def cost_grasps(world, picks, q0, stance, tol) -> list[GraspCosts]:
    """Return the :class:`GraspCosts` of each ``(obj_pose, arm, grasps)`` in ``picks``, solved in one IK call from
    ``q0`` on ``stance``."""
    k, arms, blocks = max(len(grasps) for _, _, grasps in picks), [arm for _, arm, _ in picks], []
    for obj_pose, arm, grasps in picks:
        block = obj_pose @ obj_from_tool(world, arm, grasp_7dof_to_mat4x4(grasps))
        # Each block is padded to k rows with copies of its last grasp, which are dropped at the end.
        blocks.append(torch.cat([block, block[-1:].expand(k - len(block), -1, -1)]))
    targets = torch.cat(blocks)
    stances = stance.expand(len(targets), 2, 3)
    heading = chart_heading(stances).to(q0)
    # The start is made contiguous because cuRobo's FK takes no stride-0 input.
    start = from_room(q0, heading[0]).expand(len(targets), -1).contiguous()
    ref = posture_reference(world, start, targets, arms, stances, heading=heading)
    q = settled_posture(world, ref.posture.to(q0), targets, arms, stances, heading=heading)
    pos, rot = curobo_pose_error(hand_poses(world, q, arms, heading=heading), targets)
    # The reference's costed columns and spread depend on the hand pose and stance alone, and the cost masks the idle
    # arm that q supplies, so the start's reference costs the settled posture.
    cost = likeness_cost(q, ref, world.model, arms)
    reached = tol.met(pos, rot)
    return [GraspCosts(c[:len(grasps)], r[:len(grasps)])
            for c, r, (_, _, grasps) in zip(cost.split(k), reached.split(k), picks)]


def deal(costs: GraspCosts, scores: torch.Tensor, cut: float, lifted: bool = False) -> tuple[torch.Tensor, dict]:
    """Return the pool indices the candidates take in turn, cheapest reached grasp first or every grasp by score when
    none is reached, and the record of counts and flags behind that order."""
    under = costs.reached & (costs.cost <= cut)
    record = {"reached": int(costs.reached.sum()), "under_cut": int(under.sum()), "cut_exceeded": False,
              "dealt": 0, "cut_lifted": False}
    if not record["reached"]:
        order = scores.argsort(descending=True, stable=True)
    else:
        kept = (under if record["under_cut"] else costs.reached).nonzero().flatten()
        order, record["cut_exceeded"] = kept[costs.cost[kept].argsort(stable=True)], not record["under_cut"]
        if lifted:
            left = costs.reached.clone()
            left[order] = False
            if left.any():
                rest = left.nonzero().flatten()
                order, record["cut_lifted"] = rest[costs.cost[rest].argsort(stable=True)], True
    record["dealt"] = len(order)
    return order, record


def standing_picks(groups) -> list[int]:
    """Return the indices into ``groups`` of the picks made from the standing stance on objects no place has moved."""
    picks, placed = [], set()
    for j, (steps, op) in enumerate(groups):
        if steps:  # from here on the robot stands where the candidate's steps take it
            break
        if op.operator.metadata.action_type == "place":
            placed.add(op.arg("obj"))
        elif op.arg("obj") not in placed:
            picks.append(j)
    return picks


def cost_key(obj, arm, stance, tol) -> tuple:
    """Return the ``world._grasp_costs`` key of ``arm``'s grasps of ``obj`` on ``stance``, including the tolerances
    the costs depend on, for the one model of the world whose cache it keys."""
    return obj, arm, stance.detach().cpu().numpy().tobytes(), tol.pos, tol.rot


def standing_costs(world, picks, tol) -> list[GraspCosts]:
    """Return :func:`cost_grasps` of each ``(obj, arm, grasps)`` in ``picks`` from ``world.q_init`` on the standing
    stance, cached per world in ``world._grasp_costs``."""
    stance = planar(world.stance_soles)
    keys = [cost_key(obj, arm, stance, tol) for obj, arm, _ in picks]
    new = {key: (world.get_object_pose(obj), arm, grasps)
           for key, (obj, arm, grasps) in zip(keys, picks) if key not in world._grasp_costs}
    if new:
        world._grasp_costs.update(zip(new, cost_grasps(world, list(new.values()), world.q_init, stance, tol)))
    return [world._grasp_costs[key] for key in keys]


def choose_grasps(groups, world, pools, tol, *, lift_cut=False) -> tuple[dict, dict]:
    """Return ``(orders, records)``: each standing pick's dealt grasp order by grasp parameter, and its choice record
    by ``"obj:arm"``."""
    orders, records, picks = {}, {}, [groups[j][1] for j in standing_picks(groups)]
    if not picks:
        return orders, records
    cut = world.model.require_cut()  # raises on a missing or stale cut record before any costing
    began = monotonic()
    each = [(op.arg("obj"), op.operator.metadata.arm, pools[op.arg("grasp")].grasps) for op in picks]
    for op, (obj, arm, _), costs in zip(picks, each, standing_costs(world, each, tol)):
        grasp = op.arg("grasp")
        # The first record's seconds include the shared IK solve.
        order, record = deal(costs, pools[grasp].scores, cut, lifted=lift_cut)
        given, gate, _, hand_checks = world.grasp_counts[(obj, arm)]
        orders[grasp] = order.to(pools[grasp].grasps.device)
        records[f"{obj}:{arm}"] = {"given": given, "gate": gate, "hand_checks": hand_checks, **record,
                                   "seconds": monotonic() - began}
        began = monotonic()
    return orders, records
