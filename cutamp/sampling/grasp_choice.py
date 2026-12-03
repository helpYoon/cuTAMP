"""The grasp choice: which of a pick's grasps the plan's candidates take.

A pick made from the standing stance is costed. Each of its usable grasps (``TAMPWorld.grasp_candidates``) has its pick
posture solved by the planner's own IK (:func:`~cutamp.optimization.ik.projection.settled_posture`) from the world's
starting posture, and that posture's human posture cost
(:func:`~cutamp.optimization.objective.posture_cost.posture_cost`) is the grasp's cost. The grasps the hand reaches
within the planner's tolerances, and whose cost is at most the robot's cut (``RobotModel.posture_cut``: the cost of the
farthest natural human reach), are dealt to the candidates in the order of their cost; where none is under the cut, as
in the T2's floor picks, all the reached ones are (:func:`deal`). Some grasps point
the hand where the arm cannot reach facing forward: the T2 picked a block in front of it with its trunk turned 84
degrees, and choosing grasps this way kept every posture's trunk turn under 15 degrees on three seeds (the what-if,
docs/superpowers/specs/assets/2026-11-29-t2-planner-wiring/tune/weighted_ik_whatif.py, ``GRASPS=human``). The built
planner, one run per seed (2026-11-30), keeps the T2's picks within 1.1 degrees, but its places turn up to 23.2 degrees
(seed 0's right-hand place, as at 61bf3d5; seeds 1 and 2 at most 7.8 and 12.0).

Only a pick made from the standing stance is costed, once per world (:func:`choose_grasps`); every other pick keeps
the score order. :func:`standing_picks` says which picks are costed and why the others are not.

The cut is lifted last (the user's ruling, 2026-11-30): natural grasp, then step, then awkward grasp. Only when the
plan search has run out of plans and none gave a motion does the planner try its plans once more with ``lift_cut``
(``cutamp.algorithm``), and a pick then deals the reached grasps the cut left out (:func:`deal`, ``lifted``).

Research it rests on (the design, docs/superpowers/specs/2026-11-30-human-posture-cost-design.md): Zhang, Kuo and
Chaffin 1998 (J Biomech 31:1035) and Zhang and Chaffin 2000 (Ergonomics 43:1314), weighted least squares reproducing
seated reaches with one weight per body segment; Zou et al. 2011 (Digital Human Modeling symposium), a weighted joint
displacement from a neutral posture, weights from human standing reaches; Kaminski, Bock and Gentile 1995 (Exp Brain
Res 106:457) and Mark et al. 1997 (JEP:HPP 23:1365), people reach with the arm first and lean before the arm's limit;
Sha and Thomas 2011 (arXiv:1108.1940), hand error alone is not how people reach. Only Sha and Thomas was read in full;
the other five were read as abstracts only. The human data is this project's own measurement on BONES-SEED
(docs/research_notes/human-reach-bones-seed/report.md). No published weights for arm against trunk were found: the
weights are this project's own fit (cutamp/scripts/fit_posture_weights.py).
"""

from time import monotonic
from typing import NamedTuple

import torch

from cutamp.optimization.ik.projection import settled_posture
from cutamp.optimization.objective.balance import hand_poses
from cutamp.optimization.objective.posture_cost import posture_cost
from cutamp.stepping.stance import planar
from cutamp.utils.common import curobo_pose_error, grasp_7dof_to_mat4x4


class GraspCosts(NamedTuple):
    """A pick's grasps, each costed by the posture the planner settles on for it."""

    cost: torch.Tensor
    """``[K]`` float64: the human posture cost of each grasp's pick posture."""
    reached: torch.Tensor
    """``[K]`` bool: the hand reaches the grasp's target in that posture, within the planner's tolerances."""


def cost_grasps(world, picks, q0, stance, tol) -> list[GraspCosts]:
    """The :class:`GraspCosts` of each of ``picks``, ``(obj_pose [4, 4], arm, grasps [K, 7])``: an object's pose, the
    arm picking it and that arm's grasps of it (G in the object frame), from the posture ``q0`` ``[dof]`` on ``stance``
    ``[2, 3]`` (the soles' x, y, yaw). All picks are solved in one call, because the IK takes the same time for any
    number of rows (two calls, one per hand, cost about 1.4 s each on 2026-12-01). The IK takes equal blocks of rows,
    one per arm, so a pick with fewer grasps has its block filled with copies of its last grasp, which are dropped.

    Each grasp's hand target is the object's pose times the grasp and the hand's tool frame in G, as
    :func:`~cutamp.utils.plan_structure.walk_targets` makes a pick's target. Its posture is the one the planner settles
    on (:func:`settled_posture`) on the full hand pose; the movables are not in that solve. A grasp is reached where
    the hand's position and rotation errors (:func:`curobo_pose_error`) are within ``tol.pos`` and ``tol.rot``
    (:class:`~cutamp.optimization.objective.judging.IKTol`, the constraint checker's own)."""
    k, arms, blocks = max(len(grasps) for _, _, grasps in picks), [arm for _, arm, _ in picks], []
    for obj_pose, arm, grasps in picks:
        block = obj_pose @ (grasp_7dof_to_mat4x4(grasps) @ world.tool_from_ee[world.tool_frame_for_arm(arm)])
        blocks.append(torch.cat([block, block[-1:].expand(k - len(block), -1, -1)]))
    targets = torch.cat(blocks)
    stances = stance.expand(len(targets), 2, 3)
    # cuRobo's FK takes no stride 0
    q = settled_posture(world, q0.expand(len(targets), -1).contiguous(), targets, arms, stances)
    pos, rot = curobo_pose_error(hand_poses(world, q, arms), targets)
    cost, reached = posture_cost(q, stances, world.model), (pos <= tol.pos) & (rot <= tol.rot)
    return [GraspCosts(c[:len(grasps)], r[:len(grasps)])
            for c, r, (_, _, grasps) in zip(cost.split(k), reached.split(k), picks)]


def deal(costs: GraspCosts, scores: torch.Tensor, cut: float, lifted: bool = False) -> tuple[torch.Tensor, dict]:
    """``(order, record)``: the pool indices the candidates take in turn, and what the choice found.

    The grasps reached and costing at most ``cut``, by cost (ties in pool order). Where none is under the cut but some
    is reached, every reached grasp, by cost, and the record says ``cut_exceeded``: the cheapest alone (until
    2026-12-02) gave every candidate one grasp, and where its approach has no motion the plan had none. Where none is
    reached there is no posture to cost: every grasp, by its GraspGenX score ``scores`` ``[K]``, highest first, as
    before the choice.

    ``lifted`` (the planner's try with the cut lifted): the reached grasps the order above leaves out, by cost (ties in
    pool order), and the record says ``cut_lifted``; where it leaves none out, the order above. The grasps a try with
    the cut dealt are not dealt again: a pick-only plan's candidates of one grasp are the same, so a grasp whose motion
    failed would fail again on every row of it.

    ``record``: the grasps ``reached`` and ``under_cut`` and ``cut_exceeded``, as the cut sees them; the grasps in
    ``order`` (``dealt``); and ``cut_lifted``."""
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
    record["dealt"] = len(order)  # each index once
    return order, record


def standing_picks(groups) -> list[int]:
    """The indices into ``groups`` (``action_groups``) of the picks the grasp choice costs: those made from the
    standing stance with the object where the world puts it (no step precedes them, and no place before them has moved
    their object). Every other pick keeps the GraspGenX score order:

    - A pick after steps: held by the user's ruling of 2026-11-30 ("Hold it"). Its costing was built once (add1f56:
      each candidate's pick costed on the stance its turn path ends on); on the T1 under its current fit it showed no
      posture benefit, added about 2 s per stepped pick, and left the floor transfer's motion a ZMP margin of 0.4 mm
      (49 mm before this branch). It comes back when the T1 has a usable fit or the T2 can step.
      Tried on the stepping T2 (2026-12-02, seed 0, each candidate the cheapest grasp reached on its own stance): the
      costing took 3.8 and 4.9 s and the plans 12.3 and 10.1 s (left, right), 7.8 and 7.1 s without it.
    - A re-pick (a pick of an object a place before it moved): no plan makes one. The planner's one domain, for both
      robots, makes ``HasNotPickedUp(obj)`` a pick precondition that the pick deletes (``cutamp/domain/t1_domain.py``,
      ``_arm_operators``' pick, lines 147 and 149)."""
    picks, placed = [], set()
    for j, (steps, op) in enumerate(groups):
        if steps:  # from here on the robot stands where the candidate's steps take it
            break
        if op.operator.metadata.action_type == "place":
            placed.add(op.arg("obj"))
        elif op.arg("obj") not in placed:
            picks.append(j)
    return picks


def cost_key(obj, arm, stance, tol, weights) -> tuple:
    """The key in ``world._grasp_costs`` of ``arm``'s grasps of ``obj`` on ``stance`` ``[2, 3]``: the object's name,
    the arm, the stance's bytes, the tolerances ``reached`` is judged by (``tol.pos``, ``tol.rot``) and the model's
    posture ``weights`` (``RobotModel.posture_weights``), which the IK and the cost read: a shallow copy of a world on
    another model shares the cache, and is not served the first model's costs. The object's name stands for its world
    pose, which is fixed per world, as the grasps are (``TAMPWorld.grasp_candidates``)."""
    return obj, arm, stance.detach().cpu().numpy().tobytes(), tol.pos, tol.rot, tuple(weights)


def standing_costs(world, picks, tol) -> list[GraspCosts]:
    """:func:`cost_grasps` of each of ``picks``, ``(obj, arm, grasps)``, with the object at its world pose, from
    ``world.q_init`` on the standing stance (``world.stance_soles``). Solved once per world, the picks not solved yet
    together in one call: kept in ``world._grasp_costs`` by :func:`cost_key`. The object's name stands for its pose,
    which is fixed per world, and ``grasps`` are its usable grasps for that arm, also fixed per world
    (``TAMPWorld.grasp_candidates``)."""
    stance = planar(world.stance_soles)
    keys = [cost_key(obj, arm, stance, tol, world.model.posture_weights) for obj, arm, _ in picks]
    new = {key: (world.get_object_pose(obj), arm, grasps)
           for key, (obj, arm, grasps) in zip(keys, picks) if key not in world._grasp_costs}
    if new:
        world._grasp_costs.update(zip(new, cost_grasps(world, list(new.values()), world.q_init, stance, tol)))
    return [world._grasp_costs[key] for key in keys]


def choose_grasps(groups, world, pools, tol, *, lift_cut=False) -> tuple[dict, dict]:
    """``(orders, records)`` for the standing picks of ``groups`` (:func:`standing_picks`), each pick's grasps
    ``pools[grasp]`` (``pick_pools``) costed (:func:`standing_costs`, all picks in one solve) and dealt under the
    world's cut (:func:`deal`), or, with ``lift_cut``, as the planner's try with the cut lifted deals them
    (:func:`deal`'s ``lifted``).

    ``orders``: by grasp parameter, the pool indices its candidates take in turn, on the pool's device. ``records``: by
    ``"obj:arm"``, the grasps ``given``, over the score gate (``gate``) and left after the hand's checks
    (``hand_checks``), from ``world.grasp_counts``; :func:`deal`'s record; and the ``seconds`` its deal took in this
    call, the first record's with the one costing of all the picks (none with the costs made earlier in this world)."""
    orders, records, picks = {}, {}, [groups[j][1] for j in standing_picks(groups)]
    if not picks:
        return orders, records
    cut = world.model.require_cut()  # before the costing: a missing or stale fit record is refused here
    began = monotonic()
    each = [(op.arg("obj"), op.operator.metadata.arm, pools[op.arg("grasp")].grasps) for op in picks]
    for op, (obj, arm, _), costs in zip(picks, each, standing_costs(world, each, tol)):
        grasp = op.arg("grasp")
        # The record's counts wait for the device, so the first record's seconds hold the solve.
        order, record = deal(costs, pools[grasp].scores, cut, lifted=lift_cut)
        given, gate, _, hand_checks = world.grasp_counts[(obj, arm)]
        orders[grasp] = order.to(pools[grasp].grasps.device)
        records[f"{obj}:{arm}"] = {"given": given, "gate": gate, "hand_checks": hand_checks, **record,
                                   "seconds": monotonic() - began}
        began = monotonic()
    return orders, records
