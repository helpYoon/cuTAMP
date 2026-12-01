"""The grasp choice: which of a pick's grasps the plan's candidates take.

A pick made from the standing stance is costed. Each of its usable grasps (``TAMPWorld.grasp_candidates``) has its pick
posture solved by the planner's own IK (:func:`~cutamp.optimization.ik.projection.settled_posture`) from the world's
starting posture, and that posture's human posture cost
(:func:`~cutamp.optimization.objective.posture_cost.posture_cost`) is the grasp's cost. The grasps the hand reaches
within the planner's tolerances, and whose cost is at most the robot's cut (``RobotModel.posture_cut``: the cost of the
farthest natural human reach), are dealt to the candidates in the order of their cost (:func:`deal`). Some grasps point
the hand where the arm cannot reach facing forward: the T2 picked a block in front of it with its trunk turned 84
degrees, and choosing grasps this way kept every posture's trunk turn under 15 degrees on three seeds (the what-if,
docs/superpowers/specs/assets/2026-11-29-t2-planner-wiring/tune/weighted_ik_whatif.py, ``GRASPS=human``).

Which picks are costed is :func:`costed_picks`'s. A pick made from the standing stance is costed once per world
(:func:`choose_grasps`). A pick after steps is costed per candidate (:func:`keyed_choice`), on the stance its
candidate's turn path ends on (:func:`cutamp.sampling.steps.path_stances`), from the posture the robot stands in there
(:func:`~cutamp.optimization.objective.posture_cost.standing_posture`): the candidates that share a stance share one
costing, and the costings not made yet are solved in one batch. A re-pick keeps the score order (:func:`costed_picks`
gives the reason).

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
from cutamp.optimization.objective.posture_cost import posture_cost, standing_posture
from cutamp.stepping.stance import planar
from cutamp.utils.common import curobo_pose_error, grasp_7dof_to_mat4x4


class GraspCosts(NamedTuple):
    """A pick's grasps, each costed by the posture the planner settles on for it."""

    cost: torch.Tensor
    """``[K]`` float64: the human posture cost of each grasp's pick posture."""
    reached: torch.Tensor
    """``[K]`` bool: the hand reaches the grasp's target in that posture, within the planner's tolerances."""


def cost_grasps(world, obj_pose, arm, grasps, q0, stance, tol) -> GraspCosts:
    """The :class:`GraspCosts` of ``arm``'s ``grasps`` ``[K, 7]`` (G in the object frame) of an object at ``obj_pose``
    ``[4, 4]``, from the posture ``q0`` ``[dof]`` on ``stance`` ``[2, 3]`` (the soles' x, y, yaw). Each of the three
    may instead hold one per grasp (``[K, 4, 4]``, ``[K, dof]``, ``[K, 2, 3]``), which batches several costings.

    Each grasp's hand target is the object's pose times the grasp and the hand's tool frame in G, as
    :func:`~cutamp.utils.plan_structure.walk_targets` makes a pick's target. Its posture is the one the planner settles
    on (:func:`settled_posture`) on the full hand pose; the movables are not in that solve. A grasp is reached where
    the hand's position and rotation errors (:func:`curobo_pose_error`) are within ``tol.pos`` and ``tol.rot``
    (:class:`~cutamp.optimization.objective.judging.IKTol`, the constraint checker's own)."""
    k = len(grasps)
    targets = obj_pose @ (grasp_7dof_to_mat4x4(grasps) @ world.tool_from_ee[world.tool_frame_for_arm(arm)])
    stances = stance.expand(k, 2, 3)
    q = settled_posture(world, q0.expand(k, -1).contiguous(), targets, arm, stances)  # cuRobo's FK takes no stride 0
    pos, rot = curobo_pose_error(hand_poses(world, q, arm), targets)
    return GraspCosts(posture_cost(q, stances, world.model), (pos <= tol.pos) & (rot <= tol.rot))


def deal(costs: GraspCosts, scores: torch.Tensor, cut: float, lifted: bool = False) -> tuple[torch.Tensor, dict]:
    """``(order, record)``: the pool indices the candidates take in turn, and what the choice found.

    The grasps reached and costing at most ``cut``, by cost (ties in pool order). Where none is under the cut but some
    is reached, the cheapest reached alone, and the record says ``cut_exceeded``. Where none is reached there is no
    posture to cost: every grasp, by its GraspGenX score ``scores`` ``[K]``, highest first, as before the choice.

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
        order = kept[costs.cost[kept].argsort(stable=True)]
        if not record["under_cut"]:
            order, record["cut_exceeded"] = order[:1], True
        if lifted:
            left = costs.reached.clone()
            left[order] = False
            if left.any():
                rest = left.nonzero().flatten()
                order, record["cut_lifted"] = rest[costs.cost[rest].argsort(stable=True)], True
    record["dealt"] = len(order)  # each index once
    return order, record


def costed_picks(groups) -> list[tuple[int, bool]]:
    """``[(j, stepped)]``: the picks of ``groups`` (``action_groups``) the grasp choice costs, by index, each with
    whether a step comes before it (``stepped``: the robot stands where the candidate's steps take it). These are the
    picks of an object at its world pose: those whose object no place before them has moved.

    A re-pick (a pick of an object a place before it moved) is not costed and keeps the score order. No plan makes
    one: the planner's one domain, for both robots, makes ``HasNotPickedUp(obj)`` a pick precondition that the pick
    deletes (``cutamp/domain/t1_domain.py``, ``_arm_operators``' pick, lines 147 and 149). A domain that allows a
    re-pick needs its costing here, at the pose each candidate's placement gave the object."""
    picks, placed, stepped = [], set(), False
    for j, (steps, op) in enumerate(groups):
        stepped = stepped or bool(steps)
        if op.operator.metadata.action_type == "place":
            placed.add(op.arg("obj"))
        elif op.arg("obj") not in placed:
            picks.append((j, stepped))
    return picks


def standing_picks(groups) -> list[int]:
    """The indices into ``groups`` of the costed picks (:func:`costed_picks`) made from the standing stance: those no
    step precedes."""
    return [j for j, stepped in costed_picks(groups) if not stepped]


def _raw(x) -> bytes:
    """The bytes of a tensor or numpy array, for a cache key."""
    return (x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x).tobytes()


def cost_key(obj, arm, stance, tol) -> tuple:
    """The key in ``world._grasp_costs`` of ``arm``'s grasps of ``obj`` on ``stance`` ``[2, 3]``: the object's name,
    the arm, the stance's bytes and the tolerances ``reached`` is judged by (``tol.pos``, ``tol.rot``). The object's
    name stands for its world pose, which is fixed per world, as the grasps are (``TAMPWorld.grasp_candidates``)."""
    return obj, arm, _raw(stance), tol.pos, tol.rot


def cost_keys(obj, arm, stances, tol) -> tuple[list, torch.Tensor]:
    """``(keys, of)`` for ``n`` candidates on ``stances`` ``[n, 2, 3]``: their distinct :func:`cost_key`\\ s in the
    order they first appear, and ``of`` ``[n]`` (long, CPU), each candidate's index into ``keys``."""
    stances, index = stances.detach().cpu().numpy(), {}
    of = [index.setdefault(cost_key(obj, arm, stance, tol), len(index)) for stance in stances]
    return list(index), torch.tensor(of, dtype=torch.long)


def standing_costs(world, obj, arm, grasps, tol) -> GraspCosts:
    """:func:`cost_grasps` of ``arm``'s ``grasps`` of ``obj`` at its world pose, from ``world.q_init`` on the standing
    stance (``world.stance_soles``). Solved once per world: kept in ``world._grasp_costs`` by :func:`cost_key`. The
    object's name stands for its pose, which is fixed per world, and ``grasps`` are its usable grasps for that arm,
    also fixed per world (``TAMPWorld.grasp_candidates``)."""
    stance = planar(world.stance_soles)
    key = cost_key(obj, arm, stance, tol)
    if key not in world._grasp_costs:
        world._grasp_costs[key] = cost_grasps(world, world.get_object_pose(obj), arm, grasps, world.q_init, stance,
                                              tol)
    return world._grasp_costs[key]


def choose_grasps(groups, world, pools, tol, *, lift_cut=False) -> tuple[dict, dict]:
    """``(orders, records)`` for the standing picks of ``groups`` (:func:`standing_picks`), each pick's grasps
    ``pools[grasp]`` (``pick_pools``) costed (:func:`standing_costs`) and dealt under the world's cut (:func:`deal`),
    or, with ``lift_cut``, as the planner's try with the cut lifted deals them (:func:`deal`'s ``lifted``).

    ``orders``: by grasp parameter, the pool indices its candidates take in turn, on the pool's device. ``records``: by
    ``"obj:arm"``, the grasps ``given``, over the score gate (``gate``) and left after the hand's checks
    (``hand_checks``), from ``world.grasp_counts``; :func:`deal`'s record; and the ``seconds`` the costing and the deal
    took in this call (with the costs made earlier in this world, only the deal's)."""
    orders, records = {}, {}
    for j in standing_picks(groups):
        op = groups[j][1]
        obj, arm, grasp = op.arg("obj"), op.operator.metadata.arm, op.arg("grasp")
        cut = world.model.require_cut()  # before the costing: a missing or stale fit record is refused here
        began = monotonic()
        costs = standing_costs(world, obj, arm, pools[grasp].grasps, tol)
        # The record's counts wait for the device, so the seconds hold the solve.
        order, record = deal(costs, pools[grasp].scores, cut, lifted=lift_cut)
        given, gate, _, hand_checks = world.grasp_counts[(obj, arm)]
        orders[grasp] = order.to(pools[grasp].grasps.device)
        records[f"{obj}:{arm}"] = {"given": given, "gate": gate, "hand_checks": hand_checks, **record,
                                   "seconds": monotonic() - began}
    return orders, records


def keyed_costs(world, arm, grasps, keys, obj_pose, q0, stances, tol) -> list[GraspCosts]:
    """The :class:`GraspCosts` of each of ``keys`` (:func:`cost_key`): key ``k``'s ``arm``'s ``grasps`` ``[K, 7]`` of
    the object at ``obj_pose`` ``[4, 4]``, from ``q0[k]`` ``[dof]`` on ``stances[k]`` ``[2, 3]``. Those not in
    ``world._grasp_costs`` are solved in one :func:`cost_grasps` of K rows per key and kept there, on the CPU."""
    new = [k for k, key in enumerate(keys) if key not in world._grasp_costs]
    if new:
        g, rows = len(grasps), torch.tensor(new, device=q0.device)
        costs = cost_grasps(world, obj_pose.expand(len(new) * g, 4, 4).contiguous(), arm, grasps.repeat(len(new), 1),
                            q0[rows].repeat_interleave(g, 0), stances[rows].repeat_interleave(g, 0), tol)
        cost, reached = costs.cost.view(len(new), g).cpu(), costs.reached.view(len(new), g).cpu()
        for r, k in enumerate(new):
            world._grasp_costs[keys[k]] = GraspCosts(cost[r], reached[r])
    return [world._grasp_costs[key] for key in keys]


def deal_by_key(costs: list[GraspCosts], of: torch.Tensor, scores: torch.Tensor, cut: float,
                lifted: bool = False) -> tuple[torch.Tensor, dict]:
    """``(choice, record)``: the pool index ``choice`` ``[n]`` each candidate takes, its key's order (:func:`deal` on
    ``costs[of[i]]``, ``lifted`` per key as there) at its rank among the candidates of that key, so the candidates
    that share a key take its grasps in turn.

    ``record`` sums the keys' records: ``keys`` and the keys none reached (``unreached``); ``reached``, ``under_cut``,
    and the keys with ``cut_exceeded`` and with ``cut_lifted``, as counts; and ``dealt``, the reached grasps dealt. A
    key none reached deals every grasp by score and has none for the lifted try, so it adds to neither ``reached`` nor
    ``dealt``: ``reached > dealt`` holds exactly when some key left a reached grasp out, as a single :func:`deal`'s
    record says it (the planner holds such a plan for the lifted try, ``cutamp.algorithm``)."""
    dealt = [deal(c, scores.to(c.cost.device), cut, lifted) for c in costs]
    rank = torch.nn.functional.one_hot(of, len(costs)).cumsum(0).gather(1, of[:, None]).squeeze(1) - 1
    choice = torch.stack([dealt[k][0][r % len(dealt[k][0])].cpu() for k, r in zip(of.tolist(), rank.tolist())])
    records = [r for _, r in dealt]
    record = {"keys": len(costs), "unreached": sum(not r["reached"] for r in records)}
    for name in ("reached", "under_cut", "cut_exceeded"):
        record[name] = sum(int(r[name]) for r in records)
    record["dealt"] = sum(r["dealt"] for r in records if r["reached"])
    record["cut_lifted"] = sum(int(r["cut_lifted"]) for r in records)
    return choice, record


def keyed_choice(world, obj, arm, pool, stances, tol, *, lift_cut=False):
    """``(choice, record)`` for a pick of ``obj`` by ``arm`` after steps (:func:`costed_picks`), its ``n`` candidates
    on ``stances`` ``[n, 2, 3]``: the pool index ``choice`` ``[n]`` each candidate of ``pool`` (``GraspSet``) takes, on
    the pool's device, by :func:`deal_by_key` under the world's cut (``lift_cut``: the planner's try with the cut
    lifted).

    Each candidate's grasps are costed (:func:`keyed_costs`, by :func:`cost_keys`) with the object at its world pose,
    from the posture the robot stands in on the candidate's stance (:func:`standing_posture`). ``record``: the grasps
    ``given``, ``gate`` and ``hand_checks``, as :func:`choose_grasps` gives them; :func:`deal_by_key`'s record; and the
    ``seconds`` of the costing and the deal."""
    began = monotonic()
    keys, of = cost_keys(obj, arm, stances, tol)
    index = of.tolist()
    rows = stances[torch.tensor([index.index(k) for k in range(len(keys))])]  # each key's first candidate's stance
    like = world.stance_soles
    costs = keyed_costs(world, arm, pool.grasps, keys, world.get_object_pose(obj),
                        standing_posture(world.model, rows).to(world.q_init), rows.to(like.device, like.dtype), tol)
    choice, record = deal_by_key(costs, of, pool.scores, world.model.require_cut(), lifted=lift_cut)
    given, gate, _, hand_checks = world.grasp_counts[(obj, arm)]
    return choice.to(pool.grasps.device), {"given": given, "gate": gate, "hand_checks": hand_checks, **record,
                                           "seconds": monotonic() - began}
