"""Sampling: a plan skeleton in, starting values out. For each of the plan's candidates: a grasp for every pick (the
next of that pick's grasps in the order the grasp choice deals them, :mod:`cutamp.sampling.grasp_choice`), a
placement for every place (drawn on its surface), and the commands of every step (a path of the legal landings the
plan search found, rebuilt here). The whole-body postures are not sampled: the optimization solves them from these
values."""

from dataclasses import dataclass, field
from time import monotonic

import torch

from cutamp.sampling.grasp_choice import choose_grasps, costed_picks, keyed_choice
from cutamp.sampling.grasps import pick_pools
from cutamp.sampling.placements import draw_placements
from cutamp.sampling.steps import NoStartingPath, StanceSet, draw_step_paths, foot_scene, path_stances, plan_stances
from cutamp.stepping.stance import planar
from cutamp.stepping.step_validation import foot_half_extents
from cutamp.utils.plan_structure import action_groups, command_names, foot_orders, walk_targets


@dataclass
class SampledPlan:
    """A skeleton's starting values, one row per candidate.

    ``values``: by parameter name, each pick's grasp (and its index in the pool, ``<grasp>_idx``), each place's
    placement, the commands of each group of steps (``step_commands_<j>``), and the two arms' starting postures.
    ``objects``, ``held_before``: per pick or place, where every movable is then (name -> ``[n, 4, 4]``) and what
    each hand holds before it (arm -> (name, grasp)).
    ``pools``: each pick's grasps and their scores,
    by grasp name (:func:`cutamp.sampling.grasps.pick_pools`). ``draw``: the step-command draw's report
    (:func:`cutamp.sampling.steps.draw_step_paths`: the surviving paths, the candidates whose path passes their own
    test, the candidates whose path is the one at their turn, ``turn_kept``), its ``seconds``, the plan's sets
    included, and the ``grasp_choice_seconds`` of every pick's grasp choice; ``None`` for a plan without steps.
    ``grasp_choice``: by ``"obj:arm"``, the record of each costed pick's grasp choice
    (:func:`cutamp.sampling.grasp_choice.choose_grasps`, :func:`cutamp.sampling.grasp_choice.keyed_choice`)."""

    values: dict
    objects: list
    held_before: list
    pools: dict
    draw: dict | None = None
    grasp_choice: dict = field(default_factory=dict)


def sample_plan(proposal, world, n, *, settle, tol, deadline=None, lift_cut=False):
    """The :class:`SampledPlan` of ``n`` candidates for ``proposal``, the plan search's ``RankedPlan``: its skeleton,
    its foot orders and, per pick and place, its target and whether the reach map answered for it.

    A pick's grasps are dealt by the grasp choice (:mod:`cutamp.sampling.grasp_choice`): each grasp's pick posture
    solved by the planner's IK, reached within ``tol`` (``IKTol``), and costed by the human posture cost under the
    robot's cut; ``lift_cut``: the planner's try with the cut lifted, in which a pick deals the reached grasps the cut
    left out. A pick made from the standing stance, its object at its world pose, is costed once per world from
    ``world.q_init`` on ``planar(world.stance_soles)`` (:func:`cutamp.sampling.grasp_choice.choose_grasps`). A pick
    after steps is costed per candidate (:func:`cutamp.sampling.grasp_choice.keyed_choice`), on the stance candidate
    ``i``'s turn path ends on there (path ``i % m`` of the first ``n`` of the plan's set, as the draw counts turns,
    replayed from the standing soles by :func:`cutamp.sampling.steps.path_stances`). For a candidate whose drawn path
    is its turn path (the draw's ``turn_kept``) that stance is the one it takes, up to the feet where the hold leaves
    them and the controller's landing; the others were costed on a stance they do not take. Which picks are costed is
    :func:`cutamp.sampling.grasp_choice.costed_picks`'s; a re-pick keeps the score order.

    ``settle(values, objects, held)`` returns the feet ``[n, 2, 3]`` the first step starts from: where the
    controller's hold leaves them, which is the optimization's to compute.

    The step commands come from the plan search's own sets, rebuilt (:func:`reaching_set`, before the grasps are
    dealt, as it reads no value): each candidate takes a surviving path that passes its own test, from its own feet. In
    that test, from the first group with steps on (before it the feet are fixed), a group whose target the reach map
    answered for tests reach: a stance passes when the map reaches the target from it. Each group with steps keeps its
    feet clear of its own scene, which holds the objects the candidate has placed."""
    groups = action_groups(proposal.skeleton)
    orders, names = foot_orders(proposal.orders), command_names(groups)
    pools = pick_pools(world, proposal.skeleton)
    foot_half = torch.tensor(foot_half_extents(world.model), dtype=torch.float64)
    soles = planar(world.stance_soles)
    pool, stances, sets_seconds = None, None, 0.0
    if any(orders):
        began = monotonic()
        pool = reaching_set(proposal, world, foot_half).paths
        sets_seconds = monotonic() - began
        if not len(pool):
            raise NoStartingPath("the plan's stance sets kept no path")
        use = pool[:n]
        stances = [end[torch.arange(n) % len(use)] for end in path_stances(use, orders, soles)]
    grasp_orders, grasp_choice = choose_grasps(groups, world, pools, tol, lift_cut=lift_cut)
    choices = {}
    for j in (j for j, stepped in costed_picks(groups) if stepped):
        op = groups[j][1]
        obj, arm, grasp = op.arg("obj"), op.operator.metadata.arm, op.arg("grasp")
        choices[grasp], grasp_choice[f"{obj}:{arm}"] = keyed_choice(world, obj, arm, pools[grasp], stances[j], tol,
                                                                    lift_cut=lift_cut)
    values, objects, _, held_before = sample_grasps_and_placements(groups, world, pools, n, grasp_orders, choices)
    incoming = settle(values, objects[0], held_before[0])
    draw = None
    if any(orders):
        options = proposal.landing_options
        j0 = next(j for j, order in enumerate(orders) if order)
        reach, scenes = [], []
        for j, order in enumerate(orders):
            reach.append(None if j < j0 or not proposal.reach[j]
                         else lambda pairs, t=proposal.targets[j]: options.reaches(pairs, t))
            scenes.append(foot_scene(world, objects[j], held_before[j], n) if order else None)
        drawing = monotonic()
        commands, draw = draw_step_paths(orders, incoming, reach, scenes, foot_half, pool, deadline=deadline)
        draw["seconds"] = sets_seconds + monotonic() - drawing
        draw["grasp_choice_seconds"] = sum(record["seconds"] for record in grasp_choice.values())
        for j, u in enumerate(commands):
            if u is not None:
                values[names[j]] = u
    return SampledPlan(values, objects, held_before, pools, draw, grasp_choice)


def reaching_set(proposal, world, foot_half) -> StanceSet:
    """The stance set the plan search ended on for ``proposal``, rebuilt (:func:`cutamp.sampling.steps.plan_stances`)
    as the search built it: from the standing soles, by the plan's ``seed``, each gap's steps in the search's scene
    for that gap (the statics and the movables not picked in the groups before it, at the world's poses) with the
    foot box ``foot_half``, and each pick or place keeping the pairs
    :meth:`cutamp.task_planning.landing_options.LandingOptions.allowed` passes for its target."""
    groups, orders = action_groups(proposal.skeleton), foot_orders(proposal.orders)
    options, keep, shared, picked = proposal.landing_options, [], [], []
    for (_, op), target in zip(groups, proposal.targets):
        pick = op.operator.metadata.action_type == "pick"
        keep.append(lambda pairs, t=target, pick=pick: options.allowed(pairs, t, pick)[0])
        shared.append(foot_scene(world, {}, {}, 1, skip=tuple(picked)))
        if pick:
            picked.append(op.arg("obj"))
    return plan_stances(planar(world.stance_soles), orders, keep, shared, foot_half, proposal.seed)


def sample_grasps_and_placements(groups, world, pools, n, orders=None, choices=None):
    """``(values, objects, wrists, held_before)`` for ``n`` candidates: each pick takes the next of its pool's grasps
    (``<grasp>`` and its index ``<grasp>_idx``), candidate ``i`` the ``i % len(order)``-th of its ``orders[grasp]``
    (pool indices), or the ``i``-th of its ``choices[grasp]`` ``[n]`` (each candidate's pool index), or, for a pick
    with neither, the ``i % K``-th of the pool in score order; each place draws its placement on its surface
    (:func:`cutamp.sampling.placements.draw_placements`), and both arms start at the world's posture. The last three
    are what those values imply (:func:`cutamp.utils.plan_structure.walk_targets`)."""
    like = world.q_init
    values = {k: like.expand(n, -1).clone() for k in ("left_q0", "right_q0")}
    turn = torch.arange(n, device=like.device)

    def grasp_of(op):
        grasp = op.arg("grasp")
        if op.operator.metadata.action_type == "pick":
            pool, scores = pools[grasp]
            choice = (choices or {}).get(grasp)
            if choice is None:
                order = (orders or {}).get(grasp)
                if order is None:
                    order = scores.argsort(descending=True, stable=True)
                choice = order[turn % len(order)]
            values[grasp], values[grasp + "_idx"] = pool[choice], choice
        return values[grasp]

    def placement_of(op, g):
        obj, surface = op.arg("obj"), op.arg("surface")
        values[op.arg("placement")] = draw_placements(
            world, world.get_collision_spheres(obj), world.get_object(surface), g, world.get_aabb(surface))
        return values[op.arg("placement")]

    return (values, *walk_targets(groups, world, n, grasp_of, placement_of))
