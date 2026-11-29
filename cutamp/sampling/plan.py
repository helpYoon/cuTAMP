"""Sampling: a plan skeleton in, starting values out. For each of the plan's candidates: a grasp for every pick (the
next of that pick's pool in score order), a placement for every place (drawn on its surface), and the commands of
every step (drawn uniformly over the controller's trained range). The whole-body postures are not sampled: the optimization solves
them from these values."""

from dataclasses import dataclass
from time import monotonic

import torch

from cutamp.sampling.grasps import pick_pools
from cutamp.sampling.placements import draw_placements
from cutamp.sampling.steps import draw_step_paths, foot_scene
from cutamp.step_validation import foot_half_extents
from cutamp.utils.plan_structure import action_groups, command_names, foot_orders, walk_targets


@dataclass
class SampledPlan:
    """A skeleton's starting values, one row per candidate.

    ``values``: by parameter name, each pick's grasp (and its index in the pool, ``<grasp>_idx``), each place's
    placement, the commands of each group of steps (``step_commands_<j>``), and the two arms' starting postures.
    ``objects``, ``held_before``: per pick or place, where every movable is then (name -> ``[n, 4, 4]``) and what
    each hand holds before it (arm -> (name, grasp)).
    ``incoming``: ``[n, 2, 3]``, the feet the first step starts from. ``pools``: each pick's grasps and their scores,
    by grasp name (:func:`cutamp.sampling.grasps.pick_pools`). ``draw``: the step-command draw's report
    (:func:`cutamp.sampling.steps.draw_step_paths`), ``None`` for a plan without steps."""

    values: dict
    objects: list
    held_before: list
    incoming: torch.Tensor
    pools: dict
    draw: dict | None = None


def sample_plan(proposal, world, n, *, settle, deadline=None):
    """The :class:`SampledPlan` of ``n`` candidates for ``proposal``, the plan search's ``RankedPlan``: its skeleton,
    its foot orders and, per pick and place, its target and whether the reach map answered for it.

    ``settle(values, objects, held)`` returns the feet ``[n, 2, 3]`` the first step starts from: where the
    controller's hold leaves them, which is the optimization's to compute.

    From the first group with steps on (before it the feet are fixed), a group whose target the reach map answered
    for tests reach: a stance passes when the map reaches the target from it. Each group with steps keeps its feet
    clear of its own scene."""
    groups = action_groups(proposal.skeleton)
    orders, names = foot_orders(proposal.orders), command_names(groups)
    pools = pick_pools(world, proposal.skeleton)
    values, objects, _, held_before = sample_grasps_and_placements(groups, world, pools, n)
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
        foot_half = torch.tensor(foot_half_extents(world.model), dtype=torch.float64)
        drawing = monotonic()
        commands, draw = draw_step_paths(orders, incoming, reach, scenes, foot_half, deadline=deadline)
        draw["seconds"] = monotonic() - drawing
        for j, u in enumerate(commands):
            if u is not None:
                values[names[j]] = u
    return SampledPlan(values, objects, held_before, incoming, pools, draw)


def sample_grasps_and_placements(groups, world, pools, n):
    """``(values, objects, wrists, held_before)`` for ``n`` candidates: each pick takes the next of its pool's grasps
    in score order (``<grasp>`` and its index ``<grasp>_idx``), each place draws its placement on its surface
    (:func:`cutamp.sampling.placements.draw_placements`), and both arms start at the world's posture. The last
    three are what those values imply (:func:`cutamp.utils.plan_structure.walk_targets`)."""
    like = world.q_init
    values = {k: like.expand(n, -1).clone() for k in ("left_q0", "right_q0")}
    turn = torch.arange(n, device=like.device)

    def grasp_of(op):
        grasp = op.arg("grasp")
        if op.operator.metadata.action_type == "pick":
            pool, scores = pools[grasp]
            choice = scores.argsort(descending=True, stable=True)[turn % len(pool)]
            values[grasp], values[grasp + "_idx"] = pool[choice], choice
        return values[grasp]

    def placement_of(op, g):
        obj, surface = op.arg("obj"), op.arg("surface")
        values[op.arg("placement")] = draw_placements(
            world, world.get_collision_spheres(obj), world.get_object(surface), g, world.get_aabb(surface))
        return values[op.arg("placement")]

    return (values, *walk_targets(groups, world, n, grasp_of, placement_of))
