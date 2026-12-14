"""Sampling a plan's particles: their starting grasps, placements and step commands."""

from dataclasses import dataclass

import torch

from cutamp.sampling.grasp_choice import choose_grasps
from cutamp.sampling.grasps import pick_pools
from cutamp.sampling.placements import draw_placements
from cutamp.sampling.steps import draw_step_paths
from cutamp.stepping.chart import chart_heading, chart_key, from_room
from cutamp.stepping.stance import planar
from cutamp.utils.plan_structure import walk_targets


@dataclass
class SampledParticles:
    """A skeleton's particles at their starting values, one row per particle."""

    values: dict  # by parameter name: grasps and their pool indices, placements, step commands, starting postures
    objects: list  # per pick or place, each movable's pose ``[n, 4, 4]`` by name
    held_before: list  # per pick or place, what each hand holds before it, by arm
    pools: dict  # each pick's grasps and scores, by grasp name
    grasp_choice: dict  # each costed pick's grasp choice record, by "obj:arm"
    paths: torch.Tensor | None  # the plan search's pool of step paths the commands were drawn from


def sample_particles(proposal, world, n, *, tol, deadline=None, lift_cut=False):
    """Return the :class:`SampledParticles` of ``n`` particles for ``proposal``, the plan search's ``RankedPlan``."""
    groups, orders, names = proposal.groups, proposal.step_orders, proposal.command_names
    pools = pick_pools(world, proposal.skeleton)
    grasp_orders, grasp_choice = choose_grasps(groups, world, pools, tol, lift_cut=lift_cut)
    values, objects, held_before = sample_grasps_and_placements(groups, world, pools, n, grasp_orders)
    if any(orders):
        commands = draw_step_paths(orders, proposal.stances.paths, n, world.q_init.device, deadline=deadline)
        for j, u in enumerate(commands):
            if u is not None:
                values[names[j]] = u
    return SampledParticles(values, objects, held_before, pools, grasp_choice,
                            proposal.stances.paths if any(orders) else None)


def sample_grasps_and_placements(groups, world, pools, n, orders):
    """Return ``(values, objects, held_before)`` for ``n`` candidates, with each pick's grasps dealt in turn, a drawn
    placement for each place and the world's starting posture."""
    like = world.q_init
    heading = chart_heading(planar(world.stance_soles)).to(like)
    start = from_room(like, heading)  # the room-coordinate q_init in the standing stance's chart
    values = {k: start.expand(n, -1).clone() for k in ("left_q0", "right_q0")}
    values.update({chart_key(k): heading.expand(n).clone() for k in ("left_q0", "right_q0")})
    turn = torch.arange(n, device=like.device)

    def grasp_of(op):
        grasp = op.arg("grasp")
        if op.operator.metadata.action_type == "pick":
            pool, scores = pools[grasp]
            order = orders.get(grasp)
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

    objects, _, held_before = walk_targets(groups, world, n, grasp_of, placement_of)
    return values, objects, held_before
