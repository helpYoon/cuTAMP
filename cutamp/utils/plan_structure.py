"""A plan skeleton's structure, and where its values put the objects and the hands. Sampling and optimization both
read a skeleton this way."""

import torch

from cutamp.utils.common import action_4dof_to_mat4x4, grasp_7dof_to_mat4x4


def action_groups(skeleton):
    """``[(steps, action)]``: each pick or place of ``skeleton``, in order, with the steps that come before it."""
    steps, groups = [], []
    for op in skeleton:
        kind = op.operator.metadata.action_type
        if kind == "step":
            steps.append(op)
        elif kind in ("pick", "place"):
            groups.append((steps, op))
            steps = []
    if steps:
        raise ValueError("Dangling step after final manipulation")
    return groups


def foot_orders(orders):
    """The plan search's foot order per group, with ``""`` for a group without steps (the search writes ``none``)."""
    return tuple("" if order == "none" else order for order in orders)


def command_names(groups):
    """``{j: name}``: the parameter name of the step commands of each group ``j`` that has steps."""
    return {j: f"step_commands_{j}" for j, (steps, _) in enumerate(groups) if steps}


def walk_targets(groups, world, n, grasp_of, placement_of, poses=None):
    """``(objects, wrists, held_before)``, one entry per pick or place of ``groups``: where every movable is then
    (name -> ``[n, 4, 4]``), the hand's target ``[n, 4, 4]``, and what each hand holds before it (arm -> (name, the
    hand in the object's frame)).

    ``grasp_of(action)`` gives the action's grasp ``[n, 7]`` and ``placement_of(action, grasp)`` a place's placement
    ``[n, 4]`` (``grasp`` as ``[n, 4, 4]``); they are called once per action, in order. ``poses``: the movables' world
    poses by name, kept on the device (a recording cannot copy them from the host)."""
    poses = poses or {obj.name: world.get_object_pose(obj) for obj in world.movables}
    objects = {name: pose.expand(n, -1, -1) for name, pose in poses.items()}
    snapshots, wrists, held, held_before = [], [], {}, []
    for _, op in groups:
        arm, obj = op.operator.metadata.arm, op.arg("obj")
        snapshots.append(objects.copy())
        held_before.append(held.copy())
        g = grasp_7dof_to_mat4x4(grasp_of(op))
        if op.operator.metadata.action_type == "place":
            objects[obj] = action_4dof_to_mat4x4(placement_of(op, g))
        tool = g @ world.tool_from_ee[world.tool_frame_for_arm(arm)]
        wrists.append(objects[obj] @ tool)
        if op.operator.metadata.action_type == "pick":
            held[arm] = (obj, torch.linalg.inv_ex(tool)[0])  # inv without its wait on the device for the check
        else:
            held.pop(arm)
    return snapshots, wrists, held_before
