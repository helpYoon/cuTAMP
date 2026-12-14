"""Reading a plan skeleton's actions and where its values put the objects and the hands."""

import torch

from cutamp.utils.common import action_4dof_to_mat4x4, grasp_7dof_to_mat4x4


def action_groups(skeleton):
    """Return ``[(steps, action)]``: each pick or place of ``skeleton``, in order, with the steps before it."""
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


def obj_from_tool(world, arm, obj_from_grasp):
    """Return ``arm``'s tool frame ``[..., 4, 4]`` in the object's frame for its grasps ``obj_from_grasp``."""
    return obj_from_grasp @ world.tool_from_ee[world.tool_frame_for_arm(arm)]


def held_object_pose(world, arm, world_from_tool, grasp_from_obj):
    """Return the world pose ``[..., 4, 4]`` of the object ``arm`` holds by ``grasp_from_obj``, its tool at
    ``world_from_tool``."""
    return world_from_tool @ torch.inverse(world.tool_from_ee[world.tool_frame_for_arm(arm)]) @ grasp_from_obj


def walk_targets(groups, world, n, grasp_of, placement_of, poses=None):
    """Return ``(objects, wrists, held_before)`` per pick or place of ``groups``: the movables' poses, the hand's
    target and what each hand holds before it."""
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
        tool = obj_from_tool(world, arm, g)
        wrists.append(objects[obj] @ tool)
        if op.operator.metadata.action_type == "pick":
            held[arm] = (obj, torch.linalg.inv_ex(tool)[0])  # inv_ex skips inv's device sync for its error check
        else:
            held.pop(arm)
    return snapshots, wrists, held_before
