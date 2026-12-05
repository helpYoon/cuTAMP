# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#
# Modifications copyright (c) 2026 Yoonwoo Kim.

from contextlib import contextmanager
from typing import Dict

import torch
from curobo.scene import Cuboid, Cylinder, Mesh, Obstacle, Scene
from roma import quat_wxyz_to_xyzw, quat_xyzw_to_wxyz, rotmat_to_unitquat, unitquat_to_rotmat

from cutamp.problem import TAMPEnvironment

Particles = Dict[str, torch.Tensor]  # each [num_particles, *h, d]


def file_version(path) -> tuple:
    """``path`` resolved and its (device, inode, mtime, size), or None for a missing file: a cache key that changes
    when the file is rewritten."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return (str(path.resolve()), None)
    return (str(path.resolve()), (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size))


def pose_list_to_mat4x4(pose: list[float] | None) -> torch.Tensor:
    """cuRobo pose list to 4x4 transformation matrix."""
    mat4x4 = torch.eye(4)
    if pose is not None:
        mat4x4[:3, 3] = torch.tensor(pose[:3])
        # Curobo stores poses as [x y z qw qx qy qz]
        quat_wxyz = torch.tensor(pose[3:])
        quat_xyzw = quat_wxyz_to_xyzw(quat_wxyz)
        mat4x4[:3, :3] = unitquat_to_rotmat(quat_xyzw)
    return mat4x4


@contextmanager
def strict_fp32():
    """Matmuls and convolutions in plain float32, without TF32, restored on exit: a process is unchanged."""
    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def sole_matrices(tool_poses, frames, *lead) -> torch.Tensor:
    """``[*lead, len(frames), 4, 4]``: the world matrices of ``frames`` in an FK state's ``tool_poses``, each reshaped
    to ``lead`` (none: one conf) and stacked after it. ``get_matrix`` builds a new tensor, so the next FK call cannot
    overwrite them."""
    return torch.stack([tool_poses.get_link_pose(f, make_contiguous=True).get_matrix().reshape(*lead, 4, 4)
                        for f in frames], dim=len(lead))


def action_4dof_to_mat4x4(action_4dof: torch.Tensor) -> torch.Tensor:
    """Convert 4-DOF action to 4x4 transformation matrix."""
    if action_4dof.shape[-1] != 4:
        raise ValueError(f"Expected last dimension to be 4, got shape {action_4dof.shape}")

    # Create 4x4 matrix and set rotation and translation
    mat4x4 = torch.eye(4, device=action_4dof.device, dtype=action_4dof.dtype)
    mat4x4 = mat4x4.repeat(*action_4dof.shape[:-1], 1, 1)

    # Set the rotation component
    yaw = action_4dof[..., 3]
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    mat4x4[..., 0, 0] = cos_yaw
    mat4x4[..., 0, 1] = -sin_yaw
    mat4x4[..., 1, 0] = sin_yaw
    mat4x4[..., 1, 1] = cos_yaw

    # Set the translation component
    mat4x4[..., :3, 3] = action_4dof[..., :3]
    return mat4x4


def grasp_7dof_to_mat4x4(grasp: torch.Tensor) -> torch.Tensor:
    """Convert a grasp ``[..., 7]`` = ``[x, y, z, qw, qx, qy, qz]`` (cuRobo's wxyz order) to ``[..., 4, 4]``.

    The pose is the gripper frame G in the object frame. The quaternion is not normalized: a ``GraspSet`` holds unit
    ones.
    """
    if grasp.shape[-1] != 7:
        raise ValueError(f"Expected last dimension to be 7, got shape {grasp.shape}")
    mat4x4 = torch.eye(4, device=grasp.device, dtype=grasp.dtype).repeat(*grasp.shape[:-1], 1, 1)
    mat4x4[..., :3, :3] = unitquat_to_rotmat(quat_wxyz_to_xyzw(grasp[..., 3:]))
    mat4x4[..., :3, 3] = grasp[..., :3]
    return mat4x4


def mat4x4_to_grasp_7dof(mat: torch.Tensor) -> torch.Tensor:
    """Convert ``[..., 4, 4]`` transforms to grasps ``[..., 7]`` = ``[x, y, z, qw, qx, qy, qz]``."""
    quat_wxyz = quat_xyzw_to_wxyz(rotmat_to_unitquat(mat[..., :3, :3]))
    return torch.cat([mat[..., :3, 3], quat_wxyz], dim=-1)


def transform_spheres(
    spheres: torch.Tensor, transform: torch.Tensor
) -> torch.Tensor:
    """Transform [num_spheres, 4] spheres by [*b, 4, 4] transformation matrices into [*b, num_spheres, 4]."""
    centers = spheres[:, :3]
    centers_hom = torch.cat([centers, torch.ones_like(centers[:, :1])], dim=1)
    radii = spheres[:, 3]

    # Add a dimension to broadcast over num_spheres
    if transform.ndim > 2:
        # (*b, 4, 4) -> (*b, 1, 4, 4)
        transform = transform.unsqueeze(-3)

    out_spheres = torch.einsum("...ij,...j->...i", transform, centers_hom)
    out_spheres[..., 3] = radii
    return out_spheres


def transform_points(
    points: torch.Tensor, transform: torch.Tensor
) -> torch.Tensor:
    """Transform [num_points, 3] points by a 4x4 transformation matrix into [num_points, 3]."""
    points_hom = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
    out_points_hom = torch.einsum("...ij,...j->...i", transform, points_hom)
    out_points = out_points_hom[..., :3]
    return out_points


def approximate_goal_aabb(goal: Obstacle) -> torch.Tensor:
    """World-frame AABB [[lower], [upper]] (float32, [2, 3]) of a cuboid or mesh: the bounds of cuRobo's posed
    trimesh, so a rotated cuboid gets the box around all eight corners. trimesh normalizes the pose's quaternion;
    pose_list_to_mat4x4 does not. Other types raise (cuRobo's capsule trimesh ignores base/tip)."""
    if not isinstance(goal, (Cuboid, Mesh)):
        raise NotImplementedError(f"Goal type {type(goal)} not supported yet.")
    return torch.tensor(goal.get_trimesh_mesh(transform_with_pose=True).bounds, dtype=torch.float32)


def get_world_cfg(env: TAMPEnvironment, include_movables: bool = False) -> Scene:
    """Build a cuRobo Scene from the TAMP environment's obstacles: the statics, after the movables if
    ``include_movables``."""
    scene = Scene()
    for obj in [*env.movables, *env.statics] if include_movables else env.statics:
        if not isinstance(obj, (Cuboid, Cylinder, Mesh)):  # add_obstacle drops other types without raising
            raise ValueError(f"Unknown object type: {type(obj)}")
        scene.add_obstacle(obj)
    return scene


def check_deadline(deadline, what: str) -> None:
    """Raise ``TimeoutError(what)`` once ``deadline`` (a ``time.monotonic()`` value, or ``None`` for no deadline) has
    passed."""
    from time import monotonic

    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError(what)


def curobo_pose_error(
    pose_a_mat4x4: torch.Tensor, pose_b_mat4x4: torch.Tensor
) -> (torch.Tensor, torch.Tensor):
    """Translational and rotational errors between two batched 4x4 pose tensors.

    Computes element-wise distances. Avoids ``curobo.types.Pose.distance``
    because its ``angular_distance_axis_angle`` has a broadcast bug, still in
    v0.9.0, that produces an ``[N, N]`` pairwise tensor for matching ``[N, 4]``
    inputs.
    """
    # Translation: L2 distance in [b, *h]
    p_dist = torch.linalg.norm(pose_a_mat4x4[..., :3, 3] - pose_b_mat4x4[..., :3, 3], dim=-1)

    # Rotation: angle of relative rotation R_a^T @ R_b. Use the
    # ``angle = atan2(||skew_part||, (trace-1)/2)`` formulation, which is
    # numerically stable near identity (where arccos has infinite gradient).
    R_a = pose_a_mat4x4[..., :3, :3]
    R_b = pose_b_mat4x4[..., :3, :3]
    R_rel = torch.matmul(R_a.transpose(-1, -2), R_b)
    trace = R_rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cos_part = (trace - 1.0) * 0.5
    # off-diagonal vector that captures sin(angle) * axis
    skew_x = R_rel[..., 2, 1] - R_rel[..., 1, 2]
    skew_y = R_rel[..., 0, 2] - R_rel[..., 2, 0]
    skew_z = R_rel[..., 1, 0] - R_rel[..., 0, 1]
    sin_part = 0.5 * torch.sqrt(skew_x * skew_x + skew_y * skew_y + skew_z * skew_z + 1e-12)
    quat_dist = torch.atan2(sin_part, cos_part)

    assert p_dist.shape == quat_dist.shape
    return p_dist, quat_dist
