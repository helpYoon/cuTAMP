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

"""Shared pose, transform, scene and deadline helpers."""

from contextlib import contextmanager

import torch
from curobo.scene import Cuboid, Cylinder, Mesh, Obstacle, Scene
from roma import quat_wxyz_to_xyzw, quat_xyzw_to_wxyz, rotmat_to_unitquat, unitquat_to_rotmat

from cutamp.problem import TAMPEnvironment


def file_version(path) -> tuple:
    """Return a cache key for the file at ``path`` that changes when the file is rewritten."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return (str(path.resolve()), None)
    return (str(path.resolve()), (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size))


def pose_list_to_mat4x4(pose: list[float] | None) -> torch.Tensor:
    """Convert a cuRobo pose list to a 4x4 matrix, the identity for None."""
    if pose is None:
        return torch.eye(4)
    return grasp_7dof_to_mat4x4(torch.tensor(pose, dtype=torch.float32))


@contextmanager
def strict_fp32():
    """Run the block's matmuls and convolutions in plain float32 without TF32, restoring the settings on exit."""
    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def sole_matrices(tool_poses, frames, *lead) -> torch.Tensor:
    """Return new ``[*lead, len(frames), 4, 4]`` world matrices of ``frames`` from an FK state's ``tool_poses``."""
    return torch.stack([tool_poses.get_link_pose(f, make_contiguous=True).get_matrix().reshape(*lead, 4, 4)
                        for f in frames], dim=len(lead))


def action_4dof_to_mat4x4(action_4dof: torch.Tensor) -> torch.Tensor:
    """Convert ``[..., 4]`` actions ``[x, y, z, yaw]`` to ``[..., 4, 4]`` matrices."""
    if action_4dof.shape[-1] != 4:
        raise ValueError(f"Expected last dimension to be 4, got shape {action_4dof.shape}")

    mat4x4 = torch.eye(4, device=action_4dof.device, dtype=action_4dof.dtype)
    mat4x4 = mat4x4.repeat(*action_4dof.shape[:-1], 1, 1)

    yaw = action_4dof[..., 3]
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    mat4x4[..., 0, 0] = cos_yaw
    mat4x4[..., 0, 1] = -sin_yaw
    mat4x4[..., 1, 0] = sin_yaw
    mat4x4[..., 1, 1] = cos_yaw
    mat4x4[..., :3, 3] = action_4dof[..., :3]
    return mat4x4


def grasp_7dof_to_mat4x4(grasp: torch.Tensor) -> torch.Tensor:
    """Convert ``[..., 7]`` poses ``[x, y, z, qw, qx, qy, qz]`` with unit quaternions to ``[..., 4, 4]`` matrices."""
    if grasp.shape[-1] != 7:
        raise ValueError(f"Expected last dimension to be 7, got shape {grasp.shape}")
    mat4x4 = torch.eye(4, device=grasp.device, dtype=grasp.dtype).repeat(*grasp.shape[:-1], 1, 1)
    mat4x4[..., :3, :3] = unitquat_to_rotmat(quat_wxyz_to_xyzw(grasp[..., 3:]))
    mat4x4[..., :3, 3] = grasp[..., :3]
    return mat4x4


def mat4x4_to_grasp_7dof(mat: torch.Tensor) -> torch.Tensor:
    """Convert ``[..., 4, 4]`` matrices to ``[..., 7]`` poses ``[x, y, z, qw, qx, qy, qz]``."""
    quat_wxyz = quat_xyzw_to_wxyz(rotmat_to_unitquat(mat[..., :3, :3]))
    return torch.cat([mat[..., :3, 3], quat_wxyz], dim=-1)


def _transform_homogeneous(points: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    """Transform ``[num_points, 3]`` points by ``[*b, 4, 4]`` matrices into homogeneous ``[*b, num_points, 4]``."""
    points_hom = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
    if transform.ndim > 2:  # (*b, 4, 4) -> (*b, 1, 4, 4) to broadcast over the points
        transform = transform.unsqueeze(-3)
    return torch.einsum("...ij,...j->...i", transform, points_hom)


def transform_spheres(
    spheres: torch.Tensor, transform: torch.Tensor
) -> torch.Tensor:
    """Transform [num_spheres, 4] spheres by [*b, 4, 4] transformation matrices into [*b, num_spheres, 4]."""
    out_spheres = _transform_homogeneous(spheres[:, :3], transform)
    out_spheres[..., 3] = spheres[:, 3]
    return out_spheres


def transform_points(
    points: torch.Tensor, transform: torch.Tensor
) -> torch.Tensor:
    """Transform [num_points, 3] points by [*b, 4, 4] transformation matrices into [*b, num_points, 3]."""
    return _transform_homogeneous(points, transform)[..., :3]


def approximate_goal_aabb(goal: Obstacle) -> torch.Tensor:
    """Return the world-frame axis-aligned box ``[[lower], [upper]]`` around a posed cuboid or mesh."""
    if not isinstance(goal, (Cuboid, Mesh)):
        raise NotImplementedError(f"Goal type {type(goal)} not supported yet.")
    return torch.tensor(goal.get_trimesh_mesh(transform_with_pose=True).bounds, dtype=torch.float32)


def get_world_cfg(env: TAMPEnvironment, include_movables: bool = False) -> Scene:
    """Build a cuRobo Scene from the environment's statics, with its movables first if ``include_movables``."""
    scene = Scene()
    for obj in [*env.movables, *env.statics] if include_movables else env.statics:
        if not isinstance(obj, (Cuboid, Cylinder, Mesh)):  # add_obstacle drops other types without raising
            raise ValueError(f"Unknown object type: {type(obj)}")
        scene.add_obstacle(obj)
    return scene


def check_deadline(deadline, what: str) -> None:
    """Raise ``TimeoutError(what)`` once the ``time.monotonic()`` time ``deadline`` has passed, never for None."""
    from time import monotonic

    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError(what)


def curobo_pose_error(
    pose_a_mat4x4: torch.Tensor, pose_b_mat4x4: torch.Tensor
) -> (torch.Tensor, torch.Tensor):
    """Return the elementwise position and rotation-angle errors between two batched 4x4 pose tensors."""
    p_dist = torch.linalg.norm(pose_a_mat4x4[..., :3, 3] - pose_b_mat4x4[..., :3, 3], dim=-1)

    # The angle of R_a^T @ R_b by atan2, whose gradient stays finite near the identity.
    R_a = pose_a_mat4x4[..., :3, :3]
    R_b = pose_b_mat4x4[..., :3, :3]
    R_rel = torch.matmul(R_a.transpose(-1, -2), R_b)
    trace = R_rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cos_part = (trace - 1.0) * 0.5
    # The skew part of R_rel, 2 sin(angle) times the rotation axis.
    skew_x = R_rel[..., 2, 1] - R_rel[..., 1, 2]
    skew_y = R_rel[..., 0, 2] - R_rel[..., 2, 0]
    skew_z = R_rel[..., 1, 0] - R_rel[..., 0, 1]
    sin_part = 0.5 * torch.sqrt(skew_x * skew_x + skew_y * skew_y + skew_z * skew_z + 1e-12)
    quat_dist = torch.atan2(sin_part, cos_part)

    assert p_dist.shape == quat_dist.shape
    return p_dist, quat_dist
