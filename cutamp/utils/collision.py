# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Sphere-vs-scene collision cost for cuTAMP: spheres ``[batch, horizon, num_spheres, 4]`` in, a cost
``[batch, horizon]`` out, through cuRobo's ``SceneCollision``.

NOTE: ``SceneCollision`` is private (``curobo._src.geom.collision``). cuRobo v0.9.0's only public sphere query,
``curobo.collision_checking.RobotCollisionChecker.get_collision_constraint``, comes bundled with a robot Kinematics.
"""

import torch

from curobo._src.geom.collision.buffer_collision import CollisionBuffer
from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
from curobo.scene import Scene
from curobo.types import DeviceCfg


class WorldCollisionCost:
    """Callable: ``cost(spheres) -> [batch, horizon]`` collision cost (non-negative, summed across spheres)."""

    def __init__(self, scene: Scene, device_cfg: DeviceCfg, activation_distance: float):
        self.scene_collision = SceneCollision.from_config(SceneCollisionCfg(device_cfg=device_cfg, scene_model=scene))
        self.device_cfg = device_cfg
        self.weight = device_cfg.to_device([1.0])
        self.activation_distance = device_cfg.to_device([activation_distance])

    def __call__(self, spheres: torch.Tensor) -> torch.Tensor:
        """The collision cost of query spheres ``[batch, horizon, num_spheres, 4]``."""
        # Fresh buffer per call: the query's autograd Function saves the buffer's `gradient` for backward and returns
        # its `distance` itself, and the Warp kernel writes both in place, past autograd's version counter. A reused
        # buffer would silently overwrite an earlier query's gradient and result.
        buffer = CollisionBuffer.from_shape(spheres.shape, self.device_cfg)
        per_sphere = self.scene_collision.get_sphere_distance_raw(
            spheres, buffer, self.weight, self.activation_distance, return_loss=True,
        )
        return per_sphere.sum(dim=-1)


def get_aabb_from_spheres(spheres: torch.Tensor) -> torch.Tensor:
    """Compute the axis-aligned bounding box (AABB) for a set of spheres that represent some object."""
    centers, radii = spheres[..., :3], spheres[..., 3]
    min_corners = centers - radii.unsqueeze(-1)
    min_corners = min_corners.min(-2).values  # take min over spheres in the batch

    max_corners = centers + radii.unsqueeze(-1)
    max_corners = max_corners.max(-2).values  # take max over spheres in the batch

    aabb = torch.stack([min_corners, max_corners], dim=-2)
    return aabb


def _sphere_to_sphere_overlap(
    spheres_1: torch.Tensor,
    spheres_2: torch.Tensor,
    activation_distance: float | None = None,
) -> torch.Tensor:
    """Compute the overlap volume between two sets of spheres. Can be used as a collision distance function."""
    centers_1, radii_1 = spheres_1[..., :3], spheres_1[..., 3]
    centers_2, radii_2 = spheres_2[..., :3], spheres_2[..., 3]

    dist_matrix = torch.cdist(centers_1, centers_2)
    radii_sum = radii_1.unsqueeze(-1) + radii_2.unsqueeze(-2)
    overlap = radii_sum - dist_matrix

    if activation_distance is not None:
        overlap += activation_distance
    return torch.relu(overlap).sum((-2, -1))


def sphere_to_sphere_overlap(
    spheres_1: torch.Tensor,
    spheres_2: torch.Tensor,
    activation_distance: float | None = None,
    use_aabb_check: bool = False,
) -> torch.Tensor:
    """
    Compute the overlap volume between two sets of spheres. Can be used as a collision distance function. If
    use_aabb_check=True, the overlap is zero for batches of spheres whose AABBs don't intersect.
    """
    if not use_aabb_check:
        return _sphere_to_sphere_overlap(spheres_1, spheres_2, activation_distance)

    # Compute AABB for each batch of spheres
    aabb_1 = get_aabb_from_spheres(spheres_1)  # [b, *h, 2, 3]
    aabb_2 = get_aabb_from_spheres(spheres_2)  # [b, *h, 2, 3]

    # Check intersection
    min_1, max_1 = aabb_1.unbind(-2)
    min_2, max_2 = aabb_2.unbind(-2)
    intersect = (min_1 <= max_2).all(-1) & (max_1 >= min_2).all(-1)  # [b, *h]

    # Dense, then masked: computing only the intersecting batches needs host syncs a graph can't capture.
    # A NaN sphere on a non-intersecting batch gets NaN grads: where's zero grad meets its NaN partials.
    return torch.where(intersect, _sphere_to_sphere_overlap(spheres_1, spheres_2, activation_distance), 0.0)
