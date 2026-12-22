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

"""Collision costs of spheres against the scene, through cuRobo's ``SceneCollision``, and against other spheres."""

import torch

from curobo._src.geom.collision.buffer_collision import CollisionBuffer
from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
from curobo.scene import Scene
from curobo.types import DeviceCfg


class WorldCollisionCost:
    """A callable giving the ``[batch, horizon]`` scene collision cost of spheres, summed over the spheres."""

    def __init__(self, scene: Scene | SceneCollision, device_cfg: DeviceCfg):
        self.scene_collision = scene if isinstance(scene, SceneCollision) else SceneCollision.from_config(
            SceneCollisionCfg(device_cfg=device_cfg, scene_model=scene))
        self.device_cfg = device_cfg
        self.weight = device_cfg.to_device([1.0])
        self.activation_distance = device_cfg.to_device([0.0])  # a cost only where a sphere meets the scene

    def __call__(self, spheres: torch.Tensor) -> torch.Tensor:
        """Return the collision cost of query spheres ``[batch, horizon, num_spheres, 4]``."""
        # A new buffer per call, because the kernel writes in place the gradient and distance an earlier query returned.
        buffer = CollisionBuffer.from_shape(spheres.shape, self.device_cfg)
        per_sphere = self.scene_collision.get_sphere_distance_raw(
            spheres, buffer, self.weight, self.activation_distance, return_loss=True,
        )
        return per_sphere.sum(dim=-1)


def trim_to_scene(spheres: torch.Tensor, scene_cost: WorldCollisionCost) -> torch.Tensor:
    """Return the radii ``[n]`` that end an object's ``spheres`` ``[n, 4]``, placed where it rests, 1 um short of the
    scene they touch, a center ``d`` inside the scene getting less than ``-d``, which touches nothing."""
    def depth(radii):
        return scene_cost(torch.cat((spheres[:, :3], radii[:, None]), 1)[:, None, None].contiguous())[:, 0]

    rounding = 1e-6  # m, above float32's in placing the spheres
    reach = spheres[:, 3] + rounding
    overlap = depth(reach)
    trimmed = (reach - overlap).clamp(min=0) - depth(torch.zeros_like(reach)) - rounding
    return torch.where(overlap > 0, trimmed, spheres[:, 3])


def sphere_to_sphere_overlap(spheres_1: torch.Tensor, spheres_2: torch.Tensor) -> torch.Tensor:
    """Return the summed overlap depth between two sphere sets ``[..., n, 4]`` and ``[..., m, 4]``."""
    centers_1, radii_1 = spheres_1[..., :3], spheres_1[..., 3]
    centers_2, radii_2 = spheres_2[..., :3], spheres_2[..., 3]
    overlap = radii_1.unsqueeze(-1) + radii_2.unsqueeze(-2) - torch.cdist(centers_1, centers_2)
    return torch.relu(overlap).sum((-2, -1))
