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

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from curobo.scene import Cuboid, Obstacle

from cutamp.utils.common import action_4dof_to_mat4x4, pose_list_to_mat4x4, transform_points, transform_spheres
from cutamp.motion.approach import near_vertical
from cutamp.utils.placement import project_supported_placement

if TYPE_CHECKING:
    from cutamp.problem.tamp_world import TAMPWorld


AZIMUTH_CONE = math.pi / 3
"""The largest angle between a non-vertical grasp's horizontal approach and the stance-to-placement direction."""


def place_4dof_sampler(num_samples: int, surface: Obstacle) -> torch.Tensor:
    """Return ``[n, 4]`` world poses (x, y, z, yaw) uniform on ``surface``'s top face, with yaw uniform in [0, 2pi)."""
    if not isinstance(surface, Cuboid):
        raise NotImplementedError(f"Only Cuboid surfaces supported for now, not {type(surface)}")
    device = surface.device_cfg.device
    half = torch.tensor(surface.dims, device=device) / 2
    local = torch.cat(((2 * torch.rand(num_samples, 2, device=device) - 1) * half[:2],
                       half[2].expand(num_samples, 1)), dim=1)
    xyz = transform_points(local, pose_list_to_mat4x4(surface.pose).to(device))
    yaw = torch.rand(num_samples, 1, device=device) * 2 * torch.pi
    return torch.cat([xyz, yaw], dim=1)


_PLACE_DRAWS = 4  # the placements drawn per row, of which the least colliding is kept


def draw_placements(
    world: TAMPWorld, obj_spheres: torch.Tensor, surface: Obstacle, held: torch.Tensor, surface_bounds: torch.Tensor,
) -> torch.Tensor:
    """Return ``[n, 4]`` placements on ``surface``, one per grasp in ``held``, each the least colliding of
    ``_PLACE_DRAWS`` draws whose yaw turns a non-vertical grasp to approach from the robot's side."""
    n = held.shape[0]
    candidates = place_4dof_sampler(n * _PLACE_DRAWS, surface).to(held.device).view(n, _PLACE_DRAWS, 4)
    approach = held[:, :3, 2]
    away = candidates[..., :2] - world.stance_soles[:, :2, 3].mean(0)
    # phi_u is each draw's azimuth from the stance, and phi_g the grasp approach's azimuth in the object frame.
    phi_u, phi_g = torch.atan2(away[..., 1], away[..., 0]), torch.atan2(approach[:, 1:2], approach[:, :1])
    # psi is the yaw that turns the approach to within AZIMUTH_CONE of the direction from the stance.
    psi = phi_u - phi_g + (2 * torch.rand_like(phi_u) - 1) * AZIMUTH_CONE
    candidates[..., 3] = torch.where(near_vertical(approach)[:, None], candidates[..., 3],
                                     torch.remainder(psi, 2 * math.pi))
    candidates = project_supported_placement(candidates, obj_spheres, surface_bounds)
    world_from_obj = action_4dof_to_mat4x4(candidates)  # [n, k, 4, 4]
    collision = world.collision_fn(transform_spheres(obj_spheres, world_from_obj).contiguous())  # [n, k]
    return candidates[torch.arange(n, device=candidates.device), collision.argmin(-1)]
