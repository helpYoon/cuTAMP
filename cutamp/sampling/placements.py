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
"""The placement draw's yaws turn a held grasp whose approach isn't near vertical (``VERTICAL_CONE``) to come from the robot's
side: its horizontal direction within this angle of the direction from the stance to the placement."""


def place_4dof_sampler(num_samples: int, surface: Obstacle) -> torch.Tensor:  # [n, 4]
    """``[n, 4]`` poses (x, y, z, yaw) in the world frame: xy uniform on ``surface``'s top face, z on that face, yaw
    uniform in [0, 2pi). This does not yet fully support surfaces with yaw."""
    if not isinstance(surface, Cuboid):
        raise NotImplementedError(f"Only Cuboid surfaces supported for now, not {type(surface)}")
    device = surface.device_cfg.device
    half = torch.tensor(surface.dims, device=device) / 2
    local = torch.cat(((2 * torch.rand(num_samples, 2, device=device) - 1) * half[:2],
                       half[2].expand(num_samples, 1)), dim=1)
    xyz = transform_points(local, pose_list_to_mat4x4(surface.pose).to(device))
    yaw = torch.rand(num_samples, 1, device=device) * 2 * torch.pi
    return torch.cat([xyz, yaw], dim=1)


_PLACE_DRAWS = 4


def draw_placements(
    world: TAMPWorld, obj_spheres: torch.Tensor, surface: Obstacle, held: torch.Tensor, surface_bounds: torch.Tensor,
) -> torch.Tensor:
    """``[n, 4]``: a placement on ``surface`` of the object with spheres ``obj_spheres`` for each row of ``held``
    ``[n, 4, 4]``, the row's grasp of it (G in the object frame). Of ``_PLACE_DRAWS`` candidates whose xy come from
    ``place_4dof_sampler``, each set on the surface inside ``surface_bounds`` (its box ``[2, 3]``,
    :func:`cutamp.utils.placement.project_supported_placement`), the row keeps the one whose spheres collide least
    with the scene (``world.collision_fn``).

    Each candidate's yaw follows the grasp: ψ = φ_u - φ_g + U(-AZIMUTH_CONE, AZIMUTH_CONE), with φ_g the azimuth of
    the grasp's approach Z_G in the object frame and φ_u that of the candidate's xy minus the stance's (the mean of
    ``world.stance_soles``). The world approach, ψ + φ_g, then comes from the robot's side, within ``AZIMUTH_CONE`` of
    the direction from the stance to the placement. A near-vertical grasp keeps the sampler's uniform yaw."""
    n = held.shape[0]
    candidates = place_4dof_sampler(n * _PLACE_DRAWS, surface).to(held.device).view(n, _PLACE_DRAWS, 4)
    approach = held[:, :3, 2]
    away = candidates[..., :2] - world.stance_soles[:, :2, 3].mean(0)
    phi_u, phi_g = torch.atan2(away[..., 1], away[..., 0]), torch.atan2(approach[:, 1:2], approach[:, :1])
    psi = phi_u - phi_g + (2 * torch.rand_like(phi_u) - 1) * AZIMUTH_CONE
    candidates[..., 3] = torch.where(near_vertical(approach)[:, None], candidates[..., 3],
                                     torch.remainder(psi, 2 * math.pi))
    candidates = project_supported_placement(candidates, obj_spheres, surface_bounds)
    world_from_obj = action_4dof_to_mat4x4(candidates)  # [n, k, 4, 4]
    collision = world.collision_fn(transform_spheres(obj_spheres, world_from_obj).contiguous())  # [n, k]
    return candidates[torch.arange(n, device=candidates.device), collision.argmin(-1)]
