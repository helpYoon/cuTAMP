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

"""Collision spheres sampled on an object's surface."""

import logging
import time
from collections import defaultdict

import torch
import trimesh
from heapq import heappush, heappop

from curobo.scene import Obstacle

_log = logging.getLogger(__name__)


N_SPHERES = 50  # the most spheres an object gets
SPHERE_RADIUS = 0.005  # m: each sphere's radius
N_SAMPLES = 1000  # the surface points the spheres are picked from


def sample_greedy_surface_spheres(obj: Obstacle) -> torch.Tensor:
    """Return up to ``N_SPHERES`` roughly non-overlapping spheres ``[n, 4]`` on ``obj``'s surface, picked greedily."""
    start_time = time.perf_counter()
    mesh = obj.get_trimesh_mesh()  # in the object's frame

    # The fixed seed gives every process the same spheres.
    n_pts = trimesh.sample.sample_surface(mesh, N_SAMPLES, seed=0)[0]
    cloud = trimesh.PointCloud(n_pts)

    # Each sampled point's neighbors within one sphere radius.
    pairs = cloud.kdtree.query_pairs(SPHERE_RADIUS, eps=1e-6)
    neighbors = defaultdict(set)
    for idx1, idx2 in pairs:
        neighbors[idx1].add(idx2)
        neighbors[idx2].add(idx1)

    # Keep the point with the most neighbors left, then drop those neighbors, until N_SPHERES are kept.
    selected = []
    queue = []
    for idx in neighbors:
        heappush(queue, (-len(neighbors[idx]), idx))

    while queue and (len(selected) < N_SPHERES):
        num, idx = heappop(queue)
        if len(neighbors[idx]) != -num:
            heappush(queue, (-len(neighbors[idx]), idx))
            continue

        for idx2 in list(neighbors[idx]):
            for idx3 in neighbors[idx2]:
                neighbors[idx3].discard(idx2)
            del neighbors[idx2]
        del neighbors[idx]
        selected.append(idx)

    selected_points = n_pts[selected]
    radii = torch.full((len(selected_points), 1), SPHERE_RADIUS)
    result = torch.cat([torch.tensor(selected_points, dtype=torch.float32), radii], dim=1)
    _log.debug(f"Sampled {len(result)} spheres for {obj.name} in {time.perf_counter() - start_time:.3f}s")
    return result
