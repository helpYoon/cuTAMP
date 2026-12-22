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
import math
import time
from collections import defaultdict
from heapq import heappop, heappush

import numpy as np
import torch
import trimesh
from curobo.scene import Obstacle

_log = logging.getLogger(__name__)


N_SPHERES = 50  # the most spheres an object's surface gets
N_EDGE_SPHERES = 100  # the most spheres its edges get on top while it is held
SPHERE_RADIUS = 0.005  # m: each sphere's radius
N_SAMPLES = 1000  # the surface points the spheres are picked from
SHARP_EDGE = np.pi / 4  # rad: the turn between two faces that makes an edge, a round side's facets turning less
EDGE_STEP = 0.001  # m between the edge points the edge spheres are picked from


def _greedy_spheres(points: np.ndarray, reach: float, most: int) -> torch.Tensor:
    """Return up to ``most`` spheres ``[n, 4]`` centered on ``points`` ``[p, 3]``, each picked for the most points within
    ``reach`` that no sphere before it reaches."""
    pairs = trimesh.PointCloud(points).kdtree.query_pairs(reach, eps=1e-6)
    neighbors = defaultdict(set)
    for idx1, idx2 in pairs:
        neighbors[idx1].add(idx2)
        neighbors[idx2].add(idx1)

    # Keep the point with the most neighbors left, then drop those neighbors, until ``most`` are kept.
    selected = []
    queue = []
    for idx in neighbors:
        heappush(queue, (-len(neighbors[idx]), idx))

    while queue and (len(selected) < most):
        num, idx = heappop(queue)
        if idx not in neighbors:  # already reached
            continue
        if len(neighbors[idx]) != -num:
            heappush(queue, (-len(neighbors[idx]), idx))
            continue

        for idx2 in list(neighbors[idx]):
            for idx3 in neighbors[idx2]:
                neighbors[idx3].discard(idx2)
            del neighbors[idx2]
        del neighbors[idx]
        selected.append(idx)

    radii = torch.full((len(selected), 1), SPHERE_RADIUS)
    return torch.cat([torch.tensor(points[selected], dtype=torch.float32), radii], dim=1)


def sample_greedy_surface_spheres(obj: Obstacle) -> torch.Tensor:
    """Return up to ``N_SPHERES`` roughly non-overlapping spheres ``[n, 4]`` on ``obj``'s surface, picked greedily."""
    start_time = time.perf_counter()
    mesh = obj.get_trimesh_mesh()  # in the object's frame
    # The fixed seed gives every process the same spheres.
    result = _greedy_spheres(trimesh.sample.sample_surface(mesh, N_SAMPLES, seed=0)[0], SPHERE_RADIUS, N_SPHERES)
    _log.debug(f"Sampled {len(result)} spheres for {obj.name} in {time.perf_counter() - start_time:.3f}s")
    return result


def sample_edge_spheres(obj: Obstacle) -> torch.Tensor:
    """Return up to ``N_EDGE_SPHERES`` spheres ``[n, 4]`` that together hold ``obj``'s sharp edges."""
    mesh = obj.get_trimesh_mesh()  # in the object's frame
    ends = mesh.vertices[mesh.face_adjacency_edges[mesh.face_adjacency_angles > SHARP_EDGE]]  # [e, 2, 3]
    if not len(ends):
        return torch.empty((0, 4))
    points = [a + np.linspace(0, 1, math.ceil(np.linalg.norm(b - a) / EDGE_STEP) + 1)[:, None] * (b - a) for a, b in ends]
    # Half a step short of the radius, for the edge between two points.
    return _greedy_spheres(np.unique(np.concatenate(points), axis=0), SPHERE_RADIUS - EDGE_STEP / 2, N_EDGE_SPHERES)
