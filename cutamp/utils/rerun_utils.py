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

"""Rerun logging helpers, partly adapted from
https://github.com/rerun-io/rerun/blob/main/examples/python/ros_node/rerun_urdf.py and
https://github.com/williamshen-nz/rerun-robotics/blob/main/rerun_robotics/rerun_urdf.py."""

import rerun as rr
import trimesh

AXIS_LENGTH = 0.075  # Length of a logged frame's axes, in metres.


def clean_rerun_path(path: str) -> str:
    """Return ``path`` as a rerun entity path, with dots made underscores and no leading slash."""
    path = path.replace(".", "_")
    path = path.lstrip("/")
    return path


def trimesh_to_rerun(mesh: trimesh.Trimesh) -> rr.Mesh3D:
    """Return ``mesh`` as a rerun mesh, coloured by its vertex colours or else its material's albedo."""
    vertex_colors = None
    albedo_factor = None
    if hasattr(mesh.visual, "vertex_colors"):
        vertex_colors = mesh.visual.vertex_colors
    elif hasattr(mesh.visual, "material"):
        # Rerun takes only the material's albedo.
        albedo_factor = mesh.visual.material.main_color
    else:
        raise NotImplementedError("Couldn't determine mesh color or material")

    return rr.Mesh3D(
        vertex_positions=mesh.vertices,
        vertex_colors=vertex_colors,
        vertex_normals=mesh.vertex_normals,
        triangle_indices=mesh.faces,
        albedo_factor=albedo_factor,
    )


def scene_nodes(scene: trimesh.Scene, node: str, path: str):
    """Yield ``node`` and every node below it in ``scene`` as its rerun path under ``path``, its transform from its
    parent (None at ``node``) and its geometry name."""
    stack = [(node, path)]
    while stack:
        node, path = stack.pop()
        path = clean_rerun_path(f"{path}/{node}")
        parent = scene.graph.transforms.parents.get(node)
        transform, geometry = scene.graph.get(frame_to=node, frame_from=parent)
        yield path, transform if parent else None, geometry
        stack.extend((child, path) for child in scene.graph.transforms.children.get(node, ()))


def log_scene(scene: trimesh.Scene, node: str, path: str, add_mesh: bool) -> None:
    """Log each node's transform from its parent and, if ``add_mesh``, its mesh as static, from ``node`` down."""
    for node_path, transform, geometry in scene_nodes(scene, node, path):
        if transform is not None:
            rr.log(node_path, rr.Transform3D(translation=transform[:3, 3], mat3x3=transform[:3, :3], axis_length=0.0))
        mesh = scene.geometry.get(geometry) if add_mesh else None
        if mesh is not None:
            rr.log(node_path, trimesh_to_rerun(mesh), static=True)
