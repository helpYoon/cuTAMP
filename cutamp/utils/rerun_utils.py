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

from typing import Union, cast

import numpy as np
import rerun as rr
import trimesh

from curobo.scene import Mesh as CuroboMesh, Obstacle

AXIS_LENGTH = 0.075  # Length of a logged frame's axes, in metres.


def clean_rerun_path(path: str) -> str:
    """Return ``path`` as a rerun entity path, with dots made underscores and no leading slash."""
    path = path.replace(".", "_")
    path = path.lstrip("/")
    return path


def trimesh_to_rerun(
    geometry: Union[trimesh.PointCloud, trimesh.Trimesh],
) -> Union[rr.Points3D, rr.Mesh3D]:
    """Convert a trimesh point cloud or mesh to a rerun archetype."""
    if isinstance(geometry, trimesh.PointCloud):
        return rr.Points3D(positions=geometry.vertices, colors=geometry.colors)
    elif isinstance(geometry, trimesh.Trimesh):
        mesh = geometry
        vertex_colors = None
        albedo_factor = None
        if hasattr(mesh.visual, "vertex_colors"):
            colors = mesh.visual.vertex_colors
            if len(colors) == 4:
                # One color for the whole mesh is its albedo factor.
                albedo_factor = np.array(colors)
            else:
                vertex_colors = colors
        elif hasattr(mesh.visual, "material"):
            # Rerun takes only the material's albedo.
            trimesh_material = mesh.visual.material
            albedo_factor = trimesh_material.main_color
        else:
            raise NotImplementedError("Couldn't determine mesh color or material")

        return rr.Mesh3D(
            vertex_positions=mesh.vertices,
            vertex_colors=vertex_colors,
            vertex_normals=mesh.vertex_normals,
            triangle_indices=mesh.faces,
            albedo_factor=albedo_factor,
        )
    else:
        raise NotImplementedError(f"Unsupported trimesh geometry: {type(geometry)}")


def log_scene(scene: trimesh.Scene, node: str, path: str, add_mesh: bool) -> None:
    """Log a trimesh scene to rerun."""
    path = clean_rerun_path(path + "/" + node)

    parent = scene.graph.transforms.parents.get(node)
    children = scene.graph.transforms.children.get(node)

    node_data = scene.graph.get(frame_to=node, frame_from=parent)

    if node_data:
        if parent:
            # The 4x4 homogeneous transform from the parent to this node.
            world_from_mesh = node_data[0]
            rr.log(
                path,
                rr.Transform3D(
                    translation=world_from_mesh[:3, 3],
                    mat3x3=world_from_mesh[:3, :3],
                    axis_length=0.0,
                ),
            )

        if add_mesh:
            mesh = cast(trimesh.Trimesh, scene.geometry.get(node_data[1]))
            # Static, so the mesh is logged once.
            if mesh:
                rr.log(path, trimesh_to_rerun(mesh), static=True)

    if children:
        for child in children:
            log_scene(scene, child, path, add_mesh)


def curobo_to_rerun(entity: CuroboMesh) -> Union[rr.Mesh3D, rr.Asset3D]:
    """Convert a cuRobo entity to a rerun entity that can be logged."""
    if not isinstance(entity, CuroboMesh):
        raise NotImplementedError(f"Entity of {type(entity)} not supported yet")

    mesh = entity

    if mesh.file_path is not None:
        rr_mesh = rr.Asset3D(path=mesh.file_path)
    else:
        if not mesh.vertex_normals:
            # Vertex normals give the mesh smooth shading.
            vertex_normals = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).vertex_normals
        else:
            vertex_normals = mesh.vertex_normals

        rr_mesh = rr.Mesh3D(
            vertex_positions=mesh.vertices,
            triangle_indices=mesh.faces,
            vertex_normals=vertex_normals,
            vertex_colors=mesh.vertex_colors,
        )
    return rr_mesh


def pose_list_to_transform3d(pose: Union[list[float], None], axis_length: Union[float, None] = None) -> rr.Transform3D:
    """Convert a cuRobo pose list ``[x, y, z, qw, qx, qy, qz]`` to a rerun transform, the identity for None."""
    if pose is None:
        return rr.Transform3D()

    quat_wxyz = pose[3:]
    quat_xyzw = [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
    return rr.Transform3D(translation=pose[:3], quaternion=quat_xyzw, axis_length=axis_length)


def log_curobo_pose_to_rerun(key: str, obj: Obstacle, static_transform: bool, log_arrows: bool = False):
    """Log a cuRobo obstacle's pose under ``key``."""
    rr.log(
        key,
        pose_list_to_transform3d(obj.pose, axis_length=AXIS_LENGTH if log_arrows else None),
        static=static_transform,
    )


def log_curobo_mesh_to_rerun(key: str, mesh: CuroboMesh, static_transform: bool):
    """Log a cuRobo mesh and its pose under ``key``."""
    log_curobo_pose_to_rerun(key, mesh, static_transform)
    rr.log(key, curobo_to_rerun(mesh), static=True)
