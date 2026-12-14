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

import glob
import os
from typing import Dict, List, ClassVar, Set, Tuple

import numpy as np
import yaml
from curobo.scene import Cuboid, Obstacle, Cylinder, Mesh

from cutamp.domain.domain import FLUENTS
from cutamp.task_planning.base_structs import State


class TAMPEnvironment:
    """A scene: its movable and static objects, their types, the goal and how the robot starts."""

    _known_types: ClassVar[Set[str]] = {"Movable", "Surface"}

    def __init__(
        self,
        name: str,
        movables: List[Obstacle],
        statics: List[Obstacle],
        type_to_objects: Dict[str, List[Obstacle]],
        goal_state: State,
        robot_start: str = "home",
        demo_seed: int | None = None,
    ):
        self.name = name
        self.movables = movables
        self.statics = statics
        self.type_to_objects = type_to_objects
        self.goal_state = goal_state
        if robot_start not in ("home", "synthetic_standing"):
            raise ValueError(f"Unknown robot_start {robot_start!r}; use 'home' or 'synthetic_standing'")
        self.robot_start = robot_start
        if demo_seed is not None and (type(demo_seed) is not int or not -(2**63) <= demo_seed < 2**64):
            raise ValueError("demo_seed must be an integer in the range accepted by torch.manual_seed")
        self.demo_seed = demo_seed

        movable_names = {obj.name for obj in movables}
        static_names = {obj.name for obj in statics}
        intersection = movable_names.intersection(static_names)
        if intersection:
            raise ValueError(f"Objects cannot be both movable and static: {intersection}")

        for obj_type in type_to_objects:
            if obj_type not in self._known_types:
                raise ValueError(f"Unknown object type: {obj_type}")


# The thickness of the table top ``raise_surface_height`` adds.
TABLE_THICKNESS = 0.03

# The obstacle class of each geometry key in a scene file.
_key_to_factory = {
    "cuboid": Cuboid,
    "cylinder": Cylinder,
    "mesh": Mesh,
}


def load_env(env_path: str) -> TAMPEnvironment:
    """Return the TAMPEnvironment that the scene YAML file at ``env_path`` describes."""
    if not os.path.exists(env_path):
        raise FileNotFoundError(f"Environment file not found: {env_path}")

    with open(env_path, "r") as f:
        env_dict = yaml.safe_load(f)

    for key in ["name", "geometries", "types"]:
        if key not in env_dict:
            raise ValueError(f"Key {key} not found in environment file")

    name_to_obj = {}
    for key, obj_dicts in env_dict["geometries"].items():
        if key not in _key_to_factory:
            raise ValueError(f"Unknown shape type: {key}")
        cls = _key_to_factory[key]
        for name, obj_dict in obj_dicts.items():
            if name in name_to_obj:
                raise ValueError(f"Cannot have duplicate object names: {name}")
            if "pose" in obj_dict:  # normalizes the wxyz quaternion
                q = np.array(obj_dict["pose"][3:7], dtype=float)
                obj_dict["pose"] = [float(v) for v in obj_dict["pose"][:3]] + (q / np.linalg.norm(q)).tolist()
            if cls is Mesh and not os.path.isabs(obj_dict["file_path"]):
                obj_dict["file_path"] = os.path.join(os.path.dirname(os.path.realpath(env_path)), obj_dict["file_path"])
            obj = cls(name=name, **obj_dict)
            name_to_obj[name] = obj

    type_to_objects = {}
    for obj_type, objects in env_dict["types"].items():
        for obj in objects:
            if obj not in name_to_obj:
                raise ValueError(f"Object {obj} not found in geometries")
        type_to_objects[obj_type] = [name_to_obj[obj] for obj in objects]

    # Objects of type Movable are movables, and every other object is static.
    movables, statics = [], []
    for obj in name_to_obj.values():
        if obj in type_to_objects["Movable"]:
            movables.append(obj)
        else:
            statics.append(obj)

    name_to_fluent = {fluent.name: fluent for fluent in FLUENTS}
    goal_state = set()
    for atom_dict in env_dict["goal"]:
        if not (isinstance(atom_dict, dict) and len(atom_dict) == 1):
            raise ValueError(f"Goal atom should be a dict of length 1, not {atom_dict}")

        for fluent_name, values in atom_dict.items():
            if fluent_name not in name_to_fluent:
                raise ValueError(f"Unknown fluent: {fluent_name}")
            fluent = name_to_fluent[fluent_name]
            if len(values) != len(fluent.parameters):
                raise ValueError(f"Expected {len(fluent.parameters)} values for {fluent_name}, got {values}")
            goal_atom = fluent.ground(*values)
            goal_state.add(goal_atom)
    goal_state = frozenset(goal_state)

    env = TAMPEnvironment(
        name=env_dict["name"],
        movables=movables,
        statics=statics,
        type_to_objects=type_to_objects,
        goal_state=goal_state,
        robot_start=env_dict.get("robot_start", "home"),
        demo_seed=env_dict.get("demo_seed"),
    )
    return env


def raise_surface_height(env: TAMPEnvironment, height: float) -> TAMPEnvironment:
    """Raise every movable and surface of ``env`` by ``height`` metres in place on an added static ``table`` top, or
    leave ``env`` as it is at height 0."""
    if height == 0.0:
        return env
    targets = list(env.movables) + list(env.type_to_objects.get("Surface", []))
    if any(obj.name == "table" for obj in env.movables + env.statics):
        raise ValueError(f"{env.name} already has an object named 'table', the name of the table top that "
                         "raise_surface_height adds")
    lifted = {obj.name for obj in targets}
    left = [obj.name for obj in env.statics if obj.name != "floor" and obj.name not in lifted]
    if left:
        raise ValueError(f"{env.name}'s statics {', '.join(left)} would stay put while its movables and Surfaces rise "
                         f"{height} m: at a nonzero surface height only the floor and the Surfaces may be static")
    unique = list({id(obj): obj for obj in targets}.values())  # an object could be both movable and a surface
    for obj in unique:
        obj.pose[2] += height
    env.statics.append(_table_top(unique, height))
    return env


def _xy_half_extents(obj: Obstacle) -> Tuple[float, float]:
    """Return the half extents of ``obj``'s axis-aligned xy box at its pose."""
    w, z = obj.pose[3], obj.pose[6]
    if isinstance(obj, Cuboid):
        yaw = 2 * np.arctan2(z, w)  # the scenes only yaw their objects
        c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
        return (c * obj.dims[0] + s * obj.dims[1]) / 2, (s * obj.dims[0] + c * obj.dims[1]) / 2
    if isinstance(obj, Cylinder):
        return obj.radius, obj.radius
    if isinstance(obj, Mesh):  # the posed vertices' farthest reach from the xy position
        x, y = np.abs(obj.get_trimesh_mesh(transform_with_pose=True).vertices[:, :2] - obj.pose[:2]).max(axis=0)
        return float(x), float(y)
    raise NotImplementedError(f"No table footprint for {type(obj)} {obj.name}")


def _table_top(objs: List[Obstacle], height: float) -> Cuboid:
    """Return the ``table`` top under the xy boxes of ``objs``, its top at ``height``."""
    half = [_xy_half_extents(o) for o in objs]
    lo = np.min([[o.pose[0] - hx, o.pose[1] - hy] for o, (hx, hy) in zip(objs, half)], axis=0)
    hi = np.max([[o.pose[0] + hx, o.pose[1] + hy] for o, (hx, hy) in zip(objs, half)], axis=0)
    cx, cy = (lo + hi) / 2
    return Cuboid(
        name="table",
        dims=[float(hi[0] - lo[0]), float(hi[1] - lo[1]), TABLE_THICKNESS],
        pose=[float(cx), float(cy), height - TABLE_THICKNESS / 2, 1, 0, 0, 0],
        color=[160, 160, 160],
    )


def _get_object_dict(obj: Obstacle) -> Tuple[str, dict]:
    """Return ``obj``'s geometry key and its scene-file dictionary."""
    if obj.scale is not None:
        raise NotImplementedError(f"{obj.name} should not have a scale")
    if obj.texture is not None:
        raise NotImplementedError(f"{obj.name} should not have a texture")
    if isinstance(obj, Cuboid):
        return "cuboid", {
            "dims": obj.dims,
            "pose": obj.pose,
            "color": obj.color,
        }
    elif isinstance(obj, Cylinder):
        return "cylinder", {
            "radius": obj.radius,
            "height": obj.height,
            "pose": obj.pose,
            "color": obj.color,
        }
    elif isinstance(obj, Mesh):
        if obj.file_path is None:  # meshes come from files and are pre-scaled
            raise NotImplementedError(f"{obj.name} is a mesh without a file_path")
        return "mesh", {"file_path": obj.file_path, "pose": obj.pose, "color": obj.color}
    raise NotImplementedError(f"Unsupported object type: {type(obj)}")


def get_env_dict(env: TAMPEnvironment) -> dict:
    """Return ``env`` as a scene-file dictionary."""
    geometries = {}
    for obj in env.movables + env.statics:
        geo_type, obj_dict = _get_object_dict(obj)
        if geo_type not in geometries:
            geometries[geo_type] = {}
        geometries[geo_type][obj.name] = obj_dict

    env_dict = {
        "name": env.name,
        "robot_start": env.robot_start,
        "geometries": geometries,
        "types": {obj_type: [obj.name for obj in objs] for obj_type, objs in env.type_to_objects.items()},
        "goal": [{goal_atom.fluent.name: goal_atom.values} for goal_atom in env.goal_state],
    }
    if env.demo_seed is not None:
        env_dict["demo_seed"] = env.demo_seed
    return env_dict


def get_env_dir() -> str:
    """Return the directory holding the scene files."""
    return os.path.dirname(__file__)


def resolve_env_path(arg: str) -> str:
    """Return the scene path for ``--env`` ``arg``, an existing file or a shipped scene named by path or by a name
    only one set holds."""
    if os.path.isfile(arg):
        return arg
    name = arg.removesuffix(".yml") + ".yml"
    path = os.path.join(get_env_dir(), name)
    # realpath counts a benchmark/ link and the scene it links to once.
    in_sets = [] if os.path.isfile(path) or os.sep in name else sorted(
        {os.path.realpath(p) for p in glob.glob(os.path.join(get_env_dir(), "*", name))})
    return os.path.realpath(in_sets[0] if len(in_sets) == 1 else path)
