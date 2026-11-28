"""Booster T2 planning model and Revo2 geometry for a bound hand preshape."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
import yourdfpy

from cutamp.utils.shapes import sample_support_aware_primitive_spheres

from . import RobotContainer
from .envelope import Envelope
from .t1 import Support, T1Model, _span, get_t1_kinematics


def load_t2_revo2_model(asset: Path, release_model: Path) -> T1Model:
    data = json.loads(release_model.read_text())
    names = tuple(data["names"])
    base = _span(names, [n for n in names if n.startswith("base_j_")])
    arm_types = ("shoulder", "elbow", "wrist")
    arms = {
        side: _span(names, [n for n in names if n.startswith(tuple(f"{side}_{j}_" for j in arm_types))])
        for side in ("left", "right")
    }
    body = _span(names, set(names) - set(names[base]) - set(names[arms["left"]]) - set(names[arms["right"]]))
    return T1Model(
        name="t2_revo2_fixed_feet",
        cfg_path=asset / "planner.yml",
        asset_root=asset,
        joint_names=names,
        base=base,
        body=body,
        left_arm=arms["left"],
        right_arm=arms["right"],
        home=tuple(data["home"]),
        support=Support("stance", (.09, .13), (.08, .12)),
        sole_frames=("left_sole_link", "right_sole_link"),
        sole_box=(.24, .10),
        # Twice the calibrated ankle collision geom half extents in the T2 MuJoCo model.
        foot_box=(.21582, .081772, .075232),
        envelope=Envelope("manufacturer_limits", hashlib.sha1((asset / "planner.urdf").read_bytes()).hexdigest(),
                          {}, None, None, None, {}, {}, {}),
    )


def _hand_mesh_cloud(hand_urdf, path):
    """Load each collision mesh's outer vertices in its registered link frame."""
    from scipy.spatial import ConvexHull
    import trimesh

    clouds = {}
    for name, link in hand_urdf.link_map.items():
        parts = []
        for collision in link.collisions:
            shape = collision.geometry.mesh
            if shape is None:
                raise ValueError(f"Expected a collision mesh for articulated Revo2 link {name!r}")
            mesh = trimesh.load_mesh(path.parent / shape.filename, process=False)
            if shape.scale is not None:
                mesh.apply_scale(shape.scale)
            if collision.origin is not None:
                mesh.apply_transform(collision.origin)
            vertices = np.unique(mesh.vertices, axis=0)
            parts.append(vertices[ConvexHull(vertices).vertices])
        if parts:
            clouds[name] = np.vstack(parts)
    if not clouds:
        raise ValueError(f"No collision meshes in articulated Revo2 asset {path}")
    return clouds


def load_t2_revo2_container(
    model,
    device_cfg,
    *,
    descriptor_dir: Path,
    finger_commands=None,
    articulated_hand_urdfs=None,
    check_loaded_support_mesh=False,
) -> RobotContainer:
    """Build the cuRobo model and geometry in the same tool frame used by the grasp bank."""
    kin = get_t1_kinematics(model, device_cfg)
    asset = model.asset_root
    urdf = yourdfpy.URDF.load(str(asset / "planner.urdf"), load_meshes=False)
    joints = {joint.name for joint in urdf.robot.joints}
    urdf.update_cfg({name: value for name, value in zip(model.joint_names, model.home, strict=True) if name in joints})
    collision = yaml.safe_load((asset / "planner-spheres.yml").read_text())["collision_spheres"]
    transforms, gripper_spheres, wrist_links, loaded, loaded_meshes = {}, {}, {}, {}, {}

    def spheres_at(arm, tool, hand_urdf=None):
        spheres = []
        for link, entries in collision.items():
            if not link.startswith(f"{arm}_") or not any(
                part in link for part in ("revo2", "thumb", "index", "middle", "ring", "pinky")
            ):
                continue
            if hand_urdf is None or link == f"{arm}_revo2_palm":
                tool_from_link = urdf.get_transform(link, tool)
            else:
                palm_from_link = hand_urdf.get_transform(link, f"{arm}_base_link")
                tool_from_link = urdf.get_transform(f"{arm}_revo2_palm", tool) @ palm_from_link
            for entry in entries:
                center = tool_from_link[:3, :3] @ entry["center"] + tool_from_link[:3, 3]
                spheres.append([*center, entry["radius"]])
        if not spheres:
            raise ValueError(f"No Revo2 collision spheres for the {arm} hand")
        return device_cfg.to_device(torch.tensor(spheres))

    for arm in ("left", "right"):
        tool = f"{arm}_base_link"
        palm = f"{arm}_revo2_palm"
        descriptor = json.loads((descriptor_dir / f"{arm}-descriptor.json").read_text())
        transforms[tool] = device_cfg.to_device(
            np.linalg.inv(np.asarray(descriptor["palm_from_G"])) @ urdf.get_transform(tool, palm)
        )
        gripper_spheres[tool] = spheres_at(arm, tool)
        wrist_links[arm] = (f"{arm}_wrist_roll_link", f"{arm}_wrist_pitch_link")
        if finger_commands is None or arm not in finger_commands:
            continue
        hand = finger_commands[arm]
        names = hand["active_joint_names"]
        grasp, squeeze = map(np.asarray, (hand["q_grasp"], hand["q_squeeze"]))
        neutral = np.asarray(hand["q_open"])
        hand_path = (articulated_hand_urdfs or {}).get(arm)
        hand_urdf = (yourdfpy.URDF.load(str(hand_path), load_meshes=False)
                     if hand_path is not None else urdf)
        if (not names or not set(names) <= set(hand_urdf.actuated_joint_names)
                or not all(n.startswith(arm + "_") for n in names)
                or any(q.shape != (len(names),) or not np.isfinite(q).all()
                       for q in (neutral, grasp, squeeze))):
            raise ValueError(f"Invalid loaded finger motion for {arm} Revo2")
        registered = None
        if check_loaded_support_mesh:
            if hand_path is None:
                raise ValueError(f"An articulated Revo2 asset is required for mesh support checks on {arm}")
            registered = _hand_mesh_cloud(hand_urdf, Path(hand_path))
            tool_from_palm = urdf.get_transform(palm, tool)
            mesh_samples = []
        samples = []
        for position in (grasp, (grasp + squeeze) / 2, squeeze):
            hand_urdf.update_cfg(dict(zip(names, position, strict=True)))
            samples.append(spheres_at(arm, tool, hand_urdf if hand_urdf is not urdf else None))
            if registered is not None:
                for link, vertices in registered.items():
                    pose = tool_from_palm @ hand_urdf.get_transform(link, f"{arm}_base_link")
                    mesh_samples.append(vertices @ pose[:3, :3].T + pose[:3, 3])
        if registered is not None:
            from scipy.spatial import ConvexHull

            vertices = np.vstack(mesh_samples)
            loaded_meshes[arm] = device_cfg.to_device(vertices[ConvexHull(vertices).vertices])
        if hand_urdf is urdf:
            urdf.update_cfg(dict(zip(names, neutral, strict=True)))
        loaded[arm] = torch.cat(samples)
    return RobotContainer(model, kin, kin.get_joint_limits().position, list(transforms), transforms,
                          gripper_spheres, wrist_links, sample_support_aware_primitive_spheres, loaded, loaded_meshes)
