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


def load_t2_revo2_container(model, device_cfg, *, descriptor_dir: Path, finger_commands=None) -> RobotContainer:
    """Build the cuRobo model and geometry in the same tool frame used by the grasp bank."""
    kin = get_t1_kinematics(model, device_cfg)
    asset = model.asset_root
    urdf = yourdfpy.URDF.load(str(asset / "planner.urdf"), load_meshes=False)
    joints = {joint.name for joint in urdf.robot.joints}
    urdf.update_cfg({name: value for name, value in zip(model.joint_names, model.home, strict=True) if name in joints})
    collision = yaml.safe_load((asset / "planner-spheres.yml").read_text())["collision_spheres"]
    transforms, gripper_spheres, wrist_links, loaded = {}, {}, {}, {}

    def spheres_at(arm, tool):
        spheres = []
        for link, entries in collision.items():
            if not link.startswith(f"{arm}_") or not any(
                part in link for part in ("revo2", "thumb", "index", "middle", "ring", "pinky")
            ):
                continue
            tool_from_link = urdf.get_transform(link, tool)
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
        if (not names or not set(names) <= joints or not all(n.startswith(arm + "_") for n in names)
                or any(q.shape != (len(names),) or not np.isfinite(q).all()
                       for q in (neutral, grasp, squeeze))):
            raise ValueError(f"Invalid loaded finger motion for {arm} Revo2")
        samples = []
        for position in (grasp, (grasp + squeeze) / 2, squeeze):
            urdf.update_cfg(dict(zip(names, position, strict=True)))
            samples.append(spheres_at(arm, tool))
        urdf.update_cfg(dict(zip(names, neutral, strict=True)))
        loaded[arm] = torch.cat(samples)
    return RobotContainer(model, kin, kin.get_joint_limits().position, list(transforms), transforms,
                          gripper_spheres, wrist_links, sample_support_aware_primitive_spheres, loaded)
