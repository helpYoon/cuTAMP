"""The kinematic set of a step: which relative stances the legs can stand in and swing to.

A relative stance ``c = (x, y, yaw)`` is the swung (left) sole's pose in the planted (right) sole's frame; a right swing
reads the mirror. The set is computed from a robot's planning model on a grid and stored as a signed distance (metres,
negative inside, yaw counted at :func:`rho` per radian). Every robot fact it uses is read from the model's files: the
sole box from its URDF, the home width and the mid-sole from its cuRobo YAML, the limits from cuRobo, the IK's joint
weights from ``human_posture.json``. :func:`step_set_fingerprint` hashes what those files say; :func:`load_step_set`
refuses an asset built from other content. The set is built offline by ``builders/step_set/step_set.py``.
"""

import hashlib
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from curobo.config_io import load_yaml

from cutamp.robots.model import RobotModel, posture_sha1


def rho(model: RobotModel) -> float:
    """m per rad: a yaw change counted as travel of the sole's toe; a robot fact (the sole's half length)."""
    return model.sole_box[0] / 2


class StepSetMismatch(ValueError):
    """The asset was built from other model content than the tree's."""


class StepSetGrid(NamedTuple):
    sdf: np.ndarray  # [nx, ny, nyaw] float32, metres, negative inside the kinematic set
    xs: np.ndarray  # [nx] m
    ys: np.ndarray  # [ny] m
    ps: np.ndarray  # [nyaw] rad
    rho: float  # m per rad


def _content(path: Path) -> bytes:
    """What a model file says, without its comments or layout: a URDF as canonical XML, a YAML file as JSON with
    sorted keys."""
    if path.suffix == ".urdf":
        return ET.canonicalize(from_file=str(path), with_comments=False, strip_text=True).encode()
    return json.dumps(load_yaml(str(path)), sort_keys=True).encode()


def step_set_fingerprint(model: RobotModel) -> str:
    """sha256 over what the set is built from, comments and layout left out: the files the model's cuRobo config
    names (``urdf_path``, ``collision_spheres``), that config, the human posture weights the IK's levels read
    (:func:`~cutamp.robots.model.posture_sha1` of ``human_posture.json``) and the model's envelope."""
    h = hashlib.sha256()
    kin = load_yaml(str(model.cfg_path))["robot_cfg"]["kinematics"]
    for p in (model.asset_root / kin["urdf_path"], model.asset_root / kin["collision_spheres"], model.cfg_path):
        h.update(_content(p))
    h.update(posture_sha1(json.loads((model.cfg_path.parent / "human_posture.json").read_text())).encode())
    h.update(json.dumps([model.envelope.name, model.envelope.joint_ranges], sort_keys=True).encode())
    return h.hexdigest()


def load_step_set(model: RobotModel) -> StepSetGrid:
    """``model``'s step set (``model.step.step_set``); raises :class:`StepSetMismatch` when it was built from other
    model files than the ones in the tree."""
    path = model.step.step_set
    z = np.load(path)
    stored, have = str(z["fingerprint"]), step_set_fingerprint(model)
    if stored != have:
        raise StepSetMismatch(
            f"{path}: built from model files with fingerprint {stored}, but the files in the tree "
            f"have {have}; rebuild it with python -B -m builders.step_set.step_set --robot {model.robot}"
        )
    return StepSetGrid(z["sdf"], z["xs"], z["ys"], z["ps"], float(z["rho"]))


@lru_cache(maxsize=4)
def source_urdf(model: RobotModel) -> Path:
    """The URDF the model's cuRobo config names (``kinematics.urdf_path``): the file itself, before any envelope cuts
    it."""
    return model.asset_root / load_yaml(str(model.cfg_path))["robot_cfg"]["kinematics"]["urdf_path"]


@lru_cache(maxsize=4)
def hard_joint_limits(model: RobotModel) -> dict:
    """``{joint: (lower, upper)}``: the hard limits of the joints that have them in :func:`source_urdf`."""
    return {
        j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
        for j in ET.parse(str(source_urdf(model))).getroot().findall("joint")
        if j.find("limit") is not None
    }
