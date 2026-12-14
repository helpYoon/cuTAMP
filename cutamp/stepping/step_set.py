"""The step set of relative stances the legs can stand in and swing to, and the URDF joint facts it reads."""

import hashlib
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional, Tuple

import numpy as np
from curobo.config_io import load_yaml

from cutamp.robots.curobo import curobo_cfg, source_urdf
from cutamp.robots.model import RobotModel, posture_sha1


def sole_half(model):
    """Half extents of ``model``'s sole rectangle."""
    return tuple(float(v) / 2 for v in model.sole_box)


def rho(model: RobotModel) -> float:
    """The metres of travel one radian of yaw counts as, the sole's half length."""
    return sole_half(model)[0]


class StepSetMismatch(ValueError):
    """Raised when the step set was built from other model content than the tree's."""


class StepSetGrid(NamedTuple):
    sdf: np.ndarray  # [nx, ny, nyaw] float32, metres, negative inside the kinematic set
    xs: np.ndarray  # [nx] m
    ys: np.ndarray  # [ny] m
    ps: np.ndarray  # [nyaw] rad


def _content(path: Path) -> bytes:
    """A model file's content without comments or layout, as canonical XML for a URDF and sorted JSON for YAML."""
    if path.suffix == ".urdf":
        return ET.canonicalize(from_file=str(path), with_comments=False, strip_text=True).encode()
    return json.dumps(load_yaml(str(path)), sort_keys=True).encode()


def step_set_fingerprint(model: RobotModel) -> str:
    """The sha256 of the cuRobo config, the URDF and collision spheres it names, and the human posture weights."""
    h = hashlib.sha256()
    kin = curobo_cfg(model)["robot_cfg"]["kinematics"]
    for p in (source_urdf(model), Path(kin["collision_spheres"]), model.cfg_path):
        h.update(_content(p))
    h.update(posture_sha1(json.loads(model.posture_path.read_text())).encode())
    return h.hexdigest()


def load_checked(path: Path, have: str, builder: str, mismatch: type):
    """``np.load(path)``, raising ``mismatch`` naming ``builder`` when its stored fingerprint is not ``have``."""
    z = np.load(path)
    stored = str(z["fingerprint"])
    if stored != have:
        raise mismatch(
            f"{path}: built from files with fingerprint {stored}, but the files in the tree have {have}; rebuild it "
            f"with python -B -m {builder}"
        )
    return z


def load_step_set(model: RobotModel) -> StepSetGrid:
    """``model``'s step set, raising :class:`StepSetMismatch` when it was built from other files."""
    z = load_checked(model.step.step_set, step_set_fingerprint(model), "builders.step_set.step_set", StepSetMismatch)
    return StepSetGrid(z["sdf"], z["xs"], z["ys"], z["ps"])


class UrdfJoint(NamedTuple):
    """A URDF joint's parent and child links, origin in the parent's frame, axis, and hard limits or None."""
    name: str
    parent: str
    child: str
    xyz: Tuple[float, float, float]
    rpy: Tuple[float, float, float]
    axis: Tuple[float, float, float]
    limit: Optional[Tuple[float, float]]


@lru_cache(maxsize=8)
def urdf_joints(model) -> dict:
    """The joints, by name, of the URDF ``model``'s cuRobo config names."""

    def floats(element, key, default):
        return tuple(float(v) for v in (default if element is None else element.get(key, default)).split())

    joints = {}
    for j in ET.parse(str(source_urdf(model))).getroot().findall("joint"):
        origin, limit = j.find("origin"), j.find("limit")
        joints[j.get("name")] = UrdfJoint(j.get("name"), j.find("parent").get("link"), j.find("child").get("link"),
                                          floats(origin, "xyz", "0 0 0"), floats(origin, "rpy", "0 0 0"),
                                          floats(j.find("axis"), "xyz", "1 0 0"),
                                          None if limit is None else (float(limit.get("lower")),
                                                                      float(limit.get("upper"))))
    return joints


@lru_cache(maxsize=4)
def hard_joint_limits(model: RobotModel) -> dict:
    """The hard ``(lower, upper)`` limits, by joint name, of the URDF joints that have them."""
    return {name: j.limit for name, j in urdf_joints(model).items() if j.limit is not None}
