"""The robot planning model type and the poses, heights and hand transforms computed from it alone."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import roma
import torch

from curobo.types import DeviceCfg


@dataclass(frozen=True)
class StepFacts:
    """A stepping robot's step files and the range of swung-sole poses, in the planted sole's frame, it may be sent."""
    bundle: Path                         # the frozen step controller and learned model
    step_set: Path                       # the kinematic step set
    step_region: Path                    # where the step model accepts a step from standing
    reach_map: Path                      # the hand reach map
    x_max: float                         # the largest |x| of the landed sole, m
    y_range: Tuple[float, float]         # the landed sole's y range for a left swing, m
    yaw_range: Tuple[float, float]       # the landed sole's yaw range, toes out positive, rad
    travel: Tuple[float, float]          # the swung sole's travel range, m
    sole_gap: float                      # the gap between the two sole rectangles, m
    lag: int                             # the nominal actuator delay, in physics substeps


#: Reach in arm lengths from the shoulder up to which people use the arm alone, from
#: ``builders/posture_weights/human_reach_curve.json``.
ARM_ALONE = 0.9
#: The arm-alone sphere's outer angle to the reaching side and the trunk turn that carries it, degrees, from
#: ``builders/posture_weights/human_pick_region.json``.
FRONT_OUTER_DEG, WAIST_TURN_DEG = 45.0, 20.0
#: The height, in standing shoulder heights, at and below which the comfort region has a low pick disc.
LOW_TOP = 0.635
#: The floor and table pick discs, each (height in shoulder heights, ahead of the ankles, to the reaching side, radius).
LOW_SPOTS = ((0.100, 0.661, 0.209, 0.167), (0.599, 0.774, 0.156, 0.140))


@dataclass(frozen=True)
class ComfortReach:
    """Where the robot reaches in comfort on a stance, as people do: an arm-alone sphere and low pick discs."""
    shoulders: Dict[str, Tuple[float, float, float]]  # arm -> standing shoulder x, y in the stance frame and height, m
    radius: float                        # the arm-alone sphere's radius, m
    ankle_x: float                       # the ankles' midpoint's x in the stance frame, m
    low_top: float                       # the height above the soles at and below which the low discs apply, m
    # The low discs, lowest first, each (height, ahead of the ankles, toward the acting arm, radius), m.
    spots: Tuple[Tuple[float, float, float, float], ...]
    turn: float                          # the trunk turn, either way, that carries the arm-alone sphere, rad


#: The joint turning the base chain about the vertical, locked at 0 in the robot YAML.
HEADING_JOINT = "base_j_heading"


@dataclass(frozen=True, eq=False)        # hashed by identity, so it can key an lru_cache
class RobotModel:
    """A robot's planning model: its cuRobo config, joint layout, home and the body facts the planner reads."""
    name: str                            # the model's name, recorded in every saved plan
    cfg_path: Path                       # the cuRobo robot YAML
    asset_root: Path                     # where its relative asset paths resolve
    joint_names: Tuple[str, ...]         # the joint order, the same as the kinematics' joint_names
    base: slice
    body: slice                          # the waist and leg joints
    legs: slice                          # the two legs' hip, knee and ankle joints
    left_arm: slice
    right_arm: slice
    home: Tuple[float, ...]
    home_mid_x: float                    # the home mid-sole's x, m
    home_sole_y: float                   # each sole's distance beside the home mid-sole, m
    support_link: str                    # the frame of the floor wrench and the ZMP, at the home mid-sole on the floor
    sole_frames: Tuple[str, str]         # the left and right sole frames
    sole_box: Tuple[float, float]        # the sole's full length and width, m
    step: StepFacts
    tool_frames: Dict[str, str]          # arm -> tool frame
    hand_links: Dict[str, Tuple[str, ...]]  # arm -> the hand's links, which a carried object is not checked against
    finger_joints: Dict[str, Tuple[str, ...]]  # arm -> the driven finger joints, in fingers_open's order
    fingers_open: Tuple[float, ...]
    fingers_closed: Tuple[float, ...]
    head_joints: Tuple[str, str]         # the head's yaw and pitch joints
    foot_box: Tuple[float, float, float]  # the foot box's full sizes, whose bottom face is the sole box, m
    hip_point: Tuple[float, float, float]  # the point midway between the hip joints, in hip_chain's last joint's frame
    # The trunk-to-pelvis joints, each (name, origin xyz, axis).
    hip_chain: Tuple[Tuple[str, Tuple[float, float, float], Tuple[float, float, float]], ...]
    hip_heights: Tuple[float, float]     # the hip point's height over the soles at home and in the deepest squat
    sweep_volume: Dict[str, Path]        # arm -> its hand's GraspGenX description
    pad_sweeps: Dict[str, tuple]         # arm -> [5][S][3] finger pad points from open to closed
    mesh_root: Path                      # where the viewer finds the URDF's meshes
    posture_cut: Optional[float]         # the 95th percentile of the likeness cost of people's own postures, None if unknown
    comfort: ComfortReach                # the comfort region of a reach
    reaches: Path                        # people's recorded reaches as the posture lookup's tables

    def require_cut(self) -> float:
        """Return ``posture_cut``, re-reading the cut record to raise its ValueError where the cut is None."""
        if self.posture_cut is None:
            return read_posture_cut(self.reaches)
        return self.posture_cut

    def people_level(self, count: int) -> float:
        """People's level for a plan of ``count`` pick and place postures (:func:`people_level`), from the cut record,
        whose ValueError it raises."""
        return read_people_level(self.reaches, count)

    def base_index(self, axis: str) -> int:
        """The column of the floating base's ``axis`` joint (x, y, z, pitch, roll or yaw) in ``joint_names``."""
        return self.joint_names.index(f"base_j_{axis}")

    def other_arm(self, arm: str) -> slice:
        """The joints of the arm that is not ``arm`` ("left" or "right")."""
        return self.right_arm if arm == "left" else self.left_arm

    @property
    def home_lean(self) -> Tuple[float, float]:
        """Home's base pitch and roll, rad."""
        return tuple(self.home[self.base_index(a)] for a in ("pitch", "roll"))


def joint_span(names: Tuple[str, ...], members) -> slice:
    """Return the slice of ``names`` that ``members`` fill, raising ValueError unless it has no gap."""
    idx = sorted(names.index(n) for n in members)
    if not idx or idx != list(range(idx[0], idx[0] + len(idx))):
        raise ValueError(f"joints {sorted(members)} are not contiguous in {names}")
    return slice(idx[0], idx[-1] + 1)


def people_level(people, count: int) -> float:
    """People's level for a plan of ``count`` reaches: the median, over people counted once each, of the worst likeness
    cost among ``count`` reaches drawn, with replacement, from one person's own (``people``: each person's costs). It
    is the smallest recorded cost at or under which half of such draws fall. Raises ValueError unless every person has
    a cost and every cost is finite."""
    people = [np.sort(np.asarray(costs, dtype=float)) for costs in people]
    if not people or not all(own.size and np.isfinite(own).all() for own in people):
        raise ValueError("people's level needs a person, and a finite likeness cost for each of a person's reaches")
    costs = np.sort(np.concatenate(people))
    share = np.mean([(np.searchsorted(own, costs, side="right") / len(own)) ** count for own in people], axis=0)
    return float(costs[np.searchsorted(share, 0.5)])


def _read_cut_record(reaches: Path, read):
    """Return ``read`` of the cut record beside the reach table ``reaches``, raising ValueError where the record is
    missing, unreadable (or without what ``read`` reads) or measured on another table."""
    record_path = reaches.with_name("human_reaches_cut.json")
    repair = f"re-measure it with python -B -m builders.posture_lookup.build cut (for {reaches.name})"
    if not record_path.exists():
        raise ValueError(f"{record_path}: missing, so neither the cut nor people's level is known for {reaches.name}; "
                         f"{repair}")
    try:
        record = json.loads(record_path.read_text())
        measured, value = record["reaches_sha256"], read(record)
        sha256 = hashlib.sha256(reaches.read_bytes()).hexdigest()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{record_path}: unreadable ({error!r}); {repair}") from error
    if measured != sha256:
        raise ValueError(f"{record_path}: measured on a reach table whose reaches_sha256 is {measured}, not that of "
                         f"{reaches.name} now ({sha256}); {repair}")
    return value


def read_posture_cut(reaches: Path) -> float:
    """Return the cut recorded beside the reach table ``reaches``, raising ValueError where the record is missing,
    unreadable or measured on another table."""
    return _read_cut_record(reaches, lambda record: float(record["cut"]))


def read_people_level(reaches: Path, count: int) -> float:
    """Return :func:`people_level` for ``count`` reaches from people's own costs recorded beside the reach table
    ``reaches``, raising ValueError as :func:`read_posture_cut` does, and where the record holds no such costs."""
    return _read_cut_record(reaches, lambda record: people_level(record["own_costs"].values(), count))


def checked_posture_cut(reaches: Path) -> Optional[float]:
    """Return :func:`read_posture_cut` of ``reaches``, or None where it raises."""
    try:
        return read_posture_cut(reaches)
    except ValueError:
        return None


def read_comfort(cfg_path: Path) -> ComfortReach:
    """Return the comfort region from ``human_comfort.json`` beside the cuRobo YAML ``cfg_path``, raising ValueError
    where the record lacks it."""
    record_path = cfg_path.with_name("human_comfort.json")
    try:
        record = json.loads(record_path.read_text())
        shoulders = {arm: (float(x), float(y), float(z)) for arm, (x, y, z) in record["shoulders_m"].items()}
        arm, height = float(record["arm_length_m"]), shoulders["left"][2]
        return ComfortReach(shoulders, ARM_ALONE * arm, ankle_x=float(record["ankle_x_m"]), low_top=LOW_TOP * height,
                            spots=tuple((z * height, ahead * arm, side * arm, radius * arm)
                                        for z, ahead, side, radius in LOW_SPOTS),
                            turn=math.radians(WAIST_TURN_DEG))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{record_path}: no comfort region ({error!r}); git restore {record_path}") from error


def trunk_pose_from_q(model: RobotModel, q) -> torch.Tensor:
    """Return the ``[..., 4, 4]`` float64 world_from_Trunk pose of confs ``q``."""
    q = torch.as_tensor(q, dtype=torch.float64)
    base = q[..., [model.base_index(a) for a in ("x", "y", "z", "pitch", "roll", "yaw")]]
    pose = torch.eye(4, dtype=torch.float64).repeat(*q.shape[:-1], 1, 1)
    pose[..., :3, :3] = roma.euler_to_rotmat("YXZ", base[..., 3:])  # intrinsic: Ry(pitch) Rx(roll) Rz(yaw)
    pose[..., :3, 3] = base[..., :3]
    return pose


def _hip_point_in_trunk(model: RobotModel, q: torch.Tensor) -> tuple:
    """Return ``model.hip_point`` carried through ``model.hip_chain`` into the trunk's frame at confs ``q``."""
    point = model.hip_point
    for name, origin, axis in reversed(model.hip_chain):
        angle = q[..., model.joint_names.index(name)]
        c, s = angle.cos(), angle.sin()
        (ax, ay, az), (px, py, pz) = axis, point
        across = (ay * pz - az * py, az * px - ax * pz, ax * py - ay * px)  # axis x point
        along = ax * px + ay * py + az * pz  # axis . point
        point = tuple(o + p * c + x * s + a * along * (1 - c) for o, p, x, a in zip(origin, point, across, axis))
    return point


def hip_height(model: RobotModel, q: torch.Tensor) -> torch.Tensor:
    """Return the hip point's height over the soles' plane at confs ``q``, m."""
    z, pitch, roll, yaw = (q[..., model.base_index(a)] for a in ("z", "pitch", "roll", "yaw"))
    px, py, pz = _hip_point_in_trunk(model, q)
    sp, cp, sr, cr, sy, cy = pitch.sin(), pitch.cos(), roll.sin(), roll.cos(), yaw.sin(), yaw.cos()
    return z + px * (cp * sr * sy - sp * cy) + py * (sp * sy + cp * sr * cy) + pz * cp * cr


def hip_height_percent(model: RobotModel, q: torch.Tensor) -> torch.Tensor:
    """Return :func:`hip_height` of ``q`` as an unclamped percentage from the deepest squat (0) to upright (100)."""
    upright, deepest = model.hip_heights
    return 100.0 * (hip_height(model, q) - deepest) / (upright - deepest)


def load_sweep_volume(path: Path) -> dict:
    """Return a hand's GraspGenX description as its JSON file holds it."""
    with open(path) as f:
        return json.load(f)


def tool_from_ee(model: RobotModel, device_cfg: DeviceCfg) -> Dict[str, torch.Tensor]:
    """Return ``{tool frame: G_from_tool [4, 4]}``, the inverse of each hand's GraspGenX ``base_from_G``."""
    out = {}
    for arm, frame in model.tool_frames.items():
        base_from_G = torch.tensor(load_sweep_volume(model.sweep_volume[arm])["base_from_G"], device=device_cfg.device,
                                   dtype=torch.float32)
        G_from_tool = torch.eye(4, device=device_cfg.device, dtype=torch.float32)
        G_from_tool[:3, :3] = base_from_G[:3, :3].T
        G_from_tool[:3, 3] = -base_from_G[:3, :3].T @ base_from_G[:3, 3]
        out[frame] = G_from_tool
    return out
