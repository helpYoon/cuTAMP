"""The robot planning model type and the poses, heights and hand transforms computed from it alone."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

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
    posture_weights: Tuple[float, ...]   # each joint's weight in the human posture cost
    posture_cut: Optional[float]         # the posture cost of the farthest natural human reach, None if unknown
    comfort: ComfortReach                # the comfort region of a reach
    deepest_bow: float                   # people's deepest bow, rad
    reaches: Path                        # people's recorded reaches as the posture lookup's tables

    def require_cut(self) -> float:
        """Return ``posture_cut``, re-reading the fit record to raise its ValueError where the cut is None."""
        if self.posture_cut is None:
            return read_posture_cut(self.posture_path)
        return self.posture_cut

    @property
    def posture_path(self) -> Path:
        """The human posture file beside the cuRobo YAML."""
        return posture_path(self.cfg_path)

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


def _weight(path: Path, group: str, value) -> float:
    """Return ``value`` as a float, raising ValueError naming ``group`` unless it is positive and finite."""
    weight = float(value)
    if not (math.isfinite(weight) and weight > 0):
        raise ValueError(f"{path.name}: {group}'s weight is {weight}; a weight is positive and finite")
    return weight


def read_human_posture(path: Path, joint_names: Tuple[str, ...], arm_slices) -> Tuple[float, ...]:
    """Return each joint's weight from the human posture file ``path``, raising ValueError on a mismatch."""
    with open(path) as f:
        data = json.load(f)
    arms = {n for sl in arm_slices for n in joint_names[sl]}
    arm_weight = _weight(path, "arm_weight", data["arm_weight"])
    weight = {n: arm_weight for n in arms}
    for group, spec in data["groups"].items():
        group_weight = _weight(path, group, spec["weight"])
        for n in spec["joints"]:
            if n not in joint_names:
                raise ValueError(f"{path.name}: group {group!r} names {n!r}, which the model lacks")
            if n in weight:
                raise ValueError(f"{path.name}: joint {n!r} is in two groups (or a group and the arms)")
            weight[n] = group_weight
    for n in joint_names:
        if n not in weight:
            raise ValueError(f"{path.name}: joint {n!r} is in no group")
    return tuple(weight[n] for n in joint_names)


def posture_path(cfg_path: Path) -> Path:
    """The human posture file ``human_posture.json`` beside the cuRobo YAML ``cfg_path``."""
    return cfg_path.with_name("human_posture.json")


def posture_fit_path(path: Path) -> Path:
    """The fit record ``human_posture_fit.json`` beside the human posture file ``path``."""
    return path.with_name("human_posture_fit.json")


def posture_sha1(data: dict) -> str:
    """Return the sha1 of a human posture file's groups and weights ``data``, in a form that ignores formatting."""
    groups = {name: {"joints": sorted(spec["joints"]), "weight": float(spec["weight"])}
              for name, spec in data["groups"].items()}
    canonical = {"arm_weight": float(data["arm_weight"]), "groups": groups}
    return hashlib.sha1(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_posture_cut(path: Path) -> float:
    """Return the fit record's cut for ``path``, raising ValueError where the record is missing, unreadable or stale."""
    record_path = posture_fit_path(path)
    repairs = (f"re-measure the cut with python -B -m builders.posture_weights.fit --keep-weights, or, if "
               f"{path.name} was changed by mistake, git restore {path}")
    if not record_path.exists():
        raise ValueError(f"{record_path}: missing, so no cut is known for {path.name}; {repairs}")
    try:
        record = json.loads(record_path.read_text())
        measured, cut = record["posture_sha1"], float(record["cut"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{record_path}: unreadable ({error!r}); {repairs}") from error
    sha1 = posture_sha1(json.loads(path.read_text()))
    if measured != sha1:
        raise ValueError(f"{record_path}: measured on weights whose posture_sha1 is {measured}, not those of "
                         f"{path.name} now ({sha1}); {repairs}")
    return cut


def checked_posture_cut(path: Path) -> Optional[float]:
    """Return :func:`read_posture_cut` of ``path``, or None where it raises."""
    try:
        return read_posture_cut(path)
    except ValueError:
        return None


def read_comfort(path: Path) -> ComfortReach:
    """Return the comfort region from the fit record beside ``path``, raising ValueError where the record lacks it."""
    record_path = posture_fit_path(path)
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


def read_deepest_bow(path: Path) -> float:
    """Return people's deepest bow from the fit record beside ``path``, raising ValueError where the record lacks it."""
    record_path = posture_fit_path(path)
    try:
        return float(json.loads(record_path.read_text())["deepest_bow_rad"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{record_path}: no deepest_bow_rad ({error!r}); git restore {record_path}") from error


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
