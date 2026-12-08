"""The planning model type every robot plans on, :class:`RobotModel`, and what is read from one alone: the trunk's
pose and the hip height of a conf, the hand's GraspGenX description, its tool transforms and its tool links' spheres.

Each robot's module builds its model from its own files (``cutamp.robots.t1.T1``, ``cutamp.robots.t2.load_t2``).
"""

import hashlib
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, NamedTuple, Optional, Tuple

import roma
import torch

from curobo.config_io import load_yaml
from curobo.types import DeviceCfg

from cutamp.robots.envelope import Envelope

class Support(NamedTuple):
    """The frame the floor's wrench and the ZMP are measured in."""
    link: str                            # the support frame, z = 0 on the sole plane, its origin the home mid-sole


@dataclass(frozen=True)
class StepFacts:
    """What a robot that steps has: its stepping files, and its step range, the landing commands the planner may send
    its step controller (where each robot's numbers come from is written beside them). A command is the swung sole's
    pose (x, y, yaw) in the planted sole's frame."""
    bundle: Path                         # the frozen step controller and learned model
    step_set: Path                       # the kinematic step set (step_set.npz)
    step_region: Path                    # where the step model accepts a step from standing (step_region.npz)
    reach_map: Path                      # the hand reach map
    x_max: float                         # m: |x| of the landed sole in the planted sole's frame
    y_range: Tuple[float, float]         # m, as a left swing
    yaw_range: Tuple[float, float]       # rad, toes out positive
    travel: Tuple[float, float]          # m
    sole_gap: float                      # m between the two sole rectangles
    lag: int                             # the nominal actuator delay, physics substeps


#: Arm lengths, in a straight line from the shoulder, to where people stop reaching with the arm alone (the human reach
#: curve, ``builders/posture_weights/human_reach_curve.json``: beyond it the trunk joins in).
ARM_ALONE = 0.9
#: The comfort region's other measured numbers (``builders/posture_weights/human_pick_region.json``). The arm-alone
#: sphere counts only ahead of the shoulders' line, on the acting arm's side of the midline and to ``FRONT_OUTER_DEG``
#: to the reaching side about the standing shoulder; a trunk turn of up to ``WAIST_TURN_DEG`` either way carries it,
#: as a standing person turns the waist rather than step.
FRONT_OUTER_DEG, WAIST_TURN_DEG = 45.0, 20.0
#: Low down people bend over one spot: at and below ``LOW_TOP`` standing shoulder heights the region has a disc, per
#: task (a pick from the floor, a pick from a table) ``(height in shoulder heights; ahead of the ankles' midpoint, to
#: the reaching side, radius: arm lengths)``, interpolated in height between the two.
LOW_TOP = 0.635
LOW_SPOTS = ((0.100, 0.661, 0.209, 0.167), (0.599, 0.774, 0.156, 0.140))


@dataclass(frozen=True)
class ComfortReach:
    """Where this robot reaches in comfort, as people do, on a stance: with the arm alone (the front of a sphere of
    ``radius`` about the acting arm's standing shoulder, carried by a trunk turn of up to ``turn``) and, low down,
    over people's pick spot. The measure against it is :func:`cutamp.task_planning.comfort.outside`."""
    shoulders: Dict[str, Tuple[float, float, float]]  # arm -> its standing shoulder's x, y in the standing stance's
    #                                      frame (cutamp.task_planning.reachability.stance_frame) and its height above
    #                                      the soles, metres
    radius: float                        # ARM_ALONE arm lengths, metres
    ankle_x: float = 0.0                 # the ankles' midpoint's x in the stance frame, metres (behind the middle: < 0)
    low_top: float = 0.0                 # the height above the soles at and below which the low part exists, metres
    spots: Tuple[Tuple[float, float, float, float], ...] = ()  # the low part, lowest first: (height above the soles,
    #                                      ahead of the ankles' midpoint, toward the acting arm, radius), metres; ()
    #                                      for a region without a low part
    turn: float = 0.0                    # the trunk turn the arm-alone part is carried through, either way, rad

    def allowance(self, arm: str, z: float) -> float:
        """The horizontal metres from ``arm``'s standing shoulder a target at height ``z`` above the floor the soles
        are on may be and still be inside: the radius of the sphere's slice at that height, 0 above and below the
        sphere (as for a part on the floor)."""
        return math.sqrt(max(self.radius ** 2 - (self.shoulders[arm][2] - z) ** 2, 0.0))


#: The turn about the vertical between the world and the base chain, in a robot file that has one. The shipped file
#: locks it at 0; the planner's own kinematics free it (``robots.curobo.get_kinematics(unlock_heading=True)``).
HEADING_JOINT = "base_j_heading"


@lru_cache(maxsize=None)
def _heading_joint(cfg_path: Path) -> Optional[str]:
    links = load_yaml(str(cfg_path))["robot_cfg"]["kinematics"].get("extra_links") or {}
    return HEADING_JOINT if any(link.get("joint_name") == HEADING_JOINT for link in links.values()) else None


@dataclass(frozen=True, eq=False)        # identity hash: usable in lru_cache keys
class RobotModel:
    """A robot's planning model: its cuRobo config, cspace layout, home and support region, and the facts about its
    hands, head, feet and hips that the planner reads."""
    name: str                            # the model's name, which every saved plan records ("t1_29dof" on the T1)
    cfg_path: Path                       # the cuRobo robot YAML
    asset_root: Path                     # where its relative asset paths resolve
    joint_names: Tuple[str, ...]         # == world.kinematics.joint_names
    base: slice
    body: slice                          # legs and trunk joints
    legs: slice                          # the two legs' Hip, Knee and Ankle joints (body without the Waist)
    left_arm: slice
    right_arm: slice
    home: Tuple[float, ...]
    support: Support
    sole_frames: Tuple[str, str]         # ("left_sole_link", "right_sole_link")
    sole_box: Tuple[float, float]        # full physical length and width in the sole frame, metres
    envelope: Envelope                   # what the policy may be sent; its limits are cut to it
    #                                      (Envelope("none", {}): none)
    robot: str                           # "t1" | "t2": the --robot name and the viewer's entity
    step: StepFacts
    tool_frames: Dict[str, str]          # arm -> tool frame
    hand_links: Dict[str, Tuple[str, ...]]  # arm -> the hand's own links; an object it carries is not checked
    #                                      against them
    hand_sphere_links: Dict[str, Tuple[str, ...]]  # arm -> links whose spheres, at home in the tool frame, join the
    #                                      tool link's own for the grasp drops
    finger_joints: Dict[str, Tuple[str, ...]]  # arm -> the driven finger joints, in fingers_open's order
    fingers_open: Tuple[float, ...]
    fingers_closed: Tuple[float, ...]
    head_joints: Tuple[str, str]         # yaw, pitch
    foot_box: Tuple[float, float, float]  # the foot's box, full sizes, metres; its bottom face is the sole box
    hip_point: Tuple[float, float, float]  # midway between the hip joints, in the frame hip_chain's last joint moves
    #                                      (the trunk's when hip_chain is empty)
    hip_chain: Tuple[Tuple[str, Tuple[float, float, float], Tuple[float, float, float]], ...]  # trunk-to-pelvis
    #                                      joints: (name, origin xyz, axis)
    hip_heights: Tuple[float, float]     # the hip point over the soles: at home, in the deepest flat-footed squat
    sweep_volume: Dict[str, Path]        # arm -> its hand's GraspGenX description
    pad_sweeps: Optional[Dict[str, tuple]]  # arm -> [5][S][3], the pads' points from open to closed;
    #                                      None: no thumb rule
    mesh_root: Path                      # where the viewer finds the URDF's meshes
    posture_weights: Tuple[float, ...]   # per joint, in joint_names order: the human posture cost's weight (the arms'
    #                                      is 1), read from human_posture.json beside the cuRobo YAML
    posture_cut: Optional[float]         # the posture cost of the farthest natural human reach (1.3 to 1.5 arm
    #                                      lengths), from the fit's record of those weights (read_posture_cut); None
    #                                      where that record is missing, unreadable or of other weights (require_cut)
    comfort: Optional[ComfortReach] = None  # the comfort region of a reach, from the same record (read_comfort); None
    #                                      where the record gives no shoulders
    deepest_bow: Optional[float] = None  # people's deepest bow on this body, rad (the largest median forward lean
    #                                      over their reaches' hand-height bands), from the same record
    #                                      (read_deepest_bow): the IK's refreshes pull the trunk upright only past
    #                                      it; None where the record has none (no people's postures: the T1)

    def require_cut(self) -> float:
        """``posture_cut``, for a use of the cut. Where it is None, the fit's record is read again
        (:func:`read_posture_cut`), whose ``ValueError`` names the record, what is wrong and the repairs: the model
        loads without a cut, so the fit script can re-measure it, and only a use of the cut is refused."""
        if self.posture_cut is None:
            return read_posture_cut(self.cfg_path.parent / "human_posture.json", self.robot)
        return self.posture_cut

    @property
    def heading_joint(self) -> Optional[str]:
        """:data:`HEADING_JOINT` where the robot's file has it (the T2), else None (the T1). With it, the six base
        numbers of a posture are the trunk's pose in the world frame turned by the posture's chart heading about the
        origin (``cutamp.stepping.chart``); without it every chart heading is 0."""
        return _heading_joint(self.cfg_path)

    @property
    def home_lean(self) -> Tuple[float, float]:
        """Home's base pitch and roll, rad (zero on the T1; the T2's trunk stands 0.05 rad back). The leans are
        measured from home's up axis turned to the stance's heading (``side_lean`` and ``forward_lean`` in
        ``cutamp.optimization.objective.plan_costs``): with R = Ry(pitch) Rx(roll) Rz(yaw) (:func:`trunk_pose_from_q`)
        the pitch and roll are about world axes, so a turned home's pitch and roll mix and cannot be subtracted from a
        posture's angle by angle; its up axis's parts in the heading's frame are home's own."""
        return tuple(self.home[self.joint_names.index(f"base_j_{a}")] for a in ("pitch", "roll"))


def joint_span(names: Tuple[str, ...], members) -> slice:
    """The slice of ``names`` that ``members`` fill; raises unless they fill it without a gap."""
    idx = sorted(names.index(n) for n in members)
    if not idx or idx != list(range(idx[0], idx[0] + len(idx))):
        raise ValueError(f"joints {sorted(members)} are not contiguous in {names}")
    return slice(idx[0], idx[-1] + 1)


def _weight(path: Path, group: str, value) -> float:
    """``value`` as a weight; raises ``ValueError`` naming ``group`` unless it is positive and finite (0 leaves a
    joint free, a negative weight rewards a move, one not finite makes NaN postures)."""
    weight = float(value)
    if not (math.isfinite(weight) and weight > 0):
        raise ValueError(f"{path.name}: {group}'s weight is {weight}; a weight is positive and finite")
    return weight


def read_human_posture(path: Path, joint_names: Tuple[str, ...], arm_slices) -> Tuple[float, ...]:
    """A weight per joint of ``joint_names``, from the human posture file ``path``: each group's weight on its joints,
    ``arm_weight`` on the joints of ``arm_slices`` (slices of ``joint_names``). Raises ``ValueError`` naming the joint
    when a joint outside the arms is in no group or in two, or when a group names a joint the model lacks, and naming
    the group (or ``arm_weight``) whose weight is not positive and finite."""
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


def posture_fit_path(path: Path) -> Path:
    """The fit's record beside the human posture file ``path``: ``human_posture_fit.json``, which
    ``builders/posture_weights/fit.py`` writes. The step set's fingerprint hashes the weights file, not the
    record, so re-measuring a robot never makes its step set stale."""
    return path.with_name("human_posture_fit.json")


def posture_sha1(data: dict) -> str:
    """The sha1 of what the IK reads from a human posture file's content ``data``: each group's joints and weight
    and ``arm_weight``, in a canonical form (groups by name, each group's joints sorted, weights as floats, JSON with
    sorted keys and no spaces). Reformatting the file or adding a final newline leaves it alone; a changed weight,
    joint or group does not. The fit's record keeps it as ``posture_sha1``."""
    groups = {name: {"joints": sorted(spec["joints"]), "weight": float(spec["weight"])}
              for name, spec in data["groups"].items()}
    canonical = {"arm_weight": float(data["arm_weight"]), "groups": groups}
    return hashlib.sha1(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_posture_cut(path: Path, robot: str) -> float:
    """The cut of the human posture file ``path``: its fit record's ``cut``, the posture cost of the farthest natural
    human reach (:func:`posture_fit_path`). Raises ``ValueError`` when the record is missing or unreadable, or was
    measured on other weights (its ``posture_sha1`` is not :func:`posture_sha1` of ``path``'s content): a cut is never
    used under weights it was not measured on. The message names the record, what is wrong and both repairs for
    ``robot``: re-measure, or restore the weights file."""
    record_path = posture_fit_path(path)
    repairs = (f"re-measure the cut with python -B -m builders.posture_weights.fit --robot {robot} "
               f"--keep-weights, or, if {path.name} was changed by mistake, git restore {path}")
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


def checked_posture_cut(path: Path, robot: str) -> Optional[float]:
    """:func:`read_posture_cut`, or None where it raises: what a model is built with, so a missing or stale record
    never stops a model from loading (:meth:`RobotModel.require_cut` refuses the cut's use)."""
    try:
        return read_posture_cut(path, robot)
    except ValueError:
        return None


def read_comfort(path: Path) -> Optional[ComfortReach]:
    """The comfort region of the robot whose human posture file is ``path``: the standing shoulders of its fit record
    (:func:`posture_fit_path`), ``ARM_ALONE`` times the record's arm length, and people's low pick spots in the
    robot's own units (``LOW_SPOTS`` by its arm length and standing shoulder height). None where the record is missing,
    unreadable or has no shoulders with a height: the robot then plans without the region."""
    try:
        record = json.loads(posture_fit_path(path).read_text())
        shoulders = {arm: (float(x), float(y), float(z)) for arm, (x, y, z) in record["shoulders_m"].items()}
        arm, height = float(record["arm_length_m"]), shoulders["left"][2]
        low = {}
        if "ankle_x_m" in record:  # a record from before the low part: the region has none
            low = dict(ankle_x=float(record["ankle_x_m"]), low_top=LOW_TOP * height,
                       spots=tuple((z * height, ahead * arm, side * arm, radius * arm)
                                   for z, ahead, side, radius in LOW_SPOTS))
        return ComfortReach(shoulders, ARM_ALONE * arm, turn=math.radians(WAIST_TURN_DEG), **low)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def read_deepest_bow(path: Path) -> Optional[float]:
    """People's deepest bow of the robot whose human posture file is ``path``: its fit record's ``deepest_bow_rad``
    (:func:`posture_fit_path`; ``builders/posture_weights/fit.py`` measures it). None where the record is missing,
    unreadable or has none."""
    try:
        return float(json.loads(posture_fit_path(path).read_text())["deepest_bow_rad"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


# =============================================================================
# The trunk and the hips
# =============================================================================

def trunk_pose_from_q(model: RobotModel, q) -> torch.Tensor:
    """``[..., 4, 4]`` float64 world_from_Trunk of confs ``q`` ``[..., len(model.joint_names)]``.

    The floating base's six joints (x, y, z, pitch, roll, yaw) chain ``base_link_z`` -> ``base_link_pitch``
    (Y_ROT) -> ``base_link_roll`` (X_ROT) -> ``base_link_yaw`` (Z_ROT) -> ``Trunk`` with identity offsets
    (the robot YAML's ``extra_links``, t1_29dof.yml's on the T1), so the Trunk sits at (x, y, z) with
    R = Ry(pitch) Rx(roll) Rz(yaw). The viewer anchors the URDF at it, and the posture fit
    (``builders/posture_weights/fit.py``) places the trunk by it.
    """
    q = torch.as_tensor(q, dtype=torch.float64)
    base = q[..., [model.joint_names.index(f"base_j_{a}") for a in ("x", "y", "z", "pitch", "roll", "yaw")]]
    pose = torch.eye(4, dtype=torch.float64).repeat(*q.shape[:-1], 1, 1)
    pose[..., :3, :3] = roma.euler_to_rotmat("YXZ", base[..., 3:])  # intrinsic: Ry(pitch) Rx(roll) Rz(yaw)
    pose[..., :3, 3] = base[..., :3]
    return pose


def _hip_point_in_trunk(model: RobotModel, q: torch.Tensor) -> tuple:
    """``(x, y, z)``: ``model.hip_point`` in the trunk's frame at confs ``q`` ``[..., dof]``, carried out through
    ``model.hip_chain``'s joints from the last to the first. Each joint moves its child by its origin's offset then a
    turn of its angle (read from ``q`` by name) about its unit axis (Rodrigues' formula). Each coordinate is ``[...]``
    in ``q``'s dtype; with an empty chain it is ``model.hip_point``'s own float."""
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
    """``[...]``: the height of the point midway between the hip joints of confs ``q`` ``[..., dof]``, in metres over
    the soles' plane. With the Trunk at (x, y, z) and R = Ry(pitch) Rx(roll) Rz(yaw) (:func:`trunk_pose_from_q`), it
    is z plus the third row of R on ``model.hip_point`` carried through the waist into the trunk's frame
    (:func:`_hip_point_in_trunk`; on the T1, whose chain is empty, the point itself). Differentiable in ``q``."""
    z, pitch, roll, yaw = (q[..., model.joint_names.index(f"base_j_{a}")] for a in ("z", "pitch", "roll", "yaw"))
    px, py, pz = _hip_point_in_trunk(model, q)
    sp, cp, sr, cr, sy, cy = pitch.sin(), pitch.cos(), roll.sin(), roll.cos(), yaw.sin(), yaw.cos()
    return z + px * (cp * sr * sy - sp * cy) + py * (sp * sy + cp * sr * cy) + pz * cp * cr


def hip_height_percent(model: RobotModel, q: torch.Tensor) -> torch.Tensor:
    """``[...]``: :func:`hip_height` of ``q`` as a percentage of the way from the deepest squat (0) to upright (100)
    (``model.hip_heights``), the hip-height scale of Sugama et al. (2020). Not clamped."""
    upright, deepest = model.hip_heights
    return 100.0 * (hip_height(model, q) - deepest) / (upright - deepest)


# =============================================================================
# The hands
# =============================================================================

def load_sweep_volume(path: Path) -> dict:
    """A hand's GraspGenX description, as its file holds it (with its ``sha256`` and ``base_from_G``)."""
    with open(path) as f:
        return json.load(f)


def tool_from_ee(model: RobotModel, device_cfg: DeviceCfg = None) -> Dict[str, torch.Tensor]:
    """``{tool frame: G_from_tool [4, 4]}``, one per hand: ``world_from_ee = world_from_obj @ obj_from_G @
    tool_from_ee``.

    A grasp is the pose of GraspGenX's gripper frame G in the object frame. Each arm's description
    (``model.sweep_volume[arm]``) places G in that arm's tool frame (its ``base_from_G``), so the rigid inverse of it
    is the tool transform.
    """
    if device_cfg is None:
        device_cfg = DeviceCfg()
    out = {}
    for arm, frame in model.tool_frames.items():
        base_from_G = torch.tensor(load_sweep_volume(model.sweep_volume[arm])["base_from_G"], device=device_cfg.device,
                                   dtype=torch.float32)
        G_from_tool = torch.eye(4, device=device_cfg.device, dtype=torch.float32)
        G_from_tool[:3, :3] = base_from_G[:3, :3].T
        G_from_tool[:3, 3] = -base_from_G[:3, :3].T @ base_from_G[:3, 3]
        out[frame] = G_from_tool
    return out


def tool_link_spheres(model: RobotModel, arm: str, device_cfg: DeviceCfg) -> torch.Tensor:
    """``[n, 4]`` collision spheres of ``arm``'s tool link, in its frame: those the model's sphere file (its cuRobo
    config's ``collision_spheres``, the file cuRobo loads) lists on ``model.tool_frames[arm]``; ``[0, 4]`` where it
    lists none."""
    if arm not in model.tool_frames:
        raise ValueError(f"Invalid arm: {arm}")
    sphere_file = load_yaml(str(model.cfg_path))["robot_cfg"]["kinematics"]["collision_spheres"]
    spheres = load_yaml(str(model.asset_root / sphere_file))["collision_spheres"].get(model.tool_frames[arm]) or []
    return torch.tensor([[*s["center"], s["radius"]] for s in spheres], dtype=torch.float32,
                        device=device_cfg.device).reshape(-1, 4)
