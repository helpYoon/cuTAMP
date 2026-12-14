"""Derive cuTAMP's planner model of the Booster T2 from the pinned copy of Booster's URDF (``t2/PROVENANCE.yml``)."""

import argparse
import functools
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "t2"
ASSETS = HERE.parents[1] / "cutamp" / "robots" / "assets" / "t2_31dof"
VENDOR_URDF = INPUTS / "T2_31dof_Revo2Hand.urdf"
SOURCE = INPUTS / "t2_spheres_source.yml"
# How far each link's CAD surface stands outside its spheres in mm, written by sphere_tools.py --write.
COVERAGE = INPUTS / "coverage.yml"
PLANNER_URDF, SPHERES_YML, ROBOT_YML = "t2_planner.urdf", "t2_31dof_spheres.yml", "t2_31dof.yml"
REACH_JSON = "sole_base_reach.json"

SIDES = ("left", "right")
# The ankle pitch range bfm_wm trains and retargets with, from bfm_wm's utils/build_t2_mjcf.py.
ANKLE_PITCH_RANGE = (-0.645771823, 0.331612558)

# The links that can hold spheres, a side link being named f"{side}_{name}".
MIDLINE = ["trunk", "head_yaw_link", "head_pitch_link", "waist_pitch_link", "waist_roll_link", "waist_yaw_link"]
ARM = ["shoulder_pitch_link", "shoulder_roll_link", "elbow_pitch_link", "elbow_yaw_link", "wrist_pitch_link",
       "wrist_yaw_link"]
HAND = ["wrist_roll_link", "base_link", "thumb_metacarpal_link", "thumb_proximal_link", "thumb_distal_link",
        *(f"{f}_{s}_link" for f in ("index", "middle", "ring", "pinky") for s in ("proximal", "distal"))]
LEG = ["hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_pitch_link", "ankle_pitch_link"]
FOOT = "ankle_roll_link"
# Every link that can hold spheres, in the order every file lists them, the feet last.
LINKS = [*MIDLINE, *(f"{s}_{n}" for s in SIDES for n in (*ARM, *HAND)), *(f"{s}_{n}" for s in SIDES for n in LEG),
         *(f"{s}_{FOOT}" for s in SIDES)]
HELD = [f"attached_object_{s}" for s in SIDES]  # the held-object links, each fixed to its hand's grasp link
# Links with mass but no spheres, listed as collision links so cuRobo keeps their mass.
MASS_ONLY = ["logo", *(f"{s}_{f}_touch_link" for s in SIDES for f in ("thumb", "index", "middle", "ring", "pinky"))]
HELD_OBJECT_SPHERES = 6  # each held-object link's sphere slots

# The fingers whose touch pads are {side}_{finger}_touch_link, thumb first.
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# The hand's six driving joints, {side}_{name}_joint, which the other finger joints mimic.
FINGER_JOINTS = ("thumb_metacarpal", "thumb_proximal", "index_proximal", "middle_proximal", "ring_proximal",
                 "pinky_proximal")
# The open clamp the plan holds, in FINGER_JOINTS' order, with the thumb turned fully in and the fingers curled.
OPEN_CLAMP = (1.57, 0.0, 0.35, 0.35, 0.35, 0.35)
# The closed clamp, shown and executed, where the pads meet.
CLOSED_CLAMP = (1.57, 0.72, 0.81, 0.81, 0.81, 0.81)
HEAD_JOINTS = ("aa_head_yaw_joint", "head_pitch_joint")  # its yaw, then its pitch
HEADING_JOINT = "base_j_heading"  # a turn about the vertical between the world and the base chain
# The joints locked in the shipped config: the heading and the head at 0 and each hand in the open clamp.
LOCK_JOINTS = {
    HEADING_JOINT: 0.0,
    **dict.fromkeys(HEAD_JOINTS, 0.0),
    **{f"{s}_{j}_joint": v for s in SIDES for j, v in zip(FINGER_JOINTS, OPEN_CLAMP)},
}
# GraspGenX's gripper frame G in the tool frame, with G's approach (+Z) on the tool's +x and its closing (+X) on +y.
BASE_FROM_G = [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
# Metres from the middle of the open clamp's gap back along the approach to the palm's inner face.
GRASP_ORIGIN_DEPTH = 0.0624
# Each hand's massless grasp link, fixed to its palm at grasp_frame, which is the hand's tool frame.
GRASP_FRAMES = ("left_grasp_link", "right_grasp_link")
# The shapes each pad's sweep is sampled at, the fewest that keep consecutive pad positions within UNIT_M of each other.
PAD_SWEEP_SAMPLES = 13

# The floating base's six massless joints from world to the trunk: x, y, z, then YXZ Euler pitch, roll and yaw.
BASE = (("x", "X_PRISM"), ("y", "Y_PRISM"), ("z", "Z_PRISM"), ("pitch", "Y_ROT"), ("roll", "X_ROT"), ("yaw", "Z_ROT"))
BASE_JOINTS = [f"base_j_{n}" for n, _ in BASE]
WAIST_JOINTS = ("waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint")  # from the trunk down to the pelvis
HIP_LINK = "waist_yaw_link"  # the pelvis, the waist's last link, which both hip pitch joints hang from
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw", "wrist_pitch", "wrist_yaw", "wrist_roll")
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")  # f"{side}_{name}_joint"
# The cspace's joints in the order cuRobo builds them for TOOL_FRAMES and the collision links.
JOINT_ORDER = [*BASE_JOINTS, *(f"{s}_{n}_joint" for s in SIDES for n in ARM_JOINTS), *WAIST_JOINTS,
               *(f"{s}_{n}_joint" for s in SIDES for n in LEG_JOINTS[:-1]),
               *(f"{s}_{LEG_JOINTS[-1]}_joint" for s in SIDES)]

# Home, any joint not listed at 0, from Booster's "prepare" pose in booster_deploy/robots/t2.py.
HOME_POSE = {
    "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": -1.3, "left_elbow_yaw_joint": -0.5,
    "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": 1.3, "right_elbow_yaw_joint": 0.5,
    "left_knee_pitch_joint": 0.23, "left_ankle_pitch_joint": -0.18,
    "right_knee_pitch_joint": 0.23, "right_ankle_pitch_joint": -0.18,
}

# The foot box's size in metres, from geom left_ankle_collision of Booster's T2_31dof_Revo2Hand.xml.
FOOT_BOX = (0.21582, 0.081772, 0.075232)
SOLE_OFFSET = (0.042485, 0.0, -0.032506)  # the centre of the foot box's bottom face, the sole, in the ankle roll link
SOLE_BOX = FOOT_BOX[:2]  # the sole's length and width
SOLE_FRAMES = ("left_sole_link", "right_sole_link")
TOOL_FRAMES = [*GRASP_FRAMES, *SOLE_FRAMES, "stance"]  # the grasp frames, the soles and the stance

SOFT_LIMIT_FACTOR = 0.9  # the share of each joint's range the planner uses, bfm_wm's soft_joint_pos_limit_factor
REACH_SAMPLES = 100_000  # the number of poses drawn per leg to find its reach
REFINE_STARTS = 8  # the number of best drawn poses at each x, y and z extreme that start an L-BFGS-B search
BASE_MARGIN = 0.01  # the margin added to each end of the base's x, y and z limits, m
ROLL_MARGIN = 0.1  # how far the base's roll limit stops short of the singularity at pi/2, rad
SQUAT_STARTS = 13  # the number of ankle pitch values, evenly across its soft range, the deepest squat starts from
SQUAT_TRUNK_PITCH = 0.6  # the trunk's forward pitch in the deepest squat, rad
SQUAT_TOLERANCE = 1e-9  # how closely, in radians and metres, a squat search's end must keep its rule to count
# cuRobo's trajectory pacing, which trajopt times each segment against, not robot limits.
TRAJOPT_MAX_ACCELERATION = 15.0  # rad/s^2 (m/s^2 on the base's x, y, z)
TRAJOPT_MAX_JERK = 100.0  # rad/s^3
BASE_VELOCITY_LIMIT = 2.0  # rad/s or m/s, for each of the six virtual base joints

HEADER = ("# Generated by builders/robot_model/build_t2.py from the pinned copy of Booster's T2\n"
          "# (builders/robot_model/t2/PROVENANCE.yml). Do not edit.\n")
ROBOT_HEADER = HEADER + (
    "# cuRobo robot config of the T2's planner model; paths are relative to this folder. The six base joints float the\n"
    "# trunk; their limits are the legs' reach, never a bound of their own. The cspace lists cuRobo's own joint order\n"
    "# for these tool frames and collision links, because cuRobo adds position_limit_clip (bfm_wm's soft limits) after\n"
    "# reordering the cspace and never reorders the clip itself. Speed and torque limits are the URDF's (Booster's\n"
    "# motor table); cuRobo applies velocity_scale twice, so read velocity limits from cuRobo, not from this file.\n"
    "# max_acceleration, max_jerk and the base joints' velocity limits are cuRobo's pacing settings:\n"
    "# not robot limits, and not checked. The fingers are locked in the open clamp; each hand's tool\n"
    "# frame is its grasp link (in the URDF, fixed to the palm), and the held-object link is fixed to that. Every link\n"
    "# that can hold spheres is a collision link, with or without spheres, so its joints stay in cuRobo's chain; so is\n"
    "# every other link with mass, because cuRobo drops the mass of a link it does not keep. cutamp.skip_reasons says\n"
    "# why each pair of self_collision_ignore is skipped: joint (a link and the nearest sphere-holding link above it),\n"
    "# hand (two links of one hand), held (a held object and the hand holding it), or the hand-kept reason from\n"
    "# t2_spheres_source.yml. self_collision_buffer pads each link that holds spheres by how far its CAD surface\n"
    "# stands outside them (coverage.yml, rounded up to a whole mm), so two links cuRobo calls clear are clear on\n"
    "# their real surfaces; cuRobo adds both links' values to a pair's distance. cutamp.pad_sweeps holds each hand's five touch pad origins, thumb first, in its tool\n"
    "# frame, at even steps from the open clamp to the closed. cutamp.hip_point is midway between the hip pitch\n"
    "# joints, in the pelvis (waist_yaw_link), which cutamp.hip_chain (the waist's joints: name, origin, axis)\n"
    "# carries from the trunk; cutamp.hip_heights is its height over the soles at home and in the deepest\n"
    "# flat-footed squat, to 0.1 mm. cuRobo never reads the cutamp: block.\n")


def _floats(text: str) -> list:
    return [float(x) for x in text.split()]


def build_urdf() -> ET.Element:
    """Return the planner URDF's root: the vendor file with ANKLE_PITCH_RANGE, a ``world`` link and grasp links."""
    root = ET.parse(VENDOR_URDF).getroot()
    for side in SIDES:
        limit = root.find(f"joint[@name='{side}_ankle_pitch_joint']/limit")
        limit.set("lower", repr(ANKLE_PITCH_RANGE[0]))
        limit.set("upper", repr(ANKLE_PITCH_RANGE[1]))
    world_joint = ET.Element("joint", name="world_joint", type="fixed")
    ET.SubElement(world_joint, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(world_joint, "parent", link="world")
    ET.SubElement(world_joint, "child", link="trunk")
    root.insert(0, ET.Element("link", name="world"))
    root.insert(1, world_joint)
    frames = {side: grasp_frame(root, side) for side in SIDES}  # from the hands, before the grasp links exist

    def text(values) -> str:
        return " ".join(repr(float(v)) for v in values)

    for side, frame in zip(SIDES, GRASP_FRAMES):
        joint = ET.Element("joint", name=f"{side}_grasp_joint", type="fixed")
        # URDF rpy turns about the fixed x, then y, then z, which is scipy's extrinsic "xyz"
        ET.SubElement(joint, "origin", xyz=text(frames[side][:3, 3]),
                      rpy=text(Rotation.from_matrix(frames[side][:3, :3]).as_euler("xyz")))
        ET.SubElement(joint, "parent", link=f"{side}_base_link")
        ET.SubElement(joint, "child", link=frame)
        root.append(ET.Element("link", name=frame))
        root.append(joint)
    return root


def _twin(name: str) -> str:
    """Return the other side's link of that name, a midline link being its own."""
    for side, other in (SIDES, SIDES[::-1]):
        if name.startswith(f"{side}_"):
            return f"{other}_{name[len(side) + 1:]}"
    return name


def _parents(root: ET.Element) -> dict:
    """Return ``{child link: (parent link, joint element)}`` of the URDF."""
    return {j.find("child").get("link"): (j.find("parent").get("link"), j) for j in root.findall("joint")}


def _origin_rotation(joint: ET.Element) -> np.ndarray:
    """Return the rotation of a joint's origin from its URDF rpy."""
    origin = joint.find("origin")
    r, p, y = _floats(origin.get("rpy", "0 0 0")) if origin is not None else (0.0, 0.0, 0.0)
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rotations(axis: list, angle: np.ndarray) -> np.ndarray:
    """Return the ``[N, 3, 3]`` rotations by ``angle`` about the unit ``axis``."""
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def _chain_pose(joints: dict, chain: tuple, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the position and rotation, in the chain's first parent, of the link ending ``chain`` at angles ``q``."""
    rot, pos = np.broadcast_to(np.eye(3), (len(q), 3, 3)), np.zeros((len(q), 3))
    for name, angle in zip(chain, q.T):
        joint = joints[name]
        pos = pos + rot @ np.array(_floats(joint.find("origin").get("xyz")))
        rot = rot @ _origin_rotation(joint) @ _rotations(_floats(joint.find("axis").get("xyz")), angle)
    return pos, rot


def _trunk_on_sole(joints: dict, leg: tuple, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the trunk's position and rotation in the frame of the sole at the end of ``leg`` at angles ``q``."""
    pos, rot = _chain_pose(joints, leg, q)
    pos = pos + rot @ np.array(SOLE_OFFSET)
    rot_t = rot.transpose(0, 2, 1)
    return -(rot_t @ pos[..., None])[..., 0], rot_t


def leg_chain(side: str) -> tuple:
    """Return the nine joints from the trunk to ``side``'s foot, the waist's three then the leg's six."""
    return (*WAIST_JOINTS, *(f"{side}_{name}_joint" for name in LEG_JOINTS))


def home(root: ET.Element) -> tuple[dict, list, float]:
    """Return home by joint name with both soles flat on z = 0, the home mid-sole and half the sole spacing."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    moved = [name for name, j in joints.items()
             if j.get("type") != "fixed" and j.find("mimic") is None and name not in LOCK_JOINTS]
    unknown = sorted(set(HOME_POSE) - set(moved))
    if unknown:
        raise ValueError(f"HOME_POSE names {unknown}, which cuRobo does not move")
    ankles, soles, pitch = [], [], None
    for side in SIDES:
        leg = leg_chain(side)
        q = np.array([[HOME_POSE.get(name, 0.0) for name in leg]])
        _, trunk = _trunk_on_sole(joints, leg, q)  # the base's rotation that stands this sole flat and along x
        if pitch is None:
            pitch = math.atan2(trunk[0, 0, 2], trunk[0, 2, 2])
        lean = _rotations([0.0, 1.0, 0.0], np.array([pitch]))[0]
        if np.abs(trunk[0] - lean).max() > 1e-9:
            raise ValueError(f"the {side} sole cannot lie flat and point along x at HOME_POSE under a base pitch of "
                             f"{pitch:.6f} rad: the trunk's rotation in its frame is {trunk[0].round(6).tolist()}")
        foot_pos, foot_rot = _chain_pose(joints, leg, q)
        ankles.append(lean @ _chain_pose(joints, leg[:-1], q[:, :-1])[0][0])
        soles.append(lean @ (foot_pos[0] + foot_rot[0] @ np.array(SOLE_OFFSET)))
    ankles, soles = np.array(ankles), np.array(soles)
    assert abs(soles[0, 2] - soles[1, 2]) < 1e-12, soles  # both soles level
    base = np.array([-ankles[:, 0].mean(), -ankles[:, 1].mean(), -soles[:, 2].mean()])
    mid_sole = soles.mean(axis=0) + base
    values = dict(zip(BASE_JOINTS, (*(base + 0.0).tolist(), pitch, 0.0, 0.0)))
    values.update({name: float(HOME_POSE.get(name, 0.0)) for name in moved})
    sole_y = float(np.linalg.norm(soles[0] - soles[1]) / 2)
    return values, [float(mid_sole[0]) + 0.0, float(mid_sole[1]) + 0.0, 0.0], sole_y


def soft_limits(joint: ET.Element) -> tuple[float, float]:
    """Return bfm_wm's soft limits of ``joint``, its URDF range shrunk about its midpoint by SOFT_LIMIT_FACTOR."""
    limit = joint.find("limit")
    lower, upper = float(limit.get("lower")), float(limit.get("upper"))
    mid, half = (lower + upper) / 2, (upper - lower) / 2
    return mid - SOFT_LIMIT_FACTOR * half, mid + SOFT_LIMIT_FACTOR * half


def leg_reach(root: ET.Element, home: dict, side: str) -> dict:
    """Return the extremes of the trunk's base coordinates over the ``side`` leg's soft limits, its sole at home."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    leg = leg_chain(side)
    lower, upper = np.array([soft_limits(joints[name]) for name in leg]).T
    drawn = np.random.default_rng(0).uniform(lower, upper, size=(REACH_SAMPLES, len(leg)))
    trunk, _ = _trunk_on_sole(joints, leg, np.array([[home[name] for name in leg]]))
    # the sole's home position, the only offset between its frame and the world's
    sole = np.array([home[j] for j in BASE_JOINTS[:3]]) - trunk[0]

    def reach(q):
        p, r = _trunk_on_sole(joints, leg, np.atleast_2d(q))
        return p + sole, r

    pos, rot = reach(drawn)
    extremes = {}
    for k, n in enumerate("xyz"):
        ends = []
        for sign in (-1.0, 1.0):
            starts = drawn[np.argsort(-sign * pos[:, k])[:REFINE_STARTS]]
            best = min(minimize(lambda q: -sign * reach(q)[0][0, k], start, method="L-BFGS-B",
                                bounds=list(zip(lower, upper))).fun for start in starts)
            ends.append(-sign * float(best))
        extremes[n] = tuple(ends)
    pitch, yaw = np.arctan2(rot[:, 0, 2], rot[:, 2, 2]), np.arctan2(rot[:, 1, 0], rot[:, 1, 1])
    roll = np.arctan2(-rot[:, 1, 2], np.hypot(rot[:, 0, 2], rot[:, 2, 2]))
    extremes.update({n: (float(a.min()), float(a.max())) for n, a in (("pitch", pitch), ("roll", roll), ("yaw", yaw))})
    return extremes


def base_limits(reach: list) -> dict:
    """Return each base coordinate's limits from the overlap of the legs' reach, with BASE_MARGIN and ROLL_MARGIN."""
    lo = {n: max(r[n][0] for r in reach) for n in reach[0]}
    hi = {n: min(r[n][1] for r in reach) for n in reach[0]}
    limits = {n: (math.floor((lo[n] - BASE_MARGIN) * 1000) / 1000, math.ceil((hi[n] + BASE_MARGIN) * 1000) / 1000)
              for n in "xyz"}
    cap = math.pi / 2 - ROLL_MARGIN
    assert lo["roll"] < -cap and hi["roll"] > cap, (lo["roll"], hi["roll"])
    for n in ("pitch", "yaw"):
        assert lo[n] < 0.01 - math.pi and hi[n] > math.pi - 0.01, (n, lo[n], hi[n])
    limits.update(pitch=(-math.pi, math.pi), roll=(-cap, cap), yaw=(-math.pi, math.pi))
    return limits


def hip_point(root: ET.Element) -> list:
    """Return the hip point, the midpoint of the two hip pitch joints' origins in HIP_LINK."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    origins = []
    for side in SIDES:
        joint = joints[f"{side}_hip_pitch_joint"]
        if joint.find("parent").get("link") != HIP_LINK:
            raise ValueError(f"{side}_hip_pitch_joint hangs from {joint.find('parent').get('link')}, not {HIP_LINK}")
        origins.append(np.array(_floats(joint.find("origin").get("xyz"))))
    return [float(v) + 0.0 for v in (origins[0] + origins[1]) / 2]


def hip_chain(root: ET.Element) -> list:
    """Return the waist's joints from the trunk to HIP_LINK as ``[name, origin xyz, axis]`` rows."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    chain, link = [], "trunk"
    for name in WAIST_JOINTS:
        joint, origin = joints[name], joints[name].find("origin")
        if joint.find("parent").get("link") != link:
            raise ValueError(f"{name} hangs from {joint.find('parent').get('link')}, not {link}")
        rpy = _floats(origin.get("rpy", "0 0 0"))
        if any(rpy):
            raise ValueError(f"{name}: its origin is rotated (rpy {rpy}); the hip chain holds offsets only")
        chain.append([name, _floats(origin.get("xyz")), _floats(joint.find("axis").get("xyz"))])
        link = joint.find("child").get("link")
    if link != HIP_LINK:
        raise ValueError(f"the waist's joints end at {link}, not {HIP_LINK}")
    return chain


def _sole_in_pelvis(joints: dict, side: str, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the position and rotation of ``side``'s sole in the pelvis at that leg's joints ``q``."""
    pos, rot = _chain_pose(joints, tuple(f"{side}_{name}_joint" for name in LEG_JOINTS), np.atleast_2d(q))
    return pos[0] + rot[0] @ np.array(SOLE_OFFSET), rot[0]


def deepest_squat(root: ET.Element, pose: dict) -> dict:
    """Return both legs' joints at the lowest hip point with the soles flat at home and the knees at their limit."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    leg = [f"left_{name}_joint" for name in LEG_JOINTS]
    lower, upper = np.array([soft_limits(joints[name]) for name in leg]).T
    knee, ankle = LEG_JOINTS.index("knee_pitch"), LEG_JOINTS.index("ankle_pitch")
    free = [k for k in range(len(leg)) if k != knee]
    hip, hip_joint = np.array(hip_point(root)), np.array(_floats(joints[leg[0]].find("origin").get("xyz")))
    at_home = np.array([pose[name] for name in leg])
    sole, turn = _sole_in_pelvis(joints, "left", at_home)
    sideways = (turn.T @ (hip_joint - sole))[1]
    lean = _rotations([0.0, 1.0, 0.0], np.array([SQUAT_TRUNK_PITCH]))[0]  # the pelvis's rotation over the sole

    def height(x):
        sole, turn = _sole_in_pelvis(joints, "left", np.insert(x, knee, upper[knee]))
        return (turn.T @ (hip - sole))[2]

    def rule(x):  # zero when the pelvis is turned by lean over the sole and the hip joint at home's sideways offset
        sole, turn = _sole_in_pelvis(joints, "left", np.insert(x, knee, upper[knee]))
        return np.r_[Rotation.from_matrix(lean @ turn).as_rotvec(), (turn.T @ (hip_joint - sole))[1] - sideways]

    ends = []
    for value in np.linspace(lower[ankle], upper[ankle], SQUAT_STARTS):
        start = at_home.copy()
        start[ankle] = value
        end = minimize(height, start[free], method="SLSQP", bounds=list(zip(lower[free], upper[free])),
                       constraints=[{"type": "eq", "fun": rule}], options={"ftol": 1e-12, "maxiter": 500})
        inside = np.all((lower[free] <= end.x) & (end.x <= upper[free]))
        if end.success and inside and np.abs(rule(end.x)).max() < SQUAT_TOLERANCE:
            ends.append((float(end.fun), np.insert(end.x, knee, upper[knee])))
    if not ends:
        raise ValueError(f"no start of the deepest squat's {SQUAT_STARTS} keeps both soles flat on their home poses "
                         f"with the knees at their upper soft limit")
    left = min(ends, key=lambda end: end[0])[1]

    def axis(name):
        return np.array(_floats(joints[name].find("axis").get("xyz")))

    # the right leg's angles, mirroring the left's under y -> -y
    right = np.array([-angle * axis(f"right_{name}_joint") @ (axis(f"left_{name}_joint") * [1.0, -1.0, 1.0])
                      for name, angle in zip(LEG_JOINTS, left)])
    # the right sole's pose in the left sole's frame, at home and in the squat
    gap = []
    for q_left, q_right in ((at_home, np.array([pose[f"right_{name}_joint"] for name in LEG_JOINTS])), (left, right)):
        sole_l, turn_l = _sole_in_pelvis(joints, "left", q_left)
        sole_r, turn_r = _sole_in_pelvis(joints, "right", q_right)
        gap.append(np.r_[turn_l.T @ (sole_r - sole_l), Rotation.from_matrix(turn_l.T @ turn_r).as_rotvec()])
    if np.abs(gap[1] - gap[0]).max() > SQUAT_TOLERANCE:
        raise ValueError(f"the deepest squat's mirrored right sole misses its home pose by {gap[1] - gap[0]}")
    return {**{name: float(v) + 0.0 for name, v in zip(leg, left)},
            **{f"right_{name}_joint": float(v) + 0.0 for name, v in zip(LEG_JOINTS, right)}}


def hip_heights(root: ET.Element, pose: dict) -> tuple[float, float]:
    """Return the hip point's height over the soles at home and in the deepest squat, in metres rounded to 0.1 mm."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    hip = np.array(hip_point(root))
    heights = []
    for q in (pose, {**pose, **deepest_squat(root, pose)}):
        sole, turn = _sole_in_pelvis(joints, "left", np.array([q[f"left_{name}_joint"] for name in LEG_JOINTS]))
        heights.append(round(float((turn.T @ (hip - sole))[2]), 4))
    return tuple(heights)


def mirror_correction(root: ET.Element) -> dict:
    """Return, per right link, the rotation ``C`` that puts a left-frame point ``(x, y, z)`` at ``C @ (x, -y, z)``."""
    parents = _parents(root)
    flip = np.diag([1.0, -1.0, 1.0])
    fix = {}

    def correction(link: str) -> np.ndarray:
        if not link.startswith("right_"):
            return np.eye(3)  # a midline link is its own mirror
        if link not in fix:
            parent, joint = parents[link]
            left = _origin_rotation(parents[_twin(link)][1])
            fix[link] = _origin_rotation(joint).T @ correction(parent) @ flip @ left @ flip
        return fix[link]

    for link in parents:
        correction(link)
    return fix


def pad_points(root: ET.Element, side: str, shape: tuple) -> np.ndarray:
    """Return the ``[5, 3]`` origins of ``side``'s touch pads in its palm's frame with the hand at ``shape``."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    angle = dict(zip((f"{side}_{name}_joint" for name in FINGER_JOINTS), shape))
    for name, joint in joints.items():
        mimic = joint.find("mimic")
        if mimic is not None and mimic.get("joint") in angle:
            driver = angle[mimic.get("joint")]
            angle[name] = float(mimic.get("multiplier", 1.0)) * driver + float(mimic.get("offset", 0.0))
    parents, palm, pads = _parents(root), f"{side}_base_link", []
    for finger in FINGERS:
        chain, link = [], f"{side}_{finger}_touch_link"
        while link != palm:
            link, joint = parents[link]
            chain.insert(0, joint.get("name"))
        q = np.array([[0.0 if joints[name].get("type") == "fixed" else angle[name] for name in chain]])
        pads.append(_chain_pose(joints, tuple(chain), q)[0][0])
    return np.array(pads)


def grasp_frame(root: ET.Element, side: str) -> np.ndarray:
    """Return ``side``'s ``[4, 4]`` tool frame in its palm's frame, GraspGenX's G for the open clamp."""
    if side == "right":
        flip = np.diag([1.0, -1.0, 1.0])
        left, mirror = grasp_frame(root, "left"), mirror_correction(root)["right_base_link"] @ flip
        right = np.eye(4)
        right[:3, :3] = mirror @ left[:3, :3] @ np.diag([1.0, 1.0, -1.0])  # columns M a, M c, -M (a x c)
        right[:3, 3] = mirror @ left[:3, 3]
        return right
    pads = pad_points(root, side, OPEN_CLAMP)
    thumb, fingers = pads[0], pads[1:].mean(axis=0)
    closing = (fingers - thumb) / np.linalg.norm(fingers - thumb)
    approach = np.array([1.0, 0.0, 0.0]) - closing[0] * closing
    approach /= np.linalg.norm(approach)
    g = np.eye(4)  # G in the palm's frame: +X closes, +Y = Z x X, +Z approaches
    g[:3, :3] = np.column_stack([closing, np.cross(approach, closing), approach])
    g[:3, 3] = (thumb + fingers) / 2 - GRASP_ORIGIN_DEPTH * approach
    return g @ np.linalg.inv(np.array(BASE_FROM_G, dtype=float))


def pad_sweeps(root: ET.Element, side: str) -> np.ndarray:
    """Return ``side``'s touch pad origins in its tool frame at shapes from OPEN_CLAMP to CLOSED_CLAMP."""
    tool = grasp_frame(root, side)
    shapes = np.linspace(OPEN_CLAMP, CLOSED_CLAMP, PAD_SWEEP_SAMPLES)
    pads = np.stack([pad_points(root, side, tuple(shape)) for shape in shapes], axis=1)  # [5, S, 3] in the palm's frame
    return (pads - tool[:3, 3]) @ tool[:3, :3]


def mirror_spheres(source: dict, root: ET.Element) -> dict:
    """Return the spheres of every link of LINKS, each right link holding its left twin's spheres mirrored."""
    known = {e.get("name") for e in root.findall("link")}
    allowed = [*MIDLINE, *(f"left_{n}" for n in (*ARM, *HAND, *LEG, FOOT))]
    spheres = {}
    for link, rows in source.items():
        if link not in allowed or link not in known:
            raise ValueError(f"{link}: not a midline or left link of the T2 that can hold spheres")
        rows = [] if rows is None else rows
        if not isinstance(rows, list):
            raise ValueError(f"{link}: its spheres must be a list, got {rows!r}")
        for row in rows:
            centre, radius = (row.get("center"), row.get("radius")) if isinstance(row, dict) else (None, None)
            numbers = [*centre, radius] if isinstance(centre, (list, tuple)) and len(centre) == 3 else [None]
            real = all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in numbers)
            if not real or not radius > 0:
                raise ValueError(f"{link}: a sphere needs a centre of three numbers and a positive radius, got {row!r}")
        spheres[link] = [{"center": [float(v) for v in row["center"]], "radius": float(row["radius"])} for row in rows]
    for link in MIDLINE:
        rows = np.array([[*s["center"], s["radius"]] for s in spheres.get(link, [])]).reshape(-1, 4)
        for row in rows:
            if not (np.abs(rows - row * [1.0, -1.0, 1.0, 1.0]).max(axis=1) < 1e-9).any():
                raise ValueError(f"{link}: its spheres are not symmetric about y = 0 ({row.tolist()} has no twin)")
    fix = mirror_correction(root)
    out = {}
    for link in LINKS:
        if link.startswith("right_"):
            out[link] = [{"center": (np.round(fix[link] @ (np.array(s["center"]) * [1.0, -1.0, 1.0]), 6) + 0.0).tolist(),
                          "radius": s["radius"]} for s in spheres.get(_twin(link), [])]
        else:
            out[link] = spheres.get(link, [])
    return out


def skip_list(root: ET.Element, spheres: dict, extra: list) -> dict:
    """Return the link pairs cuRobo skips in self-collision, each with the first reason that holds."""
    parents = {child: parent for child, (parent, _) in _parents(root).items()}
    parents.update(zip(HELD, GRASP_FRAMES))  # each held object rides its grasp link
    holders = [link for link in LINKS if spheres.get(link)] + HELD
    skip = {}

    def add(a: str, b: str, reason: str) -> None:
        skip.setdefault(tuple(sorted((a, b))), reason)

    for link in holders:
        above = parents.get(link)
        while above is not None and above not in holders:
            above = parents.get(above)
        if above is not None:
            add(link, above, "joint")
    for side, held in zip(SIDES, HELD):
        hand = [f"{side}_{n}" for n in HAND if spheres.get(f"{side}_{n}")]
        for i, a in enumerate(hand):
            for b in hand[i + 1:]:
                add(a, b, "hand")
        for a in hand:
            add(held, a, "held")
    for entry in extra:
        a, b, why = entry.get("a"), entry.get("b"), entry.get("why")
        if not why or not spheres.get(a) or not spheres.get(b):
            raise ValueError(f"a hand-kept skip entry needs two sphere-holding links and a reason, got {entry}")
        add(a, b, why)
        add(_twin(a), _twin(b), why)
    return dict(sorted(skip.items()))


@functools.lru_cache(maxsize=None)
def _stance() -> tuple:
    """Return home, the legs' reach, the base limits and the hip heights, checked and computed once a process."""
    root = build_urdf()
    pose, mid_sole, sole_y = home(root)
    joints = {j.get("name"): j for j in root.findall("joint")}
    for name, value in pose.items():
        if name not in BASE_JOINTS:
            lower, upper = soft_limits(joints[name])
            if not lower <= value <= upper:
                raise ValueError(f"{name}: its home, {value}, is outside its soft range [{lower:.4f}, {upper:.4f}]")
    reach = [leg_reach(root, pose, side) for side in SIDES]
    limits = base_limits(reach)
    for n, (lower, upper) in limits.items():
        if not lower <= pose[f"base_j_{n}"] <= upper:
            raise ValueError(f"base_j_{n}: its home, {pose[f'base_j_{n}']}, is outside the legs' reach [{lower}, {upper}]")
    return pose, mid_sole, sole_y, reach, limits, hip_heights(root, pose)


def _extra_links(mid_sole: list, limits: dict) -> dict:
    """Return the config's massless extra links: base chain, sole frames, held-object links and stance."""
    identity = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    # the heading turns the base chain about the world's vertical axis
    extra = {"base_link_heading": {
        "parent_link_name": "world", "link_name": "base_link_heading", "joint_name": HEADING_JOINT,
        "joint_type": "Z_ROT", "fixed_transform": list(identity), "joint_limits": [-math.pi, math.pi],
        "joint_velocity_limits": [-BASE_VELOCITY_LIMIT, BASE_VELOCITY_LIMIT], "link_mass": 0.0}}
    parent = "base_link_heading"
    for i, (n, joint_type) in enumerate(BASE):
        link = {"parent_link_name": parent}
        if i == len(BASE) - 1:
            link["child_link_name"] = "trunk"
        link.update(link_name=f"base_link_{n}", joint_name=f"base_j_{n}", joint_type=joint_type,
                    fixed_transform=list(identity), joint_limits=list(limits[n]),
                    joint_velocity_limits=[-BASE_VELOCITY_LIMIT, BASE_VELOCITY_LIMIT], link_mass=0.0)
        extra[f"base_link_{n}"] = link
        parent = f"base_link_{n}"
    for side, sole in zip(SIDES, SOLE_FRAMES):
        extra[sole] = {"parent_link_name": f"{side}_{FOOT}", "link_name": sole, "joint_name": f"{sole}_joint",
                       "joint_type": "FIXED", "fixed_transform": [*SOLE_OFFSET, 1.0, 0.0, 0.0, 0.0], "link_mass": 0.0}
    for held, side, frame in zip(HELD, SIDES, GRASP_FRAMES):
        extra[held] = {"parent_link_name": frame, "link_name": held, "joint_name": f"attach_joint_{side}",
                       "joint_type": "FIXED", "fixed_transform": list(identity), "link_mass": 0.0}
    extra["stance"] = {"parent_link_name": "world", "link_name": "stance", "joint_name": "stance_joint",
                       "joint_type": "FIXED", "fixed_transform": [*mid_sole, 1.0, 0.0, 0.0, 0.0], "link_mass": 0.0}
    return extra


def self_collision_buffer(spheres: dict) -> dict:
    """Return each sphere-holding link's CAD overhang outside its spheres in metres, rounded up to the mm."""
    overhang = yaml.safe_load(COVERAGE.read_text())
    return {link: math.ceil(overhang[link]) / 1000 for link in LINKS if spheres.get(link)}


def _kinematics(spheres: dict, skip: dict, mid_sole: list, limits: dict) -> dict:
    """Return the robot config's kinematics without its cspace."""
    after_hands = LINKS.index(f"right_{HAND[-1]}") + 1
    collision_links = [*LINKS[:after_hands], *HELD, *LINKS[after_hands:], *MASS_ONLY]
    ignore = {link: sorted({b if a == link else a for a, b in skip if link in (a, b)}) for link in collision_links}
    return {
        "asset_root_path": "",  # empty, so cuRobo takes the URDF's folder
        "urdf_path": PLANNER_URDF,
        "base_link": "world",
        "tool_frames": list(TOOL_FRAMES),
        "grasp_contact_link_names": [*(f"{s}_{n}" for s in SIDES for n in HAND), *HELD],
        "collision_link_names": collision_links,
        "collision_spheres": SPHERES_YML,
        "collision_sphere_buffer": {},
        "extra_collision_spheres": dict.fromkeys(HELD, HELD_OBJECT_SPHERES),
        "extra_links": _extra_links(mid_sole, limits),
        "lock_joints": dict(LOCK_JOINTS),
        "self_collision_buffer": self_collision_buffer(spheres),
        "self_collision_ignore": {link: others for link, others in ignore.items() if others},
    }


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data) -> bool:  # write a list used twice out in full both times
        return True


def _dump(data: dict) -> str:
    """Return ``data`` as YAML in its own key order."""
    return yaml.dump(data, Dumper=_Dumper, sort_keys=False, default_flow_style=None, width=120)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ASSETS, help="output folder (default: the T2's asset folder)")
    parser.add_argument("--source", type=Path, default=SOURCE, help="the hand-kept sphere file (default: t2/'s)")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    root = build_urdf()
    source = yaml.safe_load(args.source.read_text()) or {}
    spheres = mirror_spheres(source.get("collision_spheres") or {}, root)
    skip = skip_list(root, spheres, source.get("self_collision_extra_ignore") or [])
    pose, mid_sole, sole_y, reach, limits, heights = _stance()  # raises before anything is written

    kinematics = _kinematics(spheres, skip, mid_sole, limits)
    half = {j.get("name"): (float(j.find("limit").get("upper")) - float(j.find("limit").get("lower"))) / 2
            for j in root.findall("joint") if j.get("name") in JOINT_ORDER}
    kinematics["cspace"] = {
        "joint_names": list(JOINT_ORDER),
        "default_joint_position": [pose[j] for j in JOINT_ORDER],
        "cspace_distance_weight": [1.0] * len(JOINT_ORDER),
        "null_space_weight": [1.0] * len(JOINT_ORDER),
        "velocity_scale": [1.0] * len(JOINT_ORDER),
        # how much cuRobo takes off each end of a joint's URDF range to give the soft limits
        "position_limit_clip": [0.0 if j in BASE_JOINTS else half[j] - SOFT_LIMIT_FACTOR * half[j] for j in JOINT_ORDER],
        "max_acceleration": TRAJOPT_MAX_ACCELERATION,
        "max_jerk": TRAJOPT_MAX_JERK,
    }
    config = {
        "robot_cfg": {"kinematics": kinematics},
        "cutamp": {"joint_order": list(JOINT_ORDER), "home": [pose[j] for j in JOINT_ORDER],
                   "sole_frames": list(SOLE_FRAMES), "sole_box": list(SOLE_BOX), "foot_box": list(FOOT_BOX),
                   "sole_y": sole_y, "home_mid_sole": list(mid_sole), "tool_frames": dict(zip(SIDES, GRASP_FRAMES)),
                   "hand_links": {s: [f"{s}_{n}" for n in HAND] for s in SIDES},
                   "finger_joints": {s: [f"{s}_{j}_joint" for j in FINGER_JOINTS] for s in SIDES},
                   "fingers_open": list(OPEN_CLAMP), "fingers_closed": list(CLOSED_CLAMP),
                   "pad_sweeps": {s: (np.round(pad_sweeps(root, s), 6) + 0.0).tolist() for s in SIDES},
                   "head_joints": list(HEAD_JOINTS), "hip_point": hip_point(root), "hip_chain": hip_chain(root),
                   "hip_heights": list(heights),
                   "skip_reasons": {f"{a}|{b}": reason for (a, b), reason in skip.items()}},
    }
    # each leg's x and y reach about its own home sole centre
    sole_base_xy = []
    for one, lateral_offset in zip(reach, (sole_y, -sole_y)):
        sole_xy = np.array([mid_sole[0], mid_sole[1] + lateral_offset])
        sole_base_xy.append((np.array([one["x"], one["y"]]) - sole_xy[:, None]).round(9).tolist())

    ET.indent(root, space="  ")
    (out / PLANNER_URDF).write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")
    (out / SPHERES_YML).write_text(HEADER + _dump({"collision_spheres": {**spheres, **{n: [] for n in MASS_ONLY}}}))
    (out / ROBOT_YML).write_text(ROBOT_HEADER + _dump(config))
    reach_file = {"sole_base_xy": sole_base_xy, "base_margin": BASE_MARGIN}
    (out / REACH_JSON).write_text(json.dumps(reach_file, indent=2) + "\n")


if __name__ == "__main__":
    main()
