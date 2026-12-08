"""Derive cuTAMP's planner model of the Booster T2 from the pinned copy of Booster's URDF (``t2/PROVENANCE.yml``).

Writes into ``--out`` (default: ``cutamp/robots/assets/t2_31dof``), byte for byte the same each run, on the CPU and without the meshes:

- ``t2_planner.urdf``: ``t2/T2_31dof_Revo2Hand.urdf`` with bfm_wm's ankle pitch range, a ``world`` link the trunk
  is fixed to, and a massless grasp link fixed to each palm (``grasp_frame``).
- ``t2_31dof_spheres.yml``: the hand-kept spheres of ``t2/t2_spheres_source.yml`` (midline and left links), with each
  left link's spheres mirrored onto its right link.
- ``t2_31dof.yml``: the cuRobo robot config, with paths relative to its folder: six base joints that float the trunk,
  limited by the legs' reach (``base_limits``); bfm_wm's soft joint limits; Booster's speed and torque limits, as the
  URDF has them; the head locked at 0 and each hand in the open clamp (``OPEN_CLAMP``); each hand's grasp link as
  its tool frame, which cuTAMP approaches and closes along; a sole frame under each foot and a stance frame
  between them; Booster's prepare pose as home, both soles flat on z = 0; and a ``cutamp:`` block (joint order, home,
  the sole frames, sole box, foot box, sole spacing, home mid-sole, the tool frames, each hand's links, the finger
  joints and their open and closed shapes, each touch pad's sweep as the hand closes (``pad_sweeps``), the head's
  joints, the hip point, the waist's joints down to it, its height over the soles at home and in the deepest squat
  (``hip_heights``), and why each link pair is skipped in self-collision) that cuRobo never reads.
- ``sole_base_reach.json``: each leg's x and y reach (``leg_reach``) about its own home sole centre, as T1's
  generator writes T1's.

Run from the repository root: ``python -m builders.robot_model.build_t2 [--out DIR] [--source FILE]``. It takes a few seconds,
nearly all of them the legs' reach.
"""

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
# How far each link's CAD surface stands outside its spheres, in mm (written by sphere_tools.py --write).
COVERAGE = INPUTS / "coverage.yml"
PLANNER_URDF, SPHERES_YML, ROBOT_YML = "t2_planner.urdf", "t2_31dof_spheres.yml", "t2_31dof.yml"
REACH_JSON = "sole_base_reach.json"

SIDES = ("left", "right")
# bfm_wm utils/build_t2_mjcf.py: the base T2_31dof.xml's ankle pitch range, which bfm_wm trains and retargets with, in
# place of the Revo2 file's [-0.837758, 0.575959].
ANKLE_PITCH_RANGE = (-0.645771823, 0.331612558)

# The links that can hold spheres. A side link is f"{side}_{name}".
MIDLINE = ["trunk", "head_yaw_link", "head_pitch_link", "waist_pitch_link", "waist_roll_link", "waist_yaw_link"]
ARM = ["shoulder_pitch_link", "shoulder_roll_link", "elbow_pitch_link", "elbow_yaw_link", "wrist_pitch_link",
       "wrist_yaw_link"]
HAND = ["wrist_roll_link", "base_link", "thumb_metacarpal_link", "thumb_proximal_link", "thumb_distal_link",
        *(f"{f}_{s}_link" for f in ("index", "middle", "ring", "pinky") for s in ("proximal", "distal"))]
LEG = ["hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_pitch_link", "ankle_pitch_link"]
FOOT = "ankle_roll_link"
# The order every file lists them in. The feet come last: cuRobo orders the joints as its collision links first need
# them (T1's generator), and the ankles stay at the end.
LINKS = [*MIDLINE, *(f"{s}_{n}" for s in SIDES for n in (*ARM, *HAND)), *(f"{s}_{n}" for s in SIDES for n in LEG),
         *(f"{s}_{FOOT}" for s in SIDES)]
HELD = [f"attached_object_{s}" for s in SIDES]  # each fixed to its hand's grasp link (GRASP_FRAMES)
# Links with mass that hold no spheres: the logo on the trunk and each fingertip's touch pad, 21 g in all. cuRobo keeps
# only tool frames, collision links and the parents of extra links, and drops every other link with its mass, so
# these are collision links too, listed last, each with no spheres.
MASS_ONLY = ["logo", *(f"{s}_{f}_touch_link" for s in SIDES for f in ("thumb", "index", "middle", "ring", "pinky"))]
HELD_OBJECT_SPHERES = 6  # each held-object link's sphere slots, as on T1

# The Revo2 hand grasps as a whole-hand clamp, the thumb turned in against all four fingers. FINGERS name its touch
# pads ({side}_{finger}_touch_link), FINGER_JOINTS its six driving joints ({side}_{name}_joint); the URDF's mimic tags
# move the rest. The two shapes, in FINGER_JOINTS' order, are the design's (2026-11-29-t2-planner-wiring-design.md,
# "The hand"): open, planned with, the thumb turned fully in (its metacarpal joint's upper limit, 1.57) and straight
# and the four fingers curled 0.35 rad, 80.7 mm from the thumb pad to the finger pads; closed, shown and executed,
# where the pads meet (4.3 mm between the thumb pad and the finger pads' middle).
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_JOINTS = ("thumb_metacarpal", "thumb_proximal", "index_proximal", "middle_proximal", "ring_proximal",
                 "pinky_proximal")
OPEN_CLAMP = (1.57, 0.0, 0.35, 0.35, 0.35, 0.35)
CLOSED_CLAMP = (1.57, 0.72, 0.81, 0.81, 0.81, 0.81)
HEAD_JOINTS = ("aa_head_yaw_joint", "head_pitch_joint")  # its yaw, then its pitch
HEADING_JOINT = "base_j_heading"  # a turn about the vertical between the world and the base chain (_extra_links)
# The head at 0, each hand locked in the open clamp, for the whole plan; the heading at 0 in the shipped file (the
# planner frees it in its own kinematics and locks it per stance in the motion planner's).
LOCK_JOINTS = {
    HEADING_JOINT: 0.0,
    **dict.fromkeys(HEAD_JOINTS, 0.0),
    **{f"{s}_{j}_joint": v for s in SIDES for j, v in zip(FINGER_JOINTS, OPEN_CLAMP)},
}
# GraspGenX's gripper frame G (+Z the approach, +X the closing direction) in the tool frame, as T1's sweep volume places
# it in T1's gripper base (cutamp/robots/assets/t1_description/graspgenx/sweep_volume.json, base_from_G): the approach
# on the tool's +x, the closing direction on its +y, as cuTAMP approaches and closes.
BASE_FROM_G = [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
# Metres from the middle of the open clamp's gap back along the approach to where that line leaves the palm's inner
# face: the nearest hit of that ray on the palm's mesh (left_base_link.STL, booster_assets 12a9751), measured once and
# rounded to 0.1 mm, so the generator reads no meshes; test_grasp_origin_is_where_the_approach_leaves_the_palm measures
# it again.
GRASP_ORIGIN_DEPTH = 0.0624
# Each a massless link of the planner URDF, fixed to its palm ({side}_base_link) at grasp_frame by {side}_grasp_joint:
# a URDF link, not a cuRobo extra link, so that cuRobo walks the arm to it (JOINT_ORDER). The right's is the left's
# mirrored with the axis across the fingers (the tool's +z) reversed, so that both hands approach along +x and close
# from the thumb toward the fingers along +y. Each hand has its own GraspGenX description (write_sweep_volume.py): the
# left hand's does not fit the right hand in both boxes, being off by up to 6 mm across the fingers half-open.
GRASP_FRAMES = ("left_grasp_link", "right_grasp_link")
# The shapes each pad's sweep is sampled at, evenly from OPEN_CLAMP to CLOSED_CLAMP (pad_sweeps): the fewest that keep
# consecutive pad positions at most UNIT_M (cutamp.stepping.stance, 5 mm, the planner's position tolerance) apart, on
# both hands, so a pad that closes through an object's surface has a sample within it. At 13 the widest step is the
# thumb pad's, 4.85 mm; at 12 it is 5.29 mm. test_pad_sweeps_run_from_the_open_clamp_to_the_closed holds the rule.
PAD_SWEEP_SAMPLES = 13

# The floating base: six massless single-axis joints from world to the trunk, x, y, z, then YXZ Euler: pitch about the
# world's y, roll, then yaw about the trunk's z. T1's chain, names and order (cuTAMP's floor-force code assumes it).
BASE = (("x", "X_PRISM"), ("y", "Y_PRISM"), ("z", "Z_PRISM"), ("pitch", "Y_ROT"), ("roll", "X_ROT"), ("yaw", "Z_ROT"))
BASE_JOINTS = [f"base_j_{n}" for n, _ in BASE]
WAIST_JOINTS = ("waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint")  # the trunk's down to the pelvis
HIP_LINK = "waist_yaw_link"  # the pelvis: the waist's last link, which both hip pitch joints hang from
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw", "wrist_pitch", "wrist_yaw", "wrist_roll")
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")  # f"{side}_{name}_joint"
# The cspace's joints in cuRobo's own order for TOOL_FRAMES and the collision links below: the base, each arm (to its
# grasp frame), then the joints the collision links first need, in their order: the waist, each leg down to its ankle
# pitch, and the two ankle rolls (the feet come last in LINKS); T1's layout. cuRobo walks the chain to the first tool
# frame, then each other link's chain in turn, but adds an extra link without walking its chain (cuRobo v0.9.0,
# curobo/_src/robot/loader/kinematics_loader.py, _build_chain), which is why the grasp frames are URDF links. The
# head and fingers are locked and not among them. cuRobo adds position_limit_clip after putting the cspace in this
# order and never reorders the clip itself, so the file must list it so already; test_joint_order_is_curobos holds
# the list to what cuRobo builds.
JOINT_ORDER = [*BASE_JOINTS, *(f"{s}_{n}_joint" for s in SIDES for n in ARM_JOINTS), *WAIST_JOINTS,
               *(f"{s}_{n}_joint" for s in SIDES for n in LEG_JOINTS[:-1]),
               *(f"{s}_{LEG_JOINTS[-1]}_joint" for s in SIDES)]

# Home: Booster's "prepare" pose, which its deploy code stands the T2 in before a policy starts (booster_deploy
# 7bb1462, booster_deploy/robots/t2.py lines 109-116, prepare_state.joint_pos); a joint not listed is at 0. It leaves
# the hip pitch joints, whose axes are canted 15 degrees, at 0, so the feet stay straight; the knees and ankles leave
# each foot pitched 0.05 rad against the trunk, so the soles lie flat with the trunk leaning back by that (home()).
HOME_POSE = {
    "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": -1.3, "left_elbow_yaw_joint": -0.5,
    "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": 1.3, "right_elbow_yaw_joint": 0.5,
    "left_knee_pitch_joint": 0.23, "left_ankle_pitch_joint": -0.18,
    "right_knee_pitch_joint": 0.23, "right_ankle_pitch_joint": -0.18,
}

# Booster's foot box (booster_assets 12a9751, robots/T2/T2_31dof_Revo2Hand/T2_31dof_Revo2Hand.xml, geom
# left_ankle_collision: size 0.10791 0.040886 0.037616 at pos 0.042485 0 0.005110 in the ankle roll link; the right one
# is the same): FOOT_BOX is twice those half sizes, metres. The sole is its bottom face: SOLE_OFFSET is that face's
# centre in the link, SOLE_BOX its length and width.
FOOT_BOX = (0.21582, 0.081772, 0.075232)
SOLE_OFFSET = (0.042485, 0.0, -0.032506)
SOLE_BOX = FOOT_BOX[:2]
SOLE_FRAMES = ("left_sole_link", "right_sole_link")
TOOL_FRAMES = [*GRASP_FRAMES, *SOLE_FRAMES, "stance"]  # the grasp frames, the soles, the stance: T1's five

SOFT_LIMIT_FACTOR = 0.9  # bfm_wm 19f7588 robot/t2.py line 149, soft_joint_pos_limit_factor: the planner's joint ranges
# The base joints exist only because cuRobo needs a fixed root, so their limits are the legs' reach (base_limits),
# never a bound of their own. leg_reach draws REACH_SAMPLES poses of each leg, trunk to sole, the waist's three joints
# included, uniformly inside the soft limits (seed 0); the REFINE_STARTS best of each x, y and z extreme start a
# bounded L-BFGS-B. x, y and z then get BASE_MARGIN on each side, rounded out to the mm. Roll stops ROLL_MARGIN short
# of the singularity at |roll| = pi/2, the trunk on its side. T1's rule and margins; the sampling is not T1's, which
# starts from the best points of a grid of 7 values per joint: on the T2's nine joints the best grid points sit
# together on the joints' bounds, and the search from them stopped 4.6 mm short of the sideways extreme.
REACH_SAMPLES = 100_000
REFINE_STARTS = 8
BASE_MARGIN = 0.01  # m
ROLL_MARGIN = 0.1  # rad
# The deepest squat (deepest_squat) starts from home at this many ankle pitch values, evenly across its soft range:
# T1's scan for its deepest hip height (cutamp/tests/test_functional_stability.py,
# test_the_deepest_hip_height_is_the_knee_limits_squat_on_flat_soles).
SQUAT_STARTS = 13
# The trunk's forward pitch in the deepest squat, rad: T1's deep-squat hinge (cutamp/utils/reachability_fk.py,
# POSTURES["deep_squat_hinge"].trunk_pitch), at which T1's rule for HIP_HEIGHT_DEEPEST plants its squat
# (cutamp/tests/test_functional_stability.py). With the waist at home the pelvis takes the same pitch.
SQUAT_TRUNK_PITCH = 0.6
# A search's end counts only where its rule holds to this, radians and metres: far inside the 1e-6 to which the
# assets test holds the soles on their home poses, and far above SLSQP's residue at its feasible ends here (2e-16).
SQUAT_TOLERANCE = 1e-9
# cuRobo's trajectory pacing, T1's values carried over (build_t1.py says how they came about):
# trajopt times each segment against them. They are not robot limits, and they are not checked on the T2: nothing
# plans on it yet.
TRAJOPT_MAX_ACCELERATION = 15.0  # rad/s^2 (m/s^2 on the base's x, y, z)
TRAJOPT_MAX_JERK = 100.0  # rad/s^3
BASE_VELOCITY_LIMIT = 2.0  # rad/s, m/s: each of the six virtual base joints

HEADER = ("# Generated by builders/robot_model/build_t2.py from the pinned copy of Booster's T2\n"
          "# (builders/robot_model/t2/PROVENANCE.yml). Do not edit.\n")
ROBOT_HEADER = HEADER + (
    "# cuRobo robot config of the T2's planner model; paths are relative to this folder. The six base joints float the\n"
    "# trunk; their limits are the legs' reach, never a bound of their own. The cspace lists cuRobo's own joint order\n"
    "# for these tool frames and collision links, because cuRobo adds position_limit_clip (bfm_wm's soft limits) after\n"
    "# reordering the cspace and never reorders the clip itself. Speed and torque limits are the URDF's (Booster's\n"
    "# motor table); cuRobo applies velocity_scale twice, so read velocity limits from cuRobo, not from this file.\n"
    "# max_acceleration, max_jerk and the base joints' velocity limits are cuRobo's pacing settings, carried over from\n"
    "# T1: not robot limits, and not checked on the T2. The fingers are locked in the open clamp; each hand's tool\n"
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
    """The planner URDF's root: the vendor file with ANKLE_PITCH_RANGE on both ankles, a ``world`` link the trunk is
    fixed to (cuRobo cannot float a file's root, so the base joints hang the trunk from it), and at the end each
    hand's grasp link, massless, fixed to its palm at ``grasp_frame`` by ``{side}_grasp_joint``."""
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
        # URDF rpy turns about the fixed x, then y, then z: scipy's extrinsic "xyz"
        ET.SubElement(joint, "origin", xyz=text(frames[side][:3, 3]),
                      rpy=text(Rotation.from_matrix(frames[side][:3, :3]).as_euler("xyz")))
        ET.SubElement(joint, "parent", link=f"{side}_base_link")
        ET.SubElement(joint, "child", link=frame)
        root.append(ET.Element("link", name=frame))
        root.append(joint)
    return root


def _twin(name: str) -> str:
    """The other side's link of that name; a midline link is its own."""
    for side, other in (SIDES, SIDES[::-1]):
        if name.startswith(f"{side}_"):
            return f"{other}_{name[len(side) + 1:]}"
    return name


def _parents(root: ET.Element) -> dict:
    """``{child link: (parent link, joint element)}`` of the URDF."""
    return {j.find("child").get("link"): (j.find("parent").get("link"), j) for j in root.findall("joint")}


def _origin_rotation(joint: ET.Element) -> np.ndarray:
    """The rotation of a joint's origin: URDF rpy, about the fixed x, then y, then z."""
    origin = joint.find("origin")
    r, p, y = _floats(origin.get("rpy", "0 0 0")) if origin is not None else (0.0, 0.0, 0.0)
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rotations(axis: list, angle: np.ndarray) -> np.ndarray:
    """``[N, 3, 3]``: rotations by ``angle`` ``[N]`` about the unit ``axis`` (Rodrigues)."""
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def _chain_pose(joints: dict, chain: tuple, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The position ``[N, 3]`` and rotation ``[N, 3, 3]``, in the frame of the chain's first parent link, of the link
    at the end of ``chain``'s joints (names; ``joints`` is ``{name: joint element}``) at their angles ``q``
    ``[N, len(chain)]``."""
    rot, pos = np.broadcast_to(np.eye(3), (len(q), 3, 3)), np.zeros((len(q), 3))
    for name, angle in zip(chain, q.T):
        joint = joints[name]
        pos = pos + rot @ np.array(_floats(joint.find("origin").get("xyz")))
        rot = rot @ _origin_rotation(joint) @ _rotations(_floats(joint.find("axis").get("xyz")), angle)
    return pos, rot


def _trunk_on_sole(joints: dict, leg: tuple, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The trunk's position ``[N, 3]`` and rotation ``[N, 3, 3]`` in the frame of the sole at the end of ``leg``'s
    joints, at their angles ``q`` ``[N, len(leg)]``."""
    pos, rot = _chain_pose(joints, leg, q)
    pos = pos + rot @ np.array(SOLE_OFFSET)
    rot_t = rot.transpose(0, 2, 1)
    return -(rot_t @ pos[..., None])[..., 0], rot_t


def leg_chain(side: str) -> tuple:
    """The nine joints from the trunk to ``side``'s foot: the waist's three, then the leg's six."""
    return (*WAIST_JOINTS, *(f"{side}_{name}_joint" for name in LEG_JOINTS))


def home(root: ET.Element) -> tuple[dict, list, float]:
    """Home by joint name: the body at HOME_POSE (every joint cuRobo moves, so not the locked head and fingers), and
    the base at (x, y, z, pitch, 0, 0) with the midpoint of the two ankle pitch axes over the world origin, both sole
    bottoms on z = 0 and the pitch that lays both soles flat. Also the home mid-sole ``[x, y, 0]`` and half the
    distance between the sole centres.

    Raises a ValueError that names the foot when no base pitch lays both soles flat and pointing along x, as with a
    pose that bends the canted hip pitch joints."""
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
    """bfm_wm's soft limits of ``joint``: its URDF range's midpoint plus and minus SOFT_LIMIT_FACTOR of half the
    range."""
    limit = joint.find("limit")
    lower, upper = float(limit.get("lower")), float(limit.get("upper"))
    mid, half = (lower + upper) / 2, (upper - lower) / 2
    return mid - SOFT_LIMIT_FACTOR * half, mid + SOFT_LIMIT_FACTOR * half


def leg_reach(root: ET.Element, home: dict, side: str) -> dict:
    """``{coordinate: (min, max)}``: the extremes of the trunk's base coordinates (x, y, z and YXZ's pitch, roll and
    yaw) over the ``side`` leg's soft limits, with its sole on its home pose. x, y and z are refined; the angles are
    the drawn poses'."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    leg = leg_chain(side)
    lower, upper = np.array([soft_limits(joints[name]) for name in leg]).T
    drawn = np.random.default_rng(0).uniform(lower, upper, size=(REACH_SAMPLES, len(leg)))
    trunk, _ = _trunk_on_sole(joints, leg, np.array([[home[name] for name in leg]]))
    # The sole's home position in the world. It stands flat and along x there (home()), so the sole frame is the
    # world's but for this shift, and the trunk's rotation in it is the base's.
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
    """Each base coordinate's limits, by name, from the legs' reach (``leg_reach``). Each leg's reach, its sole on its
    home pose, holds every trunk pose that both planted soles allow, so the overlap of the two never binds before the
    legs do: x, y and z take it, BASE_MARGIN wider.

    One leg alone turns the trunk every way, so pitch and yaw end at the chart's edges, and roll ROLL_MARGIN short of
    the singularity: a lean onto the trunk's side, which both planted soles keep it far from."""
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
    """The hip point: the midpoint of the two hip pitch joints' origins, in HIP_LINK. Raises a ValueError when a hip
    pitch joint hangs from another link."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    origins = []
    for side in SIDES:
        joint = joints[f"{side}_hip_pitch_joint"]
        if joint.find("parent").get("link") != HIP_LINK:
            raise ValueError(f"{side}_hip_pitch_joint hangs from {joint.find('parent').get('link')}, not {HIP_LINK}")
        origins.append(np.array(_floats(joint.find("origin").get("xyz"))))
    return [float(v) + 0.0 for v in (origins[0] + origins[1]) / 2]


def hip_chain(root: ET.Element) -> list:
    """``[[name, origin xyz, axis]]``: the waist's joints (WAIST_JOINTS) from the trunk to HIP_LINK, each turning about
    its axis at its origin's offset. Raises a ValueError when one's origin is rotated, which that form cannot hold, or
    when they do not run from the trunk to HIP_LINK."""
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
    """The position ``[3]`` and rotation ``[3, 3]`` of ``side``'s sole in the pelvis (HIP_LINK), at that leg's six
    joints ``q`` (LEG_JOINTS' order)."""
    pos, rot = _chain_pose(joints, tuple(f"{side}_{name}_joint" for name in LEG_JOINTS), np.atleast_2d(q))
    return pos[0] + rot[0] @ np.array(SOLE_OFFSET), rot[0]


def deepest_squat(root: ET.Element, pose: dict) -> dict:
    """The leg joints, both sides, of the lowest the hip point (``hip_point``) gets with both soles flat on their home
    poses, the knees at their upper soft limit, the trunk pitched SQUAT_TRUNK_PITCH forward with the waist at home and
    every other leg joint inside its soft range: T1's rule for its deepest hip height (cutamp/robots/t1.py,
    HIP_HEIGHT_DEEPEST). ``pose`` is home by joint name (``home()``).

    SLSQP lowers the hip point over the left sole by the left leg's other five joints, from home with the knee at its
    upper soft limit and the ankle pitch at each of SQUAT_STARTS values evenly across its soft range (T1's scan),
    holding the pelvis pitched SQUAT_TRUNK_PITCH forward over the sole, unrolled and unturned, and the left hip pitch
    joint at its home sideways offset from it. The right leg takes the left's mirror image, so it stands on its home
    pose too. The lowest end that keeps the rule (to SQUAT_TOLERANCE) wins. Raises a ValueError when no end keeps it,
    or when the mirrored right sole misses its home pose."""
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
        # ftol far below the 0.1 mm the heights are rounded to; every start ends in under 20 iterations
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

    # The mirror y -> -y keeps a turn about y and reverses one about x or z: the right joint's angle is the left's
    # times minus its axis dotted with the left's axis mirrored.
    right = np.array([-angle * axis(f"right_{name}_joint") @ (axis(f"left_{name}_joint") * [1.0, -1.0, 1.0])
                      for name, angle in zip(LEG_JOINTS, left)])
    # The right sole in the left sole's frame, through the pelvis: where it is at home.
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
    """The hip point's height over the soles, metres, at home (``pose``) and in ``deepest_squat``, each rounded to
    0.1 mm as T1's two constants are."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    hip = np.array(hip_point(root))
    heights = []
    for q in (pose, {**pose, **deepest_squat(root, pose)}):
        sole, turn = _sole_in_pelvis(joints, "left", np.array([q[f"left_{name}_joint"] for name in LEG_JOINTS]))
        heights.append(round(float((turn.T @ (hip - sole))[2]), 4))
    return tuple(heights)


def mirror_correction(root: ET.Element) -> dict:
    """``{right link: C}``, ``C`` ``[3, 3]``: a point ``(x, y, z)`` of a left link's frame belongs at
    ``C @ (x, -y, z)`` in its right link's frame.

    ``C`` is the identity where the right link's frame is the mirror of the left's. Booster's file turns
    ``left_middle_distal_joint`` and ``left_ring_distal_joint`` by 7.25 degrees (rpy 0 0.12654 0) and not their right
    twins, and the meshes make up for it, so those two links get that turn. Rotations only: the twins' origin
    positions are not compared (the thumbs' differ by about 1 mm, and the meshes do not follow that)."""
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
    """``[5, 3]``: the origins of ``side``'s touch pads, ``{side}_{finger}_touch_link`` for FINGERS, in its palm's
    frame, ``{side}_base_link``, with the hand's six driving joints (FINGER_JOINTS) at ``shape`` and each coupled
    joint following its driver by the URDF's mimic tag."""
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
    """``[4, 4]``: ``side``'s tool frame in its palm's frame, ``{side}_base_link``: GraspGenX's G for the open clamp,
    placed by BASE_FROM_G, so the tool's +x approaches and its +y closes.

    On the left, G's closing axis runs from the thumb pad to the middle of the four finger pads (pad_points at
    OPEN_CLAMP); its approach is the palm's +x less its part along that, pointing out of the hand; its origin lies
    on the approach line through the middle of the gap, GRASP_ORIGIN_DEPTH back, where that line leaves the palm.
    The right's is the left's mirrored (mirror_correction), and a mirror image is not a rotation, so one axis is
    reversed: the tool's +z, across the four fingers, so that on both hands the tool's +x approaches out of the palm
    and its +y closes from the thumb pad toward the middle of the finger pads. Each hand has its own GraspGenX
    description, measured from its own pads in this frame (write_sweep_volume.py): the left hand's does not fit the
    right hand in both boxes (it is off by up to 6 mm across the fingers half-open)."""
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
    """``[5, PAD_SWEEP_SAMPLES, 3]``: each of ``side``'s touch pad origins (FINGERS' order, thumb first) as the hand
    closes, in its tool frame (``grasp_frame``), at PAD_SWEEP_SAMPLES shapes evenly from OPEN_CLAMP to CLOSED_CLAMP,
    each driving joint linearly, from that hand's own joints (``pad_points``)."""
    tool = grasp_frame(root, side)
    shapes = np.linspace(OPEN_CLAMP, CLOSED_CLAMP, PAD_SWEEP_SAMPLES)
    pads = np.stack([pad_points(root, side, tuple(shape)) for shape in shapes], axis=1)  # [5, S, 3], the palm's frame
    return (pads - tool[:3, 3]) @ tool[:3, :3]


def mirror_spheres(source: dict, root: ET.Element) -> dict:
    """``{link: [{"center": [x, y, z], "radius": r}]}`` for every link of LINKS, in that order, from the hand-kept
    ``source`` of midline and left links: each right link holds its left link's spheres under ``mirror_correction``.
    A link ``source`` leaves out holds none. Raises a ValueError that names the link for a key that is not a midline
    or left link, a sphere that is not three numbers and a positive radius, or midline spheres that are not symmetric
    about y = 0."""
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
    """``{(link a, link b): reason}``, pairs sorted: the link pairs cuRobo skips in self-collision, each for the first
    reason that holds (design 7.5).

    - ``"joint"``: a link and the nearest sphere-holding link above it in the tree: their mating surfaces touch.
    - ``"hand"``: two links of one hand, whose relative pose is the finger pose, which the planner does not choose.
    - ``"held"``: a held object and a link of the hand that holds it.
    - a hand-kept entry's ``why``, for it and its left-right twin: ``extra`` is
      ``[{"a": link, "b": link, "why": text}]``. Raises a ValueError when ``why`` is missing or a link holds no spheres.
    """
    parents = {child: parent for child, (parent, _) in _parents(root).items()}
    parents.update(zip(HELD, GRASP_FRAMES))  # each held object rides its grasp link, a URDF link on its palm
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
    """``home()``'s three values, the two legs' reach (``leg_reach``) and ``base_limits`` of it, checked, and
    ``hip_heights``: a ValueError names a joint whose home lies outside its soft range, or a base coordinate outside
    its limits. Worked out once a process: the reach takes a few seconds."""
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
    """The YAML's extra links, every one massless: the base chain, the sole frames, the held-object links and
    stance. A held object is fixed to its hand's grasp link (in the URDF) at the identity: the motion solver takes the
    tool frame's pose as the attach link's."""
    identity = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    # The heading: the base chain's six numbers are the trunk's pose in the world frame turned by it about the origin.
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
    """Per link that holds spheres, in metres: how far its CAD surface stands outside them (``COVERAGE``), rounded up
    to a whole millimetre. A held part and a link without spheres get none."""
    overhang = yaml.safe_load(COVERAGE.read_text())
    return {link: math.ceil(overhang[link]) / 1000 for link in LINKS if spheres.get(link)}


def _kinematics(spheres: dict, skip: dict, mid_sole: list, limits: dict) -> dict:
    """The robot config's kinematics, except its cspace."""
    after_hands = LINKS.index(f"right_{HAND[-1]}") + 1
    collision_links = [*LINKS[:after_hands], *HELD, *LINKS[after_hands:], *MASS_ONLY]
    ignore = {link: sorted({b if a == link else a for a, b in skip if link in (a, b)}) for link in collision_links}
    return {
        "asset_root_path": "",  # cuRobo then takes the URDF's folder, this one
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
    """YAML in the dict's own key order."""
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
        # the soft limits: cuRobo takes this much off each end of a joint's URDF range; the base keeps its own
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
    # Each leg's x and y reach about its own home sole centre, written as T1's generator writes T1's
    # (build_t1.py, main), so that it moves with a sole to a new stance.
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
