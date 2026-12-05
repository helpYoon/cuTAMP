"""Derive cuTAMP's T1 planner model from the pinned copy of bfm_wm's T1.

Writes the planner model and its wrist visuals into ``--out`` (default: ``cutamp/robots/assets/t1_29dof``). They
depend on the pinned copy (``t1/``, and the meshes in the asset folder), cuTAMP's gripper (``t1/gripper.urdf``) and the
upper-body collision model (``t1/upper_body_spheres.yml`` and the collision lists below), and are written byte for
byte the same each run:

- ``t1_planner.urdf``: ``t1/T1_29dof.urdf`` with bfm_wm's CamelCase names, a ``world`` link fixed to Trunk and the
  articulated gripper, weightless, at its mount on each hand. The wrist visuals retain the vendor mount
  and camera. The original AL7/AR7 meshes also include a complete, fixed-open gripper.
- ``t1_29dof_spheres.yml``: the upper-body, hip housing, thigh, shank and foot spheres.
- ``t1_29dof.yml``: the cuRobo robot config, with paths relative to its folder, its six base joints' limits the legs'
  reach (``_base_limits``), and a ``cutamp:`` block (joint order, home, sole box, sole y, home mid-sole) that cuRobo
  never reads.

Run from the repository root, on a machine with a CUDA device (``_curobo_joint_order``):
``python -m builders.robot_model.build_t1 [--out DIR]``.
"""

import argparse
import copy
import itertools
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
import yaml
import yourdfpy
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "t1"
ASSETS = HERE.parents[1] / "cutamp" / "robots" / "assets" / "t1_29dof"
VENDOR_URDF = INPUTS / "T1_29dof.urdf"
ACTUATORS = INPUTS / "t1_actuators.npz"
PLANNER_URDF, ROBOT_YML, SPHERES_YML = "t1_planner.urdf", "t1_29dof.yml", "t1_29dof_spheres.yml"
UPPER_BODY_SPHERES = INPUTS / "upper_body_spheres.yml"

# bfm_wm utils/build_t1_mjcf.py:25-38, copied: vendor names to bfm_wm's, which equal t1.xml's and T1_JOINT_NAMES.
_ARM = {"shoulder_pitch": "Shoulder_Pitch", "shoulder_roll": "Shoulder_Roll", "elbow_pitch": "Elbow_Pitch",
        "elbow_yaw": "Elbow_Yaw", "wrist_pitch": "Wrist_Pitch", "wrist_yaw": "Wrist_Yaw", "wrist_roll": "Hand_Roll"}
_ARM_LINK = dict(zip(_ARM, ("1", "2", "3", "4", "5", "6", None)))
_LEG = {"hip_pitch": ("Hip_Pitch", "Hip_Pitch"), "hip_roll": ("Hip_Roll", "Hip_Roll"),
        "hip_yaw": ("Hip_Yaw", "Hip_Yaw"), "knee_pitch": ("Knee_Pitch", "Shank"),
        "ankle_pitch": ("Ankle_Pitch", "Ankle_Cross"), "ankle_roll": ("Ankle_Roll", None)}
JOINT_MAP = {"aahead_yaw_joint": "AAHead_yaw", "aahead_pitch_joint": "Head_pitch", "waist_yaw_joint": "Waist"}
BODY_MAP = {"trunk": "Trunk", "aahead_yaw_link": "H1", "aahead_pitch_link": "H2", "waist_yaw_link": "Waist"}
for _side, _S in (("left", "Left"), ("right", "Right")):
    for _k, _v in _ARM.items():
        JOINT_MAP[f"{_side}_{_k}_joint"] = f"{_S}_{_v}"
        BODY_MAP[f"{_side}_{_k}_link"] = f"A{_S[0]}{_ARM_LINK[_k]}" if _ARM_LINK[_k] else f"{_side}_hand_link"
    for _k, (_j, _b) in _LEG.items():
        JOINT_MAP[f"{_side}_{_k}_joint"] = f"{_S}_{_j}"
        BODY_MAP[f"{_side}_{_k}_link"] = f"{_b}_{_S}" if _b else f"{_side}_foot_link"

# bfm_wm robot/t1.py:49, copied: the MJCF's joint order, and the order of t1_actuators.npz's arrays.
T1_JOINT_NAMES = [
    "AAHead_yaw", "Head_pitch",
    "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
    "Left_Wrist_Pitch", "Left_Wrist_Yaw", "Left_Hand_Roll",
    "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
    "Right_Wrist_Pitch", "Right_Wrist_Yaw", "Right_Hand_Roll",
    "Waist",
    "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
    "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll",
]
SIDES = (("left", "Left"), ("right", "Right"))
HEAD = ("AAHead_yaw", "Head_pitch")  # locked at 0; H2 stays in the tree as a collision link, so its mass counts
FINGERS = tuple(f"{s}_Link{n}" for s, _ in SIDES for n in ("1", "11", "2", "22"))  # locked open
GRIPPER_LINKS = tuple(f"{s}_{n}" for s, _ in SIDES for n in ("base_link", "Link1", "Link2", "Link11", "Link22"))
BODY_JOINTS = [j for j in T1_JOINT_NAMES if j not in HEAD]

# The floating base: six massless single-axis joints from world to Trunk, x, y, z, then YXZ Euler: pitch about the
# world's y, roll, then yaw about the Trunk's z (floor_wrench.base_wrench assumes this order). YXZ is singular at
# |roll| = 90 deg, the Trunk lying on its side, which planted soles cannot reach. Stage 2's ZYX was singular at a
# 90 deg bow, which floor picks reach. The joints exist only because cuRobo needs a fixed root, so their limits are
# the legs' reach (_base_limits), never a bound of their own.
BASE = (("x", "X_PRISM"), ("y", "Y_PRISM"), ("z", "Z_PRISM"), ("pitch", "Y_ROT"), ("roll", "X_ROT"), ("yaw", "Z_ROT"))
BASE_JOINTS = [f"base_j_{n}" for n, _ in BASE]
# _base_limits samples the Trunk's pose over each leg: Trunk to the sole, Waist included, since it turns the pelvis both
# hips hang from. LEG_GRID values per joint span its soft range, ends included; the REFINE_STARTS best samples of each
# x, y and z extreme start a bounded L-BFGS-B. x, y and z then get BASE_MARGIN on each side, rounded out to the mm.
# Roll stops ROLL_MARGIN short of the singularity at |roll| = pi/2, where base_wrench divides by cos(roll) and the
# pitch and yaw axes line up: there 1/cos(roll) is 10.0.
LEG_CHAIN = ("Waist", "Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")
LEG_GRID = 7
REFINE_STARTS = 8
BASE_MARGIN = 0.01  # m
ROLL_MARGIN = 0.1  # rad

SOFT_LIMIT_FACTOR = 0.9  # bfm_wm robot/t1.py:118, T1_CFG.soft_joint_pos_limit_factor
ANKLE_PITCH = ("Left_Ankle_Pitch", "Right_Ankle_Pitch")  # capped at the motor's top speed, npz v_max (7.4a)
# Trajopt's internal timing. Trajopt times each segment against these, so they shape each path, its time profile and
# its fastest pace. The balance gate checks that timing as it is (motion_solver._supported_segment_gate), so their
# shape and pace reach every exported motion. They are not robot facts: the
# acceleration and jerk caps are trajopt's pace limits for the T1, and the base's velocity limit is cuRobo's
# default for extra links (link_params.py:32), written out. With non-binding caps in their place (1e4, 1e6, 1e3) both
# seed-0 runs of P2's check set failed every candidate's first trajopt on torque, when its success test still judged
# torque at its own pace (before 2026-11-09). Trajopt keeps these: they set every exported motion's pace.
TRAJOPT_MAX_ACCELERATION = 15.0  # rad/s^2 (m/s^2 on the base's x, y, z)
TRAJOPT_MAX_JERK = 100.0  # rad/s^3
BASE_VELOCITY_LIMIT = 2.0  # rad/s, m/s: each of the six virtual base joints

# Design 7.2's sole frame and sole box, which _check_soles finds at the foot collision box's bottom centre and its x
# and y, to the 0.1 mm the design gives them in.
SOLE_OFFSET = (0.0101, 0.0, -0.0433)
SOLE_BOX = (0.2249, 0.100)
SOLE_FRAMES = tuple(f"{s}_sole_link" for s, _ in SIDES)
TOOL_FRAMES = ["left_base_link", "right_base_link", *SOLE_FRAMES, "stance"]

# The upper body's collision model, copied from the generated t1_29dof.yml: the links cuRobo checks, the links whose
# contact counts as the grasp's, the attached-object sphere budgets and the self-collision pairs to skip. The legs'
# links, the base chain and the hips' entries are added below.
GRASP_CONTACT_LINK_NAMES = ["left_hand_link", "left_base_link", "left_Link1", "left_Link11", "left_Link2",
    "left_Link22", "right_hand_link", "right_base_link", "right_Link1", "right_Link11", "right_Link2", "right_Link22",
    "attached_object_left", "attached_object_right"]
COLLISION_LINK_NAMES = ["Waist", "Trunk", "H1", "H2", "AL1", "AL2", "AL3", "AL4", "AL5", "AL6", "left_hand_link",
    "left_base_link", "left_Link1", "left_Link11", "left_Link2", "left_Link22", "AR1", "AR2", "AR3", "AR4", "AR5",
    "AR6", "right_hand_link", "right_base_link", "right_Link1", "right_Link11", "right_Link2", "right_Link22",
    "attached_object_left", "attached_object_right"]
# Each attach link's sphere slots, so the spheres a held block gets: motion_solver._attach_object fits as many as the
# link has. 6 cover a 5 cm block.
HELD_OBJECT_SPHERES = 6
EXTRA_COLLISION_SPHERES = {"attached_object_left": HELD_OBJECT_SPHERES, "attached_object_right": HELD_OBJECT_SPHERES}
SELF_COLLISION_IGNORE = {
    "Waist": ["Trunk", "H1", "H2", "AL1", "AL2", "AL3", "AR1", "AR2", "AR3"],
    "Trunk": ["Waist", "H1", "H2", "AL1", "AL2", "AL3", "AR1", "AR2", "AR3"],
    "H1": ["H2", "Trunk", "Waist", "AL1", "AL2", "AL3", "AR1", "AR2", "AR3"],
    "H2": ["H1", "Trunk", "Waist", "AL1", "AL2", "AL3", "AL4", "AR1", "AR2", "AR3", "AR4"],
    "AL1": ["AL2", "AL3", "AL4", "Trunk", "Waist", "H1", "H2", "AR1"],
    "AL2": ["AL1", "AL3", "AL4", "AL5", "Trunk", "Waist", "H1", "H2", "AR1", "AR2"],
    "AL3": ["AL1", "AL2", "AL4", "AL5", "AL6", "Trunk", "Waist", "H2"],
    "AL4": ["AL2", "AL3", "AL5", "AL6", "left_hand_link", "H2"],
    "AL5": ["AL3", "AL4", "AL6", "left_hand_link", "left_base_link"],
    "AL6": ["AL4", "AL5", "left_hand_link", "left_base_link", "left_Link1", "left_Link11"],
    "left_hand_link": ["AL5", "AL6", "left_base_link", "left_Link1", "left_Link11", "left_Link2", "left_Link22",
        "attached_object_left"],
    "left_base_link": ["AL6", "left_hand_link", "left_Link1", "left_Link11", "left_Link2", "left_Link22",
        "attached_object_left"],
    "left_Link1": ["left_Link11", "left_Link2", "left_Link22", "left_base_link", "left_hand_link",
        "attached_object_left"],
    "left_Link11": ["left_Link1", "left_Link2", "left_Link22", "left_base_link", "left_hand_link",
        "attached_object_left"],
    "left_Link2": ["left_Link1", "left_Link11", "left_Link22", "left_base_link", "left_hand_link",
        "attached_object_left"],
    "left_Link22": ["left_Link1", "left_Link11", "left_Link2", "left_base_link", "left_hand_link",
        "attached_object_left"],
    "AR1": ["AR2", "AR3", "AR4", "Trunk", "Waist", "H1", "H2", "AL1"],
    "AR2": ["AR1", "AR3", "AR4", "AR5", "Trunk", "Waist", "H1", "H2", "AL1", "AL2"],
    "AR3": ["AR1", "AR2", "AR4", "AR5", "AR6", "Trunk", "Waist", "H2"],
    "AR4": ["AR2", "AR3", "AR5", "AR6", "right_hand_link", "H2"],
    "AR5": ["AR3", "AR4", "AR6", "right_hand_link", "right_base_link"],
    "AR6": ["AR4", "AR5", "right_hand_link", "right_base_link", "right_Link1", "right_Link11"],
    "right_hand_link": ["AR5", "AR6", "right_base_link", "right_Link1", "right_Link11", "right_Link2", "right_Link22",
        "attached_object_right"],
    "right_base_link": ["AR6", "right_hand_link", "right_Link1", "right_Link11", "right_Link2", "right_Link22",
        "attached_object_right"],
    "right_Link1": ["right_Link11", "right_Link2", "right_Link22", "right_base_link", "right_hand_link",
        "attached_object_right"],
    "right_Link11": ["right_Link1", "right_Link2", "right_Link22", "right_base_link", "right_hand_link",
        "attached_object_right"],
    "right_Link2": ["right_Link1", "right_Link11", "right_Link22", "right_base_link", "right_hand_link",
        "attached_object_right"],
    "right_Link22": ["right_Link1", "right_Link11", "right_Link2", "right_base_link", "right_hand_link",
        "attached_object_right"],
}
# XYZ and radius in metres, fitted to the link-local CAD surfaces. The upper bracket belongs to Hip_Roll.
# Its distal flange and the proximal face of Hip_Yaw approach the torso independently in a deep crouch.
HIP_SPHERES = {
    "Hip_Pitch": [(0.0, -0.005, -0.015, 0.044)],
    "Hip_Roll": [
        (-0.018, 0, -0.012, 0.038), (0.018, 0, -0.012, 0.038),
        (-0.018, -0.019, -0.066, 0.027), (-0.018, 0.019, -0.066, 0.027),
        (0.018, -0.019, -0.066, 0.027), (0.018, 0.019, -0.066, 0.027),
        (-0.033, 0, -0.062, 0.027), (0.032, 0, -0.062, 0.024),
    ],
    "Hip_Yaw": [
        (0, 0, -0.046, 0.051), (0, 0, -0.096, 0.054), (-0.014, 0, -0.140, 0.060),
        (-0.018, 0, -0.016, 0.030), (0.018, 0, -0.016, 0.030),
        (0, -0.022, -0.017, 0.028), (0, 0.022, -0.017, 0.028),
    ],
}

# The shanks, wrists and feet: their CAD surface stood 26-88 mm outside every sphere (2026-11-26). Each is fitted on
# the left link and mirrored to the right, as the hips are, so both sides hold the same spheres.
# The shank is a column like the thigh (Hip_Yaw): SHANK_SPHERES spheres down its length, each at the middle of its
# slice of the mesh and sized to that slice, less FIT_GAP. The top one is left out: the thigh's lowest sphere sits on
# the knee's axis and covers the shank's head at every knee angle (the mesh stays within 9.5 mm over the knee's range
# either way). They replace a knee-to-ankle chain of 4 that did not overlap.
SHANK_SPHERES = 6
# A foot is a slab: FOOT_GRID spheres, across its width by along its length, all of one size, each over the middle of
# its piece of the mesh and resting SOLE_CLEARANCE above the sole, so a planted or landing foot's never meet the
# floor: the sole contact band (5 mm) plus the landed tilt (0.05 rad) over half the sole's length,
# step_validation.validate_step_geometry's two tolerances. The size is the smallest that reaches every piece, less FIT_GAP.
# The slab below the clearance is left to that function's foot boxes.
FOOT_GRID = (2, 4)
SOLE_CLEARANCE = 0.005 + 0.05 * 0.2249 / 2  # m
# A wrist is neither, so its spheres are fitted: each is centred inside the mesh's convex hull and reaches FIT_REACH
# past the mesh surface nearest its centre, so it stays within FIT_REACH of the mesh; spheres are taken greedily, the
# one that takes the most exposed surface samples first, until no sample is further than FIT_GAP outside. Both are
# modelling tolerances; FIT_GAP is the hips' and the waist's 8 mm.
FIT_REACH = 0.015  # m
FIT_GAP = 0.008  # m
FIT_GRID = 0.006  # m: the spacing of the candidate centres
FIT_SAMPLES = 6000  # surface samples per link

HEADER = ("# Generated by builders/robot_model/build_t1.py from the pinned copy of bfm_wm's T1\n"
          "# (builders/robot_model/t1/PROVENANCE.yml). Do not edit.\n")
ROBOT_HEADER = HEADER + (
    "# cuRobo robot config of the real-leg planner model (design 7.2); paths are relative to this folder. The cspace\n"
    "# lists cuRobo's own joint order for these tool frames, because cuRobo adds position_limit_clip "
    "(the soft limits,\n"
    "# call 17) after reordering the cspace and never reorders the clip itself: tool frames that change "
    "that order put\n"
    "# the soft limits on the wrong joints. cuRobo applies velocity_scale twice, so the Ankle_Pitch scale "
    "is the square\n"
    "# root of the cap over the URDF velocity: read velocity limits from cuRobo, not from this file. "
    "max_acceleration,\n"
    "# max_jerk and the base joints' velocity limits are trajopt's internal timing: they shape each path and its "
    "time\n"
    "# profile, and the balance gate only slows a segment, by a uniform time scale, for speed, effort and the ZMP.\n"
    "# cuRobo never reads the cutamp: block.\n")


def _floats(text: str) -> list:
    return [float(x) for x in text.split()]


def _write_wrist_visuals(out: Path) -> None:
    """Keep the vendor wrist and camera, removing the rigid palm and fingers replaced by gripper.urdf."""
    directory = out / "visuals"
    directory.mkdir(exist_ok=True)
    for side, source, sign in (("left", "AL7", 1), ("right", "AR7", -1)):
        mesh = trimesh.load_mesh(ASSETS / "meshes" / f"{source}.STL")
        lower, upper = mesh.bounds[0] - 0.001, mesh.bounds[1] + 0.001
        # The installed palm starts 41 mm outboard of the roll joint. Above the plane of the stock
        # gripper lies the camera, which stays fixed to the wrist. Read that plane from its jaws.
        if sign > 0:
            lower[1] = 0.041
        else:
            upper[1] = -0.041
        jaw_vertices = mesh.vertices[sign * mesh.vertices[:, 1] > 0.11]
        upper[2] = jaw_vertices[:, 2].max() + 0.00005
        gripper_region = trimesh.creation.box(bounds=[lower, upper])
        mount = trimesh.boolean.difference([mesh, gripper_region], engine="manifold")
        mount.export(directory / f"{side}_wrist_mount.stl")


def _build_urdf() -> tuple[ET.Element, dict]:
    """The planner URDF's root, and the body joints' elements by name."""
    root = ET.parse(VENDOR_URDF).getroot()
    for link in root.findall("link"):
        link.set("name", BODY_MAP.get(link.get("name"), link.get("name")))
    for side, _ in SIDES:
        wrist = root.find(f"link[@name='{side}_hand_link']/visual/geometry/mesh")
        wrist.set("filename", f"visuals/{side}_wrist_mount.stl")
    joints = {}
    for joint in root.findall("joint"):
        joint.set("name", JOINT_MAP.get(joint.get("name"), joint.get("name")))
        for tag in ("parent", "child"):
            element = joint.find(tag)
            element.set("link", BODY_MAP.get(element.get("link"), element.get("link")))
        if joint.get("name") in T1_JOINT_NAMES:
            joints[joint.get("name")] = joint
    assert sorted(joints) == sorted(T1_JOINT_NAMES), sorted(set(joints) ^ set(T1_JOINT_NAMES))
    # cuRobo cannot float the file's root (parser_base.py:50), so the base joints hang Trunk from a world link.
    world_joint = ET.Element("joint", name="world_joint", type="fixed")
    ET.SubElement(world_joint, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(world_joint, "parent", link="world")
    ET.SubElement(world_joint, "child", link="Trunk")
    root.insert(0, ET.Element("link", name="world"))
    root.insert(1, world_joint)
    gripper = ET.parse(INPUTS / "gripper.urdf").getroot()  # its links, then its joints, in the order appended
    root.extend(gripper.findall("link"))
    root.extend(gripper.findall("joint"))
    return root, joints


def _check_soles(root: ET.Element) -> None:
    """Assert that each foot's collision box puts its bottom centre at SOLE_OFFSET and its x and y at SOLE_BOX."""
    for side, _ in SIDES:
        (link,) = [e for e in root.findall("link") if e.get("name") == f"{side}_foot_link"]
        (collision,) = link.findall("collision")
        size = np.array(_floats(collision.find("geometry/box").get("size")))
        assert _floats(collision.find("origin").get("rpy")) == [0.0, 0.0, 0.0]
        bottom = np.array(_floats(collision.find("origin").get("xyz"))) - [0.0, 0.0, size[2] / 2]
        assert np.round(bottom, 4).tolist() == list(SOLE_OFFSET), (side, bottom)
        assert np.round(size[:2], 4).tolist() == list(SOLE_BOX), (side, size)


def _link_mesh(root: ET.Element, out: Path, name: str) -> trimesh.Trimesh:
    """Link ``name``'s visual meshes in its own frame."""
    parts = []
    for visual in root.find(f"link[@name='{name}']").findall("visual"):
        file = visual.find("geometry/mesh").get("filename")
        mesh = trimesh.load_mesh(out / file if (out / file).exists() else ASSETS / file)
        origin = visual.find("origin")
        if origin is not None:
            pose = trimesh.transformations.euler_matrix(*_floats(origin.get("rpy", "0 0 0")), "sxyz")
            pose[:3, 3] = _floats(origin.get("xyz", "0 0 0"))
            mesh.apply_transform(pose)
        parts.append(mesh)
    return trimesh.util.concatenate(parts)


def _column_spheres(mesh: trimesh.Trimesh, count: int) -> list:
    """``count`` spheres down ``mesh``'s z, each at the middle of its slice's box and reaching its slice's furthest
    point less FIT_GAP (see SHANK_SPHERES)."""
    points = np.asarray(trimesh.sample.sample_surface(mesh, FIT_SAMPLES, seed=0)[0])
    edges = np.linspace(points[:, 2].max(), points[:, 2].min(), count + 1)
    spheres = []
    for upper, lower in itertools.pairwise(edges):
        part = points[(points[:, 2] <= upper) & (points[:, 2] >= lower)]
        centre = ((part.min(0) + part.max(0)) / 2).round(3)
        radius = math.ceil((np.linalg.norm(part - centre, axis=1).max() - FIT_GAP) * 1e3) / 1e3
        spheres.append({"center": (centre + 0.0).tolist(), "radius": radius})
    return spheres


def _grid_spheres(mesh: trimesh.Trimesh, across: int, along: int, floor: float) -> list:
    """``across`` by ``along`` equal spheres over ``mesh``'s y and x, resting on the plane z = ``floor`` (see
    FOOT_GRID)."""
    points = np.asarray(trimesh.sample.sample_surface(mesh, FIT_SAMPLES, seed=0)[0])
    points = points[points[:, 2] > floor + FIT_GAP]
    pieces = []
    for x0, x1 in itertools.pairwise(np.linspace(points[:, 0].min(), points[:, 0].max(), along + 1)):
        for y0, y1 in itertools.pairwise(np.linspace(points[:, 1].min(), points[:, 1].max(), across + 1)):
            part = points[(points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)]
            pieces.append((part, ((part[:, :2].min(0) + part[:, :2].max(0)) / 2).round(3)))
    lower, upper = 0.0, 1.0  # a sphere on the plane reaches more of its piece as it grows
    while upper - lower > 1e-5:
        radius = (lower + upper) / 2
        reaches = all(np.linalg.norm(part - [*middle, floor + radius], axis=1).max() <= radius + FIT_GAP
                      for part, middle in pieces)
        lower, upper = (lower, radius) if reaches else (radius, upper)
    radius = math.ceil(upper * 1e3) / 1e3
    return [{"center": [*(middle + 0.0).tolist(), round(floor + radius, 4)], "radius": radius} for _, middle in pieces]


def _fit_spheres(mesh: trimesh.Trimesh, kept: list) -> list:
    """The spheres to add to ``kept`` so that no point of ``mesh`` is further than FIT_GAP outside them (see
    FIT_REACH)."""
    points = np.asarray(trimesh.sample.sample_surface(mesh, FIT_SAMPLES, seed=0)[0])
    exposed = np.ones(len(points), dtype=bool)
    for sphere in kept:
        exposed &= np.linalg.norm(points - sphere["center"], axis=1) > sphere["radius"] + FIT_GAP
    lower, upper = mesh.bounds
    grid = np.stack(np.meshgrid(*[np.arange(a, b + FIT_GRID, FIT_GRID) for a, b in zip(lower, upper)],
                                indexing="ij"), -1).reshape(-1, 3)
    grid = grid[mesh.convex_hull.contains(grid)]
    radius = trimesh.proximity.ProximityQuery(mesh).on_surface(grid)[1] + FIT_REACH
    grid, radius = grid.round(4), np.floor(radius * 1e4) / 1e4  # as written to the file
    takes = np.linalg.norm(points[None, exposed] - grid[:, None], axis=-1) <= radius[:, None] + FIT_GAP
    fitted = []
    while takes.any():
        best = int(takes.sum(1).argmax())
        fitted.append({"center": grid[best].tolist(), "radius": float(radius[best])})
        takes &= ~takes[best]
    return fitted


def _build_spheres(root: ET.Element, out: Path) -> dict:
    """Place each hip housing on its own rotating link, and cover the shanks, wrists and feet (SHANK_SPHERES)."""
    spheres = yaml.safe_load(UPPER_BODY_SPHERES.read_text())["collision_spheres"]
    left = {
        "Shank_Left": _column_spheres(_link_mesh(root, out, "Shank_Left"), SHANK_SPHERES)[1:],
        "left_hand_link": _fit_spheres(_link_mesh(root, out, "left_hand_link"), spheres["left_hand_link"]),
        "left_foot_link": _grid_spheres(_link_mesh(root, out, "left_foot_link"), *FOOT_GRID,
                                        SOLE_OFFSET[2] + SOLE_CLEARANCE),
    }
    for _, side in SIDES:
        sign = 1 if side == "Left" else -1
        for link, rows in HIP_SPHERES.items():
            spheres[f"{link}_{side}"] = [{"center": [x, sign * y, z], "radius": radius} for x, y, z, radius in rows]
        for name, fitted in left.items():
            name = name.replace("Left", side).replace("left", side.lower())
            mirrored = [{"center": [x, sign * y + 0.0, z], "radius": s["radius"]} for s in fitted
                        for x, y, z in [s["center"]]]
            spheres[name] = [*(spheres.get(name) or []), *mirrored]
    return spheres


def _home(urdf: Path, default_q: dict) -> tuple[dict, list, float]:
    """Home by joint name: the body at default_q, the base at (x0, y0, z0, 0, 0, 0) with the midpoint of the two
    ankle-pitch axes (the Ankle_Cross origins) over the world origin and both sole bottoms at z = 0. Also the home
    mid-sole [x, y, 0] and half the distance between the sole centres."""
    u = yourdfpy.URDF.load(str(urdf), load_meshes=False, build_scene_graph=True, build_collision_scene_graph=False,
                           load_collision_meshes=False)
    u.update_cfg({j: default_q.get(j, 0.0) for j in u.actuated_joint_names})
    ankles = np.stack([u.get_transform(f"Ankle_Cross_{side}", "Trunk")[:3, 3] for _, side in SIDES])
    feet = [u.get_transform(f"{side}_foot_link", "Trunk") for side, _ in SIDES]
    soles = np.stack([(foot @ [*SOLE_OFFSET, 1.0])[:3] for foot in feet])
    assert abs(soles[0, 2] - soles[1, 2]) < 1e-12, soles  # both soles level
    assert max(np.abs(foot[:3, :3] - np.eye(3)).max() for foot in feet) < 1e-12  # and flat
    x0, y0 = 0.0 - ankles[:, 0].mean(), 0.0 - ankles[:, 1].mean()
    z0 = 0.0 - soles[:, 2].mean()
    mid_sole = soles.mean(axis=0) + [x0, y0, z0]
    assert abs(mid_sole[2]) < 1e-12, mid_sole
    home = dict(zip(BASE_JOINTS, (float(x0), float(y0), float(z0), 0.0, 0.0, 0.0)))
    home.update({j: default_q[j] for j in BODY_JOINTS})
    sole_y = float(np.linalg.norm(soles[0] - soles[1]) / 2)
    return home, [float(mid_sole[0]) + 0.0, float(mid_sole[1]) + 0.0, 0.0], sole_y


def _soft_limits(joint: ET.Element) -> tuple[float, float]:
    """bfm_wm's soft limits of ``joint``: its URDF range's midpoint ± SOFT_LIMIT_FACTOR × half the range."""
    limit = joint.find("limit")
    lower, upper = float(limit.get("lower")), float(limit.get("upper"))
    mid, half = (lower + upper) / 2, (upper - lower) / 2
    return mid - SOFT_LIMIT_FACTOR * half, mid + SOFT_LIMIT_FACTOR * half


def _rotations(axis: list, angle: np.ndarray) -> np.ndarray:
    """``[N, 3, 3]``: rotations by ``angle`` ``[N]`` about the unit ``axis`` (Rodrigues)."""
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def _trunk_on_sole(joints: dict, leg: tuple, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Trunk's position ``[N, 3]`` and rotation ``[N, 3, 3]`` in the frame of the sole at the end of ``leg``'s
    joints, at their angles ``q`` ``[N, len(leg)]``."""
    rot, pos = np.broadcast_to(np.eye(3), (len(q), 3, 3)), np.zeros((len(q), 3))
    for name, angle in zip(leg, q.T):
        origin = joints[name].find("origin")
        roll, pitch, yaw = _floats(origin.get("rpy", "0 0 0"))
        fixed = _rotations([0.0, 0.0, 1.0], np.array([yaw])) @ _rotations([0.0, 1.0, 0.0], np.array([pitch])) @ (
            _rotations([1.0, 0.0, 0.0], np.array([roll])))  # URDF rpy: about the fixed x, then y, then z
        pos = pos + rot @ np.array(_floats(origin.get("xyz")))
        rot = rot @ fixed @ _rotations(_floats(joints[name].find("axis").get("xyz")), angle)
    pos = pos + rot @ np.array(SOLE_OFFSET)
    rot_t = rot.transpose(0, 2, 1)
    return -(rot_t @ pos[..., None])[..., 0], rot_t


def _leg_reach(joints: dict, home: dict, side: str, Side: str) -> dict:
    """``{coordinate: (min, max)}``: the extremes of the Trunk's base coordinates (x, y, z and YXZ's pitch, roll and
    yaw) over the ``side`` leg's soft limits, with its sole on its home pose. x, y and z are refined; the angles are
    the grid's."""
    leg = ("Waist", *(f"{Side}_{joint}" for joint in LEG_CHAIN[1:]))
    chain = [joints[name] for name in leg]
    assert chain[0].find("parent").get("link") == "Trunk" and chain[-1].find("child").get("link") == f"{side}_foot_link"
    assert all(a.find("child").get("link") == b.find("parent").get("link") for a, b in zip(chain, chain[1:]))
    lower, upper = np.array([_soft_limits(joint) for joint in chain]).T
    grid = np.stack(np.meshgrid(*np.linspace(lower, upper, LEG_GRID, axis=1), indexing="ij"), -1).reshape(-1, len(leg))
    trunk, rot = _trunk_on_sole(joints, leg, np.array([[home[name] for name in leg]]))
    assert np.abs(rot[0] - np.eye(3)).max() < 1e-12  # the sole stands flat under the unrotated home base
    sole = np.array([home[f"base_j_{n}"] for n in "xyz"]) - trunk[0]  # the sole's home position in the world

    def reach(q):
        p, r = _trunk_on_sole(joints, leg, np.atleast_2d(q))
        return p + sole, r

    pos, rot = reach(grid)
    extremes = {}
    for k, n in enumerate("xyz"):
        ends = []
        for sign in (-1.0, 1.0):
            starts = grid[np.argsort(-sign * pos[:, k])[:REFINE_STARTS]]
            best = min(minimize(lambda q: -sign * reach(q)[0][0, k], start, method="L-BFGS-B",
                                bounds=list(zip(lower, upper))).fun for start in starts)
            ends.append(-sign * float(best))
        extremes[n] = tuple(ends)
    pitch, yaw = np.arctan2(rot[:, 0, 2], rot[:, 2, 2]), np.arctan2(rot[:, 1, 0], rot[:, 1, 1])
    roll = np.arctan2(-rot[:, 1, 2], np.hypot(rot[:, 0, 2], rot[:, 2, 2]))
    extremes.update({n: (float(a.min()), float(a.max())) for n, a in (("yaw", yaw), ("pitch", pitch), ("roll", roll))})
    return extremes


def _base_limits(reach: list) -> dict:
    """Each base joint's limits, by name, from the legs' reach (``_leg_reach``). Each leg's reach, its sole on its home
    pose, holds every Trunk pose that both planted soles allow, so the overlap of the two never binds before the legs
    do: x, y and z take it, BASE_MARGIN wider.

    One leg alone turns the Trunk every way, so pitch and yaw end at the chart's edges, and roll ROLL_MARGIN short of
    the singularity: a lean onto the Trunk's side, which both planted soles keep it far from."""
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


def _extra_links(mid_sole: list, base_limits: dict) -> dict:
    """The YAML's extra links, every one massless: the base chain, the sole frames, the attach links and stance."""
    identity = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    extra, parent = {}, "world"
    for i, (n, joint_type) in enumerate(BASE):
        link = {"parent_link_name": parent}
        if i == len(BASE) - 1:
            link["child_link_name"] = "Trunk"
        link.update(link_name=f"base_link_{n}", joint_name=f"base_j_{n}", joint_type=joint_type,
                    fixed_transform=list(identity), joint_limits=list(base_limits[n]),
                    joint_velocity_limits=[-BASE_VELOCITY_LIMIT, BASE_VELOCITY_LIMIT], link_mass=0.0)
        extra[f"base_link_{n}"] = link
        parent = f"base_link_{n}"
    for (side, _), sole in zip(SIDES, SOLE_FRAMES):
        extra[sole] = {"parent_link_name": f"{side}_foot_link", "link_name": sole, "joint_name": f"{sole}_joint",
                       "joint_type": "FIXED", "fixed_transform": [*SOLE_OFFSET, 1.0, 0.0, 0.0, 0.0], "link_mass": 0.0}
    for side, _ in SIDES:
        extra[f"attached_object_{side}"] = {
            "parent_link_name": f"{side}_base_link", "link_name": f"attached_object_{side}",
            "joint_name": f"attach_joint_{side}", "joint_type": "FIXED", "fixed_transform": list(identity),
            "link_mass": 0.0}
    extra["stance"] = {"parent_link_name": "world", "link_name": "stance", "joint_name": "stance_joint",
                       "joint_type": "FIXED", "fixed_transform": [*mid_sole, 1.0, 0.0, 0.0, 0.0], "link_mass": 0.0}
    return extra


def _self_collision_ignore() -> dict:
    """Exclude the joints' mating surfaces. Check the independently moving leg housings against the torso."""
    chain = [f"base_link_{n}" for n, _ in BASE] + ["Trunk"]
    ignore = {link: chain[max(i - 1, 0):i] + chain[i + 1:i + 2] for i, link in enumerate(chain[:-1])}
    ignore.update({k: list(v) for k, v in SELF_COLLISION_IGNORE.items()})
    for side, Side in SIDES:
        ignore["Waist"].append(f"Hip_Pitch_{Side}")
        ignore[f"Hip_Pitch_{Side}"] = [f"Hip_Roll_{Side}"]
        ignore[f"Hip_Roll_{Side}"] = [f"Hip_Yaw_{Side}"]
        ignore[f"Hip_Yaw_{Side}"] = [f"Shank_{Side}"]
        ignore[f"Shank_{Side}"] = [f"Hip_Yaw_{Side}", f"Ankle_Cross_{Side}", f"{side}_foot_link"]
        ignore[f"{side}_foot_link"] = [f"Shank_{Side}", f"Ankle_Cross_{Side}"]
    return ignore


def _kinematics(mid_sole: list, base_limits: dict) -> dict:
    """The robot config's kinematics, except its cspace."""
    # The feet come last: cuRobo orders the joints as these links first need them, and the ankles stay at the end.
    legs = [f"{key}_{Side}" for _, Side in SIDES for key in (*HIP_SPHERES, "Shank")]
    legs += [f"{side}_foot_link" for side, _ in SIDES]
    return {
        "asset_root_path": "",  # cuRobo then takes the URDF's folder, this one, which holds meshes/
        "urdf_path": PLANNER_URDF,
        "base_link": "world",
        "tool_frames": list(TOOL_FRAMES),
        "grasp_contact_link_names": list(GRASP_CONTACT_LINK_NAMES),
        "collision_link_names": [*COLLISION_LINK_NAMES, *legs],
        "collision_spheres": SPHERES_YML,
        "collision_sphere_buffer": {},
        "extra_collision_spheres": dict(EXTRA_COLLISION_SPHERES),
        "extra_links": _extra_links(mid_sole, base_limits),
        "lock_joints": {j: 0.0 for j in (*HEAD, *FINGERS)},
        "self_collision_buffer": {},
        "self_collision_ignore": _self_collision_ignore(),
    }


def _curobo_joint_order(kinematics: dict, out: Path) -> list:
    """cuRobo's joint order for ``kinematics``: KinematicsLoader._build_chain's walk from the first tool frame
    (``_build_kinematics_with_lock_joints`` locks joints on that same chain). The loader locks joints only
    on CUDA, so this builds the model with CPU tensors, without lock_joints or cspace, and drops the locked joints. It
    still needs a CUDA device: cuRobo poses each extra link on the default device (``LinkParams.create``)."""
    import torch
    from curobo.kinematics import KinematicsCfg
    from curobo.types import DeviceCfg
    probe = copy.deepcopy(kinematics)
    locked = probe.pop("lock_joints")
    for key in ("urdf_path", "collision_spheres", "asset_root_path"):
        probe[key] = str(out / probe[key])
    cfg = KinematicsCfg.from_robot_yaml_file({"robot_cfg": {"kinematics": probe}},
                                             device_cfg=DeviceCfg(device=torch.device("cpu")))
    return [j for j in cfg.kinematics_config.joint_names if j not in locked]


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data) -> bool:  # write a list used twice (the joint order) out in full both times
        return True


def _dump(data: dict) -> str:
    """YAML in the dict's own key order; PyYAML writes each float as its repr (plus ".0" in an exponent)."""
    return yaml.dump(data, Dumper=_Dumper, sort_keys=False, default_flow_style=None, width=120)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ASSETS, help="output folder (default: the T1's asset folder)")
    out = parser.parse_args(argv).out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    _write_wrist_visuals(out)
    root, joints = _build_urdf()
    _check_soles(root)
    ET.indent(root, space="  ")
    (out / PLANNER_URDF).write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")
    (out / SPHERES_YML).write_text(HEADER + _dump({"collision_spheres": _build_spheres(root, out)}))

    actuators = np.load(ACTUATORS)
    default_q = dict(zip(T1_JOINT_NAMES, actuators["default_q"].astype(np.float64).tolist()))
    home, mid_sole, sole_y = _home(out / PLANNER_URDF, default_q)
    reach = [_leg_reach(joints, home, side, Side) for side, Side in SIDES]
    kinematics = _kinematics(mid_sole, _base_limits(reach))
    # The same leg workspace in each sole frame can be transported to a new step stance.
    sole_base_xy = []
    for limits, lateral_offset in zip(reach, (sole_y, -sole_y)):
        sole_xy = np.array([mid_sole[0], mid_sole[1] + lateral_offset])
        sole_base_xy.append((np.array([limits["x"], limits["y"]]) - sole_xy[:, None]).round(9).tolist())
    (out / "sole_base_reach.json").write_text(
        json.dumps({"sole_base_xy": sole_base_xy, "base_margin": BASE_MARGIN}, indent=2) + "\n"
    )
    order = _curobo_joint_order(kinematics, out)
    assert order[:6] == BASE_JOINTS and sorted(order) == sorted(BASE_JOINTS + BODY_JOINTS), order

    clip = dict.fromkeys(BASE_JOINTS, 0.0)  # the soft limits: midpoint ± SOFT_LIMIT_FACTOR × half-range
    for j in BODY_JOINTS:
        limit = joints[j].find("limit")
        half = (float(limit.get("upper")) - float(limit.get("lower"))) / 2
        clip[j] = half - SOFT_LIMIT_FACTOR * half
    # cuRobo multiplies the velocity limits by velocity_scale twice: in KinematicsLoader._update_joint_limits
    # and again in KinematicsParams.__post_init__ (CSpaceParams.scale_joint_limits). So the scale that caps ankle
    # pitch at v_max is sqrt(v_max / URDF velocity); test_ankle_pitch_speed_cap checks cuRobo's resulting limit,
    # and fails if cuRobo ever applies the scale once (open PR NVlabs/curobo#729).
    v_max = dict(zip(T1_JOINT_NAMES, actuators["v_max"].astype(np.float64).tolist()))
    velocity_scale = {j: math.sqrt(v_max[j] / float(joints[j].find("limit").get("velocity"))) if j in ANKLE_PITCH
                      else 1.0 for j in order}
    kinematics["cspace"] = {
        "joint_names": order,
        "default_joint_position": [home[j] for j in order],
        "cspace_distance_weight": [1.0] * len(order),
        "null_space_weight": [1.0] * len(order),
        "velocity_scale": [velocity_scale[j] for j in order],
        "position_limit_clip": [clip[j] for j in order],
        "max_acceleration": TRAJOPT_MAX_ACCELERATION,
        "max_jerk": TRAJOPT_MAX_JERK,
    }
    config = {
        "robot_cfg": {"kinematics": kinematics},
        "cutamp": {"joint_order": order, "home": [home[j] for j in order], "sole_box": list(SOLE_BOX),
                   "sole_y": sole_y, "home_mid_sole": mid_sole},
    }
    (out / ROBOT_YML).write_text(ROBOT_HEADER + _dump(config))


if __name__ == "__main__":
    main()
