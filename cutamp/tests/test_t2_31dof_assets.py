"""The pinned copy of Booster's T2 (the robot bfm_wm trains on) and the collision model derived from it:
``robots/assets/t2_31dof``. The meshes stay in a booster_assets checkout, so the tests that need them skip without
one."""

import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml
import yourdfpy
from scipy.optimize import NonlinearConstraint, minimize
from scipy.spatial.transform import Rotation

from cutamp.stepping.stance import UNIT_M
from cutamp.tests.conftest import needs_cuda

T2 = Path(__file__).resolve().parents[1] / "robots" / "assets" / "t2_31dof"
BOOSTER = Path(os.environ.get("BOOSTER_ASSETS", "~/booster_assets")).expanduser()
needs_booster = pytest.mark.skipif(not (BOOSTER / "robots" / "T2").is_dir(), reason="needs booster_assets")
SPHERE_COUNT = 133  # the layout the user approved on 2026-11-29: 81 on the body, 26 on each hand
needs_meshes = pytest.mark.skipif(not (BOOSTER / "robots/T2/T2_31dof_Revo2Hand/meshes").is_dir(),
                                  reason="needs booster_assets' T2 meshes")
# Booster's "prepare" pose, the planner's home: booster_deploy 7bb1462, booster_deploy/robots/t2.py lines 109-116.
PREPARE = {"left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": -1.3, "left_elbow_yaw_joint": -0.5,
           "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": 1.3, "right_elbow_yaw_joint": 0.5,
           "left_knee_pitch_joint": 0.23, "left_ankle_pitch_joint": -0.18,
           "right_knee_pitch_joint": 0.23, "right_ankle_pitch_joint": -0.18}
DEPLOY = Path("~/booster_deploy/booster_deploy/robots/t2.py").expanduser()
BFM_WM = Path("/home/yoonwoo/bfm_wm")
WXYZ_TO_XYZW = [1, 2, 3, 0]
# bfm_wm 19f7588 robot/t2.py lines 26-37, copied: the T2's 31 body joints in bfm_wm's order.
T2_JOINT_NAMES = [
    "aa_head_yaw_joint", "head_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_pitch_joint", "left_elbow_yaw_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_pitch_joint", "right_elbow_yaw_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint", "right_wrist_roll_joint",
    "waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_pitch_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_pitch_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
]


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _provenance() -> dict:
    return yaml.safe_load((T2 / "PROVENANCE.yml").read_text())


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, T2 / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_module():
    """``build_planner_model.py``, the generator."""
    return _module("build_planner_model")


def _body_joints() -> list:
    """The T2's 31 body joints (the fingers' are not among them)."""
    return list(T2_JOINT_NAMES)


def _robot_yaml() -> dict:
    return yaml.safe_load((T2 / "t2_31dof.yml").read_text())


# bfm_wm 19f7588 robot/t2.py lines 54-69, copied: Booster's T2 motors (effort [N m], top speed [rpm]), the
# linkage-driven waist and ankles as ratios of a B6025 (effort then speed, each pitch then roll), and each joint's
# motor (side and "_joint" dropped).
MOTORS = {"B4522": (22.0, 177), "B6030": (74.0, 224), "B6025": (60.0, 227), "B7629": (135.0, 200)}
PARALLEL = {"waist": ((2.3, 2.4), (0.5, 0.4)), "ankle": ((2.2, 1.2), (0.7, 1.0))}
JOINT_MOTOR = {
    "aa_head_yaw": "B4522", "head_pitch": "B4522",
    "shoulder_pitch": "B6030", "shoulder_roll": "B6025", "elbow_pitch": "B6025", "elbow_yaw": "B6025",
    "wrist_pitch": "B4522", "wrist_yaw": "B4522", "wrist_roll": "B4522",
    "waist_pitch": ("waist", 0), "waist_roll": ("waist", 1), "waist_yaw": "B7629",
    "hip_pitch": "B7629", "hip_roll": "B7629", "hip_yaw": "B7629", "knee_pitch": "B7629",
    "ankle_pitch": ("ankle", 0), "ankle_roll": ("ankle", 1),
}


def _motor(joint: str) -> tuple[float, float]:
    """A body joint's effort [N m] and top speed [rad/s] by bfm_wm's motor table."""
    motor = JOINT_MOTOR[joint.removeprefix("left_").removeprefix("right_").removesuffix("_joint")]
    rpm = 2 * math.pi / 60
    if isinstance(motor, str):
        effort, speed = MOTORS[motor]
        return effort, speed * rpm
    (efforts, speeds), i = PARALLEL[motor[0]], motor[1]
    return efforts[i] * MOTORS["B6025"][0], speeds[i] * MOTORS["B6025"][1] * rpm


def _tools_module():
    """``sphere_tools.py``: the meshes, the coverage measures and the fitting commands."""
    return _module("sphere_tools")


def _kin(lock_joints=None, tool_frames=None):
    """A cuRobo Kinematics straight from ``t2_31dof.yml``, with the mass centre on, its paths resolved against its
    folder; ``lock_joints`` replaces the file's locked joint values and ``tool_frames`` its tool frames."""
    from curobo.kinematics import Kinematics, KinematicsCfg
    from curobo.types import DeviceCfg
    cfg = yaml.safe_load((T2 / "t2_31dof.yml").read_text())
    kinematics = cfg["robot_cfg"]["kinematics"]
    for key in ("urdf_path", "collision_spheres", "asset_root_path"):
        kinematics[key] = str(T2 / kinematics[key])
    if lock_joints is not None:
        kinematics["lock_joints"] = lock_joints
    return Kinematics(KinematicsCfg.from_robot_yaml_file(cfg, tool_frames=tool_frames, device_cfg=DeviceCfg()),
                      compute_com=True)


def _link_spheres_in_trunk(kin, q, link) -> np.ndarray:
    """``[n, 4]``: where cuRobo puts ``link``'s spheres at the conf ``q``, in the trunk's frame (the model's root)."""
    from curobo.types import JointState
    spheres = kin.compute_kinematics(JointState.from_position(q.view(1, 1, -1))).robot_spheres.reshape(-1, 4)
    return spheres[kin.kinematics_config.get_sphere_index_from_link_name(link)].cpu().numpy()


def _q(kin, pose: dict):
    """The conf with the joints of ``pose`` (by name) at its angles and the rest at 0, in ``kin``'s joint order."""
    import torch
    return torch.tensor([pose.get(j, 0.0) for j in kin.joint_names], device=kin.device_cfg.device, dtype=torch.float32)


def _self_collision(kin, q) -> float:
    """cuRobo's self-collision cost at ``q``, as cuTAMP's cost function builds it (test_t1_real_legs_model.py)."""
    from curobo._src.cost.cost_self_collision import SelfCollisionCost
    from curobo._src.cost.cost_self_collision_cfg import SelfCollisionCostCfg
    from curobo.types import JointState
    cost = SelfCollisionCost(SelfCollisionCostCfg(weight=kin.device_cfg.to_device([1.0]), device_cfg=kin.device_cfg,
                                                  self_collision_kin_config=kin.get_self_collision_config()))
    spheres = kin.compute_kinematics(JointState.from_position(q.view(1, 1, -1))).robot_spheres
    cost.setup_batch_tensors(1, 1)
    return float(cost.forward(spheres).sum())


def _canon(element):
    """An XML element as nested tuples (tag, attributes, text, children), whitespace aside."""
    return element.tag, sorted(element.attrib.items()), (element.text or "").strip(), [_canon(c) for c in element]


def test_copy_matches_provenance():
    prov = _provenance()
    assert prov["booster_assets"] == "12a97516f57469078707afb587a5f84c1cb110d1"
    for rel, entry in prov["copied"].items():
        assert _sha1(T2 / rel) == entry["sha1"], rel
    assert prov["copied"]["urdf/T2_31dof_Revo2Hand.urdf"]["sha1"].startswith("6ed37d3f")
    assert prov["copied"]["LICENSE"]["sha1"].startswith("60abd1a7")
    referenced = {m.get("filename") for m in ET.parse(T2 / "urdf/T2_31dof_Revo2Hand.urdf").getroot().iter("mesh")}
    assert len(referenced) == 73 and set(prov["not_copied"]) == referenced
    assert not list(T2.rglob("*.STL")) and not list(T2.rglob("*.stl"))  # the meshes stay out of the repo


@needs_booster
def test_provenance_matches_booster_assets():
    prov = _provenance()
    for section in ("copied", "not_copied"):
        for rel, entry in prov[section].items():
            assert _sha1(BOOSTER / entry["path"]) == entry["sha1"], rel
    sole = prov["sources"]["sole_box"]  # the MJCF the sole numbers were read from
    assert sole["from"] == f"booster_assets {prov['booster_assets']}" and _sha1(BOOSTER / sole["path"]) == sole["sha1"]


def test_planner_urdf_is_the_vendor_file_with_bfm_wm_ankles():
    build = _build_module()
    vendor, planner = ET.parse(build.VENDOR_URDF).getroot(), ET.parse(T2 / build.PLANNER_URDF).getroot()
    world, joint = planner[0], planner[1]  # cuRobo cannot float a file's root, so the trunk hangs from a world link
    assert (world.tag, world.attrib, len(world)) == ("link", {"name": "world"}, 0)
    assert (joint.get("name"), joint.get("type")) == ("world_joint", "fixed")
    assert (joint.find("parent").get("link"), joint.find("child").get("link")) == ("world", "trunk")
    assert joint.find("origin").attrib == {"xyz": "0 0 0", "rpy": "0 0 0"}
    planner.remove(world)
    planner.remove(joint)
    root = build.build_urdf()
    for side, frame in zip(build.SIDES, build.GRASP_FRAMES):   # each grasp frame: a massless link fixed to its palm
        (link,) = [e for e in planner.findall("link") if e.get("name") == frame]
        (fixed,) = [e for e in planner.findall("joint") if e.get("name") == f"{side}_grasp_joint"]
        assert (link.attrib, len(link)) == ({"name": frame}, 0)  # no inertial, visual or collision
        assert fixed.get("type") == "fixed" and fixed.find("child").get("link") == frame
        assert fixed.find("parent").get("link") == f"{side}_base_link"
        origin = fixed.find("origin")
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in origin.get("rpy").split()]).as_matrix()
        pose[:3, 3] = [float(v) for v in origin.get("xyz").split()]
        np.testing.assert_allclose(pose, build.grasp_frame(root, side), atol=1e-12)
        planner.remove(link)
        planner.remove(fixed)
    for side in build.SIDES:
        limit = planner.find(f"joint[@name='{side}_ankle_pitch_joint']/limit")
        assert (float(limit.get("lower")), float(limit.get("upper"))) == (-0.645771823, 0.331612558)
        vendor_limit = vendor.find(f"joint[@name='{side}_ankle_pitch_joint']/limit")
        vendor_limit.set("lower", limit.get("lower"))
        vendor_limit.set("upper", limit.get("upper"))
    assert _canon(vendor) == _canon(planner)  # nothing else differs


def _ry(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def test_mirror_correction_is_identity_except_two_fingers():
    build = _build_module()
    fix = build.mirror_correction(build.build_urdf())
    turned = {"right_middle_distal_link", "right_ring_distal_link"}
    for link in (f"right_{n}" for n in (*build.ARM, *build.HAND, *build.LEG, build.FOOT)):
        want = _ry(0.12654) if link in turned else np.eye(3)
        assert np.abs(fix[link] - want).max() < 1e-6, link   # 1e-6: the URDF's rpy are decimals


def test_mirror_spheres():
    build = _build_module()
    root = build.build_urdf()
    s = {"center": [0.01, 0.002, 0.02], "radius": 0.008}
    out = build.mirror_spheres({"trunk": [{"center": [0.05, 0.03, 0.1], "radius": 0.04},
                                          {"center": [0.05, -0.03, 0.1], "radius": 0.04},
                                          {"center": [0.0, 0.0, 0.2], "radius": 0.1}],
                                "left_index_distal_link": [s], "left_middle_distal_link": [s]}, root)
    assert list(out) == build.LINKS
    assert [k for k, v in out.items() if v] == ["trunk", "left_index_distal_link", "left_middle_distal_link",
                                                "right_index_distal_link", "right_middle_distal_link"]
    assert out["right_index_distal_link"] == [{"center": [0.01, -0.002, 0.02], "radius": 0.008}]
    np.testing.assert_allclose(out["right_middle_distal_link"][0]["center"],
                               _ry(0.12654) @ [0.01, -0.002, 0.02], atol=5e-7)


@pytest.mark.parametrize("source,word", [
    ({"trunk": [{"center": [0.05, 0.03, 0.1], "radius": 0.04}]}, "symmetric"),          # no partner at y = -0.03
    ({"right_index_distal_link": [{"center": [0, 0, 0], "radius": 0.01}]}, "right_index_distal_link"),
    ({"left_no_such_link": [{"center": [0, 0, 0], "radius": 0.01}]}, "left_no_such_link"),
    ({"trunk": [{"center": [0, 0, 0], "radius": 0.0}]}, "trunk"),
    ({"trunk": [{"center": [0, 0], "radius": 0.01}]}, "trunk"),
    ({"trunk": [[0, 0, 0, 0.01]]}, "trunk"),                                             # a row that is not a mapping
    ({"trunk": {"center": [0, 0, 0], "radius": 0.01}}, "trunk"),                         # a link that is not a list
    ({"trunk": [{"center": [0, 0, 0], "radius": float("inf")}]}, "trunk"),
    ({"left_knee_pitch_link": [{"center": [0, 0, float("nan")], "radius": 0.01}]}, "left_knee_pitch_link"),
    ({"trunk": [{"center": [0, 0, 0], "radius": True}]}, "trunk"),                       # true is not a radius
])
def test_bad_sphere_sources_are_named(source, word):
    build = _build_module()
    with pytest.raises(ValueError, match=word):
        build.mirror_spheres(source, build.build_urdf())


def test_skip_list_reasons():
    build = _build_module()
    root = build.build_urdf()
    one = [{"center": [0.0, 0.0, 0.0], "radius": 0.01}]
    left = ["shoulder_roll_link", "elbow_pitch_link", "base_link", "index_proximal_link", "index_distal_link",
            "thumb_distal_link"]
    spheres = build.mirror_spheres({"trunk": one, **{f"left_{n}": one for n in left}}, root)
    extra = [{"a": "trunk", "b": "left_elbow_pitch_link", "why": "test reason"}]
    skip = build.skip_list(root, spheres, extra)

    def pair(a, b):
        return tuple(sorted((a, b)))

    assert skip[pair("trunk", "left_shoulder_roll_link")] == "joint"   # nearest sphere-holding links on the tree
    assert skip[pair("left_shoulder_roll_link", "left_elbow_pitch_link")] == "joint"
    assert skip[pair("left_index_distal_link", "left_thumb_distal_link")] == "hand"
    assert skip[pair("attached_object_left", "left_index_distal_link")] == "held"
    assert skip[pair("trunk", "left_elbow_pitch_link")] == skip[pair("trunk", "right_elbow_pitch_link")] == "test reason"
    assert pair("left_base_link", "right_base_link") not in skip
    assert pair("left_index_distal_link", "attached_object_right") not in skip
    assert pair("trunk", "left_base_link") not in skip


@pytest.mark.parametrize("extra", [[{"a": "trunk", "b": "left_elbow_pitch_link"}],                       # no why
                                   [{"a": "trunk", "b": "left_wrist_yaw_link", "why": "x"}]])            # no spheres
def test_bad_skip_entries_raise(extra):
    build = _build_module()
    root = build.build_urdf()
    one = [{"center": [0.0, 0.0, 0.0], "radius": 0.01}]
    spheres = build.mirror_spheres({"trunk": one, "left_elbow_pitch_link": one}, root)
    with pytest.raises(ValueError):
        build.skip_list(root, spheres, extra)


def test_planner_model_regenerates_byte_identical_without_a_gpu(tmp_path):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    code = ("import importlib.util as u, sys\n"
            "spec = u.spec_from_file_location('build_planner_model', sys.argv[1])\n"
            "build = u.module_from_spec(spec)\n"
            "spec.loader.exec_module(build)\n"
            "build.main(['--out', sys.argv[2]])\n"
            "loaded = sorted({'torch', 'curobo'} & set(sys.modules))\n"
            "assert not loaded, loaded  # the sphere editor's save runs this: no GPU library\n")
    run = subprocess.run([sys.executable, "-B", "-c", code, str(T2 / "build_planner_model.py"), str(tmp_path)],
                         capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    for name in ("t2_planner.urdf", "t2_31dof_spheres.yml", "t2_31dof.yml", "sole_base_reach.json"):
        data = (tmp_path / name).read_bytes()
        assert data == (T2 / name).read_bytes(), name
        assert str(tmp_path).encode() not in data and b"/home/" not in data, name


def test_robot_file_lists():
    build = _build_module()
    cfg = _robot_yaml()
    kin = cfg["robot_cfg"]["kinematics"]
    spheres = yaml.safe_load((T2 / "t2_31dof_spheres.yml").read_text())["collision_spheres"]
    assert kin["base_link"] == "world"
    assert kin["tool_frames"] == build.TOOL_FRAMES == ["left_grasp_link", "right_grasp_link", "left_sole_link",
                                                       "right_sole_link", "stance"]
    assert kin["lock_joints"] == build.LOCK_JOINTS and len(build.LOCK_JOINTS) == 14
    assert kin["extra_collision_spheres"] == {"attached_object_left": 6, "attached_object_right": 6}
    assert kin["collision_sphere_buffer"] == {} and kin["self_collision_buffer"] == {}
    held = ["attached_object_left", "attached_object_right"]
    assert [n for n in kin["collision_link_names"] if n not in held] == list(spheres) == [*build.LINKS, *build.MASS_ONLY]
    assert all(spheres[n] == [] for n in build.MASS_ONLY) and len(build.MASS_ONLY) == 11
    bodies = [n for n in kin["collision_link_names"] if n not in build.MASS_ONLY]
    assert bodies[-2:] == ["left_ankle_roll_link", "right_ankle_roll_link"]  # feet last of the sphere-holding links
    extra = kin["extra_links"]
    assert list(extra) == [*(f"base_link_{n}" for n, _ in build.BASE), *build.SOLE_FRAMES, *held, "stance"]
    assert all(link["link_mass"] == 0.0 for link in extra.values())
    base = [extra[f"base_link_{n}"] for n, _ in build.BASE]
    assert [link["joint_name"] for link in base] == build.BASE_JOINTS
    assert [link["joint_type"] for link in base] == ["X_PRISM", "Y_PRISM", "Z_PRISM", "Y_ROT", "X_ROT", "Z_ROT"]
    assert [link["parent_link_name"] for link in base] == ["world", *(f"base_link_{n}" for n, _ in build.BASE[:-1])]
    assert base[-1]["child_link_name"] == "trunk" and all("child_link_name" not in link for link in base[:-1])
    assert all(link["joint_velocity_limits"] == [-2.0, 2.0] for link in base)   # cuRobo's pacing, not a robot limit
    for side, frame in zip(build.SIDES, build.SOLE_FRAMES):
        assert extra[frame]["parent_link_name"] == f"{side}_ankle_roll_link" and extra[frame]["joint_type"] == "FIXED"
        assert extra[frame]["fixed_transform"] == [0.042485, 0.0, -0.032506, 1.0, 0.0, 0.0, 0.0]
    for frame, obj in zip(build.GRASP_FRAMES, held):   # each held object rides its grasp frame (a URDF link)
        assert extra[obj]["parent_link_name"] == frame and extra[obj]["joint_type"] == "FIXED"
        assert extra[obj]["fixed_transform"] == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    block = cfg["cutamp"]
    assert block["tool_frames"] == {"left": "left_grasp_link", "right": "right_grasp_link"}
    assert block["finger_joints"] == {s: [f"{s}_{j}_joint" for j in build.FINGER_JOINTS] for s in build.SIDES}
    assert block["fingers_open"] == list(build.OPEN_CLAMP) and block["fingers_closed"] == list(build.CLOSED_CLAMP)
    assert extra["stance"]["parent_link_name"] == "world"
    assert extra["stance"]["fixed_transform"] == [*cfg["cutamp"]["home_mid_sole"], 1.0, 0.0, 0.0, 0.0]
    cspace = kin["cspace"]
    assert cspace["max_acceleration"] == 15.0 and cspace["max_jerk"] == 100.0             # T1's pacing, as is
    assert cspace["velocity_scale"] == cspace["cspace_distance_weight"] == cspace["null_space_weight"] == [1.0] * 35
    assert cfg["cutamp"]["sole_box"] == [0.21582, 0.081772] and abs(cfg["cutamp"]["sole_y"] - 0.099997) < 1e-6
    assert kin["collision_link_names"].index("attached_object_left") == kin["collision_link_names"].index(
        "right_pinky_distal_link") + 1                                                            # after the hands


def test_finger_locks_are_the_open_clamp():
    build = _build_module()
    assert build.OPEN_CLAMP == (1.57, 0.0, 0.35, 0.35, 0.35, 0.35)
    assert build.CLOSED_CLAMP == (1.57, 0.72, 0.81, 0.81, 0.81, 0.81)
    lock = _robot_yaml()["robot_cfg"]["kinematics"]["lock_joints"]
    assert lock == build.LOCK_JOINTS and len(lock) == 14 and lock["aa_head_yaw_joint"] == lock["head_pitch_joint"] == 0.0
    for side in build.SIDES:
        assert [lock[f"{side}_{j}_joint"] for j in build.FINGER_JOINTS] == list(build.OPEN_CLAMP)


def test_grasp_frame_is_the_clamps():
    build = _build_module()
    root = build.build_urdf()
    pads = build.pad_points(root, "left", build.OPEN_CLAMP)
    thumb, fingers = pads[0], pads[1:].mean(0)
    assert abs(np.linalg.norm(fingers - thumb) - 0.0807) < 1e-4                    # thumb pad to finger pads, 80.7 mm
    closed = build.pad_points(root, "left", build.CLOSED_CLAMP)
    assert np.linalg.norm(closed[1:].mean(0) - closed[0]) < 0.006  # the pads meet (4.3 mm between origins)
    tool = build.grasp_frame(root, "left")
    approach, closing = tool[:3, 0], tool[:3, 1]
    np.testing.assert_allclose(closing, (fingers - thumb) / np.linalg.norm(fingers - thumb), atol=1e-12)
    assert abs(np.degrees(np.arccos(approach[0])) - 30.8) < 0.1                    # tilt from the palm's +x
    assert abs(approach @ closing) < 1e-12 and abs(np.cross(closing, [1.0, 0, 0]) @ approach) < 1e-12
    np.testing.assert_allclose(tool[:3, 2], np.cross(approach, closing), atol=1e-12)
    np.testing.assert_allclose(tool[:3, 3], (thumb + fingers) / 2 - build.GRASP_ORIGIN_DEPTH * approach, atol=1e-12)
    u = yourdfpy.URDF.load(str(T2 / "t2_planner.urdf"), load_meshes=False, build_scene_graph=True)
    for side in build.SIDES:                                                       # the test's own yourdfpy FK agrees
        drive = dict(zip((f"{side}_{j}_joint" for j in build.FINGER_JOINTS), build.OPEN_CLAMP))
        u.update_cfg({j: drive.get(j, 0.0) for j in u.actuated_joint_names})       # yourdfpy applies the mimic tags
        want = [u.get_transform(f"{side}_{f}_touch_link", f"{side}_base_link")[:3, 3] for f in build.FINGERS]
        np.testing.assert_allclose(build.pad_points(root, side, build.OPEN_CLAMP), want, atol=1e-9)


def test_right_grasp_frame_is_the_lefts_mirror():
    build = _build_module()
    root = build.build_urdf()
    left, right = build.grasp_frame(root, "left"), build.grasp_frame(root, "right")
    assert abs(np.linalg.det(right[:3, :3]) - 1.0) < 1e-12                         # a rotation, not a reflection
    M = build.mirror_correction(root)["right_base_link"] @ np.diag([1.0, -1.0, 1.0])
    np.testing.assert_allclose(right[:3, 0], M @ left[:3, 0], atol=1e-12)          # approach: out of the right palm
    np.testing.assert_allclose(right[:3, 1], M @ left[:3, 1], atol=1e-12)          # closing: thumb to fingers
    np.testing.assert_allclose(right[:3, 2], -(M @ left[:3, 2]), atol=1e-12)       # across: the one axis reversed
    np.testing.assert_allclose(right[:3, 3], M @ left[:3, 3], atol=1e-12)
    assert right[0, 0] > 0.8
    in_tool = {}                                                                   # each hand's pads in its tool frame
    for side in build.SIDES:
        tool = build.grasp_frame(root, side)
        in_tool[side] = (build.pad_points(root, side, build.OPEN_CLAMP) - tool[:3, 3]) @ tool[:3, :3]
    # the right hand's own pads sit where the left's do, the across axis turned back (Booster's hands differ by ~1 mm)
    tol = 0.002
    assert np.abs(in_tool["right"] * [1.0, 1.0, -1.0] - in_tool["left"]).max() < tol
    # +y closes on the right hand too. The left's thumb-to-fingers line is its +y (grasp_frame); the match above moves
    # each coordinate of the right's by under 2 tol, so the right's lies within this cosine of +y.
    line = {side: pads[1:].mean(0) - pads[0] for side, pads in in_tool.items()}
    along = np.linalg.norm(line["left"]) - 2 * tol
    assert line["right"][1] / np.linalg.norm(line["right"]) > along / np.hypot(along, 2 * tol * np.sqrt(2))


@needs_meshes
def test_grasp_origin_is_where_the_approach_leaves_the_palm():
    """GRASP_ORIGIN_DEPTH is pinned in the generator, which reads no meshes: measured again here on the palm's."""
    build, tools = _build_module(), _tools_module()
    root = build.build_urdf()
    pads = build.pad_points(root, "left", build.OPEN_CLAMP)
    middle = (pads[0] + pads[1:].mean(0)) / 2                                      # the middle of the open gap
    approach = build.grasp_frame(root, "left")[:3, 0]
    hits, _, _ = tools.link_mesh("left_base_link").ray.intersects_location([middle], [-approach])
    assert len(hits)
    assert abs(np.linalg.norm(hits - middle, axis=1).min() - build.GRASP_ORIGIN_DEPTH) < 5e-5


def test_pad_sweeps_run_from_the_open_clamp_to_the_closed():
    build, fewer = _build_module(), _build_module()
    fewer.PAD_SWEEP_SAMPLES -= 1
    root = build.build_urdf()

    def widest_step(sweeps):
        return np.linalg.norm(np.diff(sweeps, axis=1), axis=-1).max()

    for side in build.SIDES:
        sweeps = np.array(_robot_yaml()["cutamp"]["pad_sweeps"][side])
        assert sweeps.shape == (5, build.PAD_SWEEP_SAMPLES, 3)
        np.testing.assert_allclose(sweeps, build.pad_sweeps(root, side), atol=1e-6)
        tool = build.grasp_frame(root, side)
        # each sample: the pads' origins in the tool frame at an even step of the clamp, the first at OPEN_CLAMP and
        # the last at CLOSED_CLAMP (np.linspace puts both ends exactly)
        for k, shape in enumerate(np.linspace(build.OPEN_CLAMP, build.CLOSED_CLAMP, build.PAD_SWEEP_SAMPLES)):
            want = (build.pad_points(root, side, tuple(shape)) - tool[:3, 3]) @ tool[:3, :3]
            np.testing.assert_allclose(sweeps[:, k], want, atol=1e-6)
        assert widest_step(sweeps) <= UNIT_M                              # no gap wider than the tolerance
        assert widest_step(fewer.pad_sweeps(root, side)) > UNIT_M         # with the fewest samples that keep to it


@needs_cuda
def test_tool_frames_are_the_grasp_frames():
    from curobo.types import JointState
    build, block = _build_module(), _robot_yaml()["cutamp"]
    root, home = build.build_urdf(), dict(zip(block["joint_order"], block["home"]))
    kin = _kin(tool_frames=[*build.GRASP_FRAMES, "left_base_link", "right_base_link"])
    poses = kin.compute_kinematics(JointState.from_position(_q(kin, home).view(1, 1, -1))).tool_poses
    position = poses.position[0, 0].double().cpu().numpy()
    quaternion = poses.quaternion[0, 0].double().cpu().numpy()
    frames = list(kin.tool_frames)

    def pose(frame):
        i, out = frames.index(frame), np.eye(4)
        out[:3, :3], out[:3, 3] = Rotation.from_quat(quaternion[i][WXYZ_TO_XYZW]).as_matrix(), position[i]
        return out

    for side, frame in zip(build.SIDES, build.GRASP_FRAMES):
        np.testing.assert_allclose(pose(frame), pose(f"{side}_base_link") @ build.grasp_frame(root, side), atol=1e-5)
    planner = _kin()
    assert _self_collision(planner, _q(planner, home)) == 0.0                     # home clears itself, the clamp locked


def test_gap_counts_a_neighbour_only_when_it_covers_at_every_angle():
    tools = _tools_module()
    p = np.array([[0.0, 0.0, 0.03]])
    own = np.array([[0.0, 0.0, 0.0, 0.01]])                       # reaches z = 0.01: the point is 20 mm out
    assert abs(tools.gap(p, own, []) - 0.02) < 1e-12
    always = np.array([[[0.0, 0.0, 0.03, 0.005]], [[0.0, 0.0, 0.031, 0.005]]])   # covers at both angles
    assert tools.gap(p, own, [always]) == 0.0
    sometimes = np.array([[[0.0, 0.0, 0.03, 0.005]], [[0.0, 0.0, 0.05, 0.005]]])  # 15 mm out at the second angle
    assert abs(tools.gap(p, own, [sometimes]) - 0.015) < 1e-12


def test_overhang_is_measured_from_the_surface_under_the_sphere():
    tools = _tools_module()
    top = np.array([[x, y, 0.01] for x in (-0.02, 0.0, 0.02) for y in (-0.02, 0.0, 0.02)])
    sphere = np.array([[0.0, 0.0, 0.005, 0.008]])                 # reaches z = 0.013 over a face at z = 0.010
    assert abs(tools.overhang(top, np.array([0.0, 0.0, 1.0]), sphere) - 0.003) < 1e-12


def test_constants():
    tools = _tools_module()
    assert abs(tools.SOLE_CLEARANCE - 0.0103955) < 1e-9 and tools.PAD_LIMIT == 0.0025
    assert tools.DEFAULT_POSE["left_knee_pitch_joint"] == 0.4 and tools.DEFAULT_POSE["right_shoulder_roll_joint"] == 1.3
    assert len(tools.DEFAULT_POSE) == 12


@needs_meshes
def test_a_changed_mesh_is_refused(tmp_path, monkeypatch):
    tools = _tools_module()
    (tmp_path / "meshes").mkdir()
    for f in (tools.MESHES / "meshes").iterdir():
        os.symlink(f, tmp_path / "meshes" / f.name)
    (tmp_path / "meshes" / "trunk.STL").unlink()
    (tmp_path / "meshes" / "trunk.STL").write_bytes((tools.MESHES / "meshes" / "trunk.STL").read_bytes() + b"\0")
    monkeypatch.setattr(tools, "MESHES", tmp_path)
    with pytest.raises(RuntimeError, match="trunk.STL"):
        tools.link_mesh("trunk")


def test_missing_meshes_are_named(tmp_path, monkeypatch):
    tools = _tools_module()
    monkeypatch.setattr(tools, "MESHES", tmp_path / "absent")
    with pytest.raises(RuntimeError, match="booster_assets"):
        tools.link_mesh("trunk")


@needs_meshes
def test_the_mirror_puts_left_spheres_on_the_right_meshes():
    """A left link's surface, mirrored as its spheres are, lies on the right link's surface: the hand's CAD is the
    same on both sides, the two turned fingertip segments included."""
    build, tools = _build_module(), _tools_module()
    fix = build.mirror_correction(build.build_urdf())
    for name in build.HAND[1:]:                                    # palm and finger links
        left, right = tools.link_mesh(f"left_{name}"), tools.link_mesh(f"right_{name}")
        points = np.asarray(trimesh.sample.sample_surface(left, 2000, seed=0)[0]) * [1, -1, 1] @ fix[f"right_{name}"].T
        distance = trimesh.proximity.ProximityQuery(right).on_surface(points)[1]
        assert np.percentile(distance, 95) < 0.001, (name, distance.max())


@needs_cuda
def test_curobo_loads_and_the_body_clears_itself():
    tools = _tools_module()
    kin = _kin()
    spheres = yaml.safe_load((T2 / "t2_31dof_spheres.yml").read_text())["collision_spheres"]
    assert spheres["trunk"] and spheres["left_knee_pitch_link"] and spheres["right_knee_pitch_link"]
    for pose in ({}, tools.DEFAULT_POSE):
        assert _self_collision(kin, _q(kin, pose)) == 0.0, pose


def test_foot_spheres_keep_the_sole_clearance():
    tools = _tools_module()
    spheres = yaml.safe_load((T2 / "t2_31dof_spheres.yml").read_text())["collision_spheres"]
    for side in ("left", "right"):
        foot = spheres[f"{side}_ankle_roll_link"]
        assert len({s["radius"] for s in foot}) == 1                       # equal spheres
        assert min(s["center"][2] - s["radius"] for s in foot) >= tools.SOLE_Z + tools.SOLE_CLEARANCE - 1e-6


def test_skip_reasons_cover_every_skipped_pair():
    cfg = yaml.safe_load((T2 / "t2_31dof.yml").read_text())
    ignore = cfg["robot_cfg"]["kinematics"]["self_collision_ignore"]
    pairs = {"|".join(sorted((a, b))) for a, others in ignore.items() for b in others}
    assert pairs == set(cfg["cutamp"]["skip_reasons"])


@needs_meshes
def test_bulge_is_how_far_a_sphere_passes_the_outer_shell():
    tools = _tools_module()
    assert tools.bulge("trunk", np.array([[0.06, 0.0, 0.08, 0.02]])) == 0.0   # deep inside the trunk
    out = tools.bulge("trunk", np.array([[0.06, 0.0, 0.08, 0.2]]))            # 200 mm in a trunk 160 mm deep
    assert 0.10 < out < 0.14, out


EDITOR_FIXTURE = """\
collision_spheres:
  trunk:  # hand: a middle sphere and two pairs
  - {center: [0.04, 0.0, 0.18], radius: 0.07}
  - {center: [0.076, 0.048, 0.002], radius: 0.07}
  - {center: [0.076, -0.048, 0.002], radius: 0.07}
  - {center: [0.028, 0.06, 0.098], radius: 0.05}
  - {center: [0.028, -0.06, 0.098], radius: 0.05}
  left_knee_pitch_link:  # fitter
  - {center: [0.03, 0.0, -0.1], radius: 0.06}
  left_ankle_roll_link:  # hand: grid of equal spheres
  - {center: [0.0, 0.0, 0.011], radius: 0.033}
self_collision_extra_ignore:
- {a: trunk, b: left_knee_pitch_link, why: "a reason kept by hand"}
"""


def _editor(tmp_path):
    """The editor's model on a small sphere file of its own (EDITOR_FIXTURE), so that editing the robot's real layout
    never breaks these tests."""
    module = _module("sphere_editor")
    file = tmp_path / "t2_spheres_source.yml"
    file.write_text(EDITOR_FIXTURE)
    return module.Spheres(file), file


def test_editor_keeps_a_midline_link_its_own_mirror(tmp_path):
    s, _ = _editor(tmp_path)
    build = _build_module()
    i = next(k for k, row in enumerate(s.rows["trunk"]) if row[1] > 1e-6)
    j = s.twin("trunk", i)
    assert j is not None and s.rows["trunk"][j][1] < 0
    s.move("trunk", i, [0.05, 0.03, 0.1])
    assert s.rows["trunk"][i][:3] == [0.05, 0.03, 0.1] and s.rows["trunk"][j][:3] == [0.05, -0.03, 0.1]
    s.resize("trunk", j, 0.05)
    assert s.rows["trunk"][i][3] == s.rows["trunk"][j][3] == 0.05
    k = s.add("trunk")                                   # a new sphere starts on the middle
    s.move("trunk", k, [0.01, 0.02, 0.03])
    assert s.rows["trunk"][k][:3] == [0.01, 0.0, 0.03] and s.twin("trunk", k) is None   # and stays there
    a, b = s.split("trunk", k)                           # until it is split into a pair
    assert s.rows["trunk"][a][1] == -s.rows["trunk"][b][1] != 0 and s.twin("trunk", a) == b
    m = s.merge("trunk", a)                              # and a pair can go back onto the middle as one
    assert s.rows["trunk"][m][1] == 0.0 and s.twin("trunk", m) is None
    count = len(s.rows["trunk"])
    s.delete("trunk", s.twin("trunk", 0) if s.twin("trunk", 0) is not None else i)   # a sphere goes with its twin
    assert len(s.rows["trunk"]) in (count - 1, count - 2)
    pair = next(k for k, row in enumerate(s.rows["trunk"]) if abs(row[1]) > 1e-6)
    count = len(s.rows["trunk"])
    s.delete("trunk", pair)
    assert len(s.rows["trunk"]) == count - 2
    build.mirror_spheres(s.source(), build.build_urdf())  # the generator's symmetry check never fails


def test_editor_leaves_a_left_link_free_and_the_generator_mirrors_it(tmp_path):
    s, _ = _editor(tmp_path)
    build = _build_module()
    s.move("left_knee_pitch_link", 0, [0.03, 0.01, -0.3])
    s.resize("left_knee_pitch_link", 0, 0.05)
    assert s.twin("left_knee_pitch_link", 0) is None
    out = build.mirror_spheres(s.source(), build.build_urdf())
    assert out["right_knee_pitch_link"][0] == {"center": [0.03, -0.01, -0.3], "radius": 0.05}
    with pytest.raises(ValueError):
        s.resize("left_knee_pitch_link", 0, 0.0)         # a radius must be positive
    with pytest.raises(ValueError):
        s.split("left_knee_pitch_link", 0)               # only a midline link has pairs


def test_editor_saves_a_file_the_generator_reads(tmp_path):
    s, copy = _editor(tmp_path)
    before = yaml.safe_load(copy.read_text())
    s.resize("left_knee_pitch_link", 0, 0.05)
    s.save()
    after = yaml.safe_load(copy.read_text())
    assert after["collision_spheres"]["left_knee_pitch_link"][0]["radius"] == 0.05
    untouched = [k for k in before["collision_spheres"] if k != "left_knee_pitch_link"]
    assert all(after["collision_spheres"][k] == before["collision_spheres"][k] for k in untouched)
    assert after["self_collision_extra_ignore"] == before["self_collision_extra_ignore"]
    text = copy.read_text()
    assert "left_knee_pitch_link:  # hand" in text and "left_ankle_roll_link:  # hand: grid" in text  # comments stay
    run = subprocess.run([sys.executable, "-B", str(T2 / "build_planner_model.py"), "--source", str(copy),
                          "--out", str(tmp_path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_editor_undo_takes_back_one_action_at_a_time(tmp_path):
    s, _ = _editor(tmp_path)
    start = copy.deepcopy(s.rows)
    assert not s.undo()                                   # nothing to take back yet
    s.checkpoint("move")
    s.move("trunk", 1, [0.05, 0.03, 0.1])
    s.checkpoint("resize")
    s.resize("trunk", 1, 0.05)
    moved = copy.deepcopy(s.rows)
    moved["trunk"][1][3] = moved["trunk"][s.twin("trunk", 1)][3] = start["trunk"][1][3]
    assert s.undo() and s.rows == moved                   # the resize goes, the move stays
    assert s.undo() and s.rows == start
    assert not s.undo()
    s.checkpoint("resize")                                # a slider sends many values: one action
    s.resize("trunk", 1, 0.05)
    s.checkpoint("resize")
    s.resize("trunk", 1, 0.06)
    assert s.undo() and s.rows == start
    s.checkpoint("delete")
    s.delete("trunk", 1)                                  # a deleted pair comes back
    assert len(s.rows["trunk"]) == len(start["trunk"]) - 2
    assert s.undo() and s.rows == start


def test_editor_highlight_survives_a_delete_at_the_end_of_the_list(tmp_path):
    """Deleting the last sphere of a link leaves the selection pointing past the end; the redraw must cope."""
    module = _module("sphere_editor")
    s, _ = _editor(tmp_path)
    last = len(s.rows["trunk"]) - 1
    s.delete("trunk", last)                               # with its twin, if it has one
    picked, mate = module.marks(s, "trunk", "trunk", last)
    assert picked == len(s.rows["trunk"]) - 1 and mate == s.twin("trunk", picked)
    assert module.marks(s, "head_pitch_link", "trunk", last) == (None, None)   # another link shows no selection
    s.rows["trunk"].clear()
    assert module.marks(s, "trunk", "trunk", 0) == (None, None)                # nor does an emptied link


def test_editor_ignores_a_radius_typed_below_the_smallest_allowed():
    """The radius box sends every value on the way to the one meant: a 0 while the box is being cleared, a 4 on the
    way to 45. Those are not radii to apply."""
    module = _module("sphere_editor")
    assert module.typed_radius(0.0) is None and module.typed_radius(4.0) is None and module.typed_radius(-3.0) is None
    assert module.typed_radius(5.0) == 0.005 and module.typed_radius(45.0) == 0.045


def test_editor_reports_a_failed_action_instead_of_dying_quietly(capsys):
    """A control's handler that fails must say so in the editor: a failure seen only in the terminal leaves a picture
    that no longer matches the spheres."""
    module = _module("sphere_editor")
    said = []

    def fails(_):
        raise ValueError("no such sphere")

    module.reporting(fails, said.append)(None)
    assert len(said) == 1 and "ValueError: no such sphere" in said[0]
    assert "Traceback" in capsys.readouterr().err            # and the terminal still gets the whole story
    module.reporting(lambda _: said.append("ran"), said.append)(None)
    assert said[-1] == "ran"


def test_links_without_spheres_are_still_measured():
    """A link may hold no spheres and lean on its neighbours' (the shoulder housing, the neck): its gap is measured all
    the same. A hand is measured once it holds any sphere, not while it is still unfitted."""
    tools, build = _tools_module(), _build_module()
    one = [{"center": [0.0, 0.0, 0.0], "radius": 0.05}]
    bare = tools.bare(build.mirror_spheres({"trunk": one, "left_shoulder_roll_link": one}, build.build_urdf()))
    assert {"left_shoulder_pitch_link", "right_shoulder_pitch_link", "head_yaw_link"} <= set(bare)
    assert "trunk" not in bare and "right_shoulder_roll_link" not in bare
    assert not any("thumb" in k or "base_link" in k or "wrist_roll" in k for k in bare)
    bare = tools.bare(build.mirror_spheres({"trunk": one, "left_base_link": one}, build.build_urdf()))
    assert {"left_index_distal_link", "right_index_distal_link", "left_wrist_roll_link"} <= set(bare)


def _spheres() -> dict:
    return yaml.safe_load((T2 / "t2_31dof_spheres.yml").read_text())["collision_spheres"]


@needs_meshes
def test_hand_spheres_keep_the_pad_side_limit():
    tools = _tools_module()
    over = tools.pad_overhang(_spheres())
    assert set(over) >= {"left_index_distal_link", "right_pinky_proximal_link", "left_base_link"}
    assert max(over.values()) <= tools.PAD_LIMIT + 1e-6, max(over, key=over.get)


@needs_cuda
def test_the_whole_robot_clears_itself():
    tools = _tools_module()
    spheres = _spheres()
    assert spheres["left_index_distal_link"] and spheres["right_thumb_proximal_link"] and spheres["left_base_link"]
    kin = _kin()
    for pose in ({}, tools.DEFAULT_POSE):
        assert _self_collision(kin, _q(kin, pose)) == 0.0, pose
    placed = _link_spheres_in_trunk(kin, _q(kin, {}), "trunk")
    from curobo.types import JointState
    loaded = kin.compute_kinematics(JointState.from_position(_q(kin, {}).view(1, 1, -1))).robot_spheres.shape[-2]
    assert len(placed) == len(spheres["trunk"]) and loaded == SPHERE_COUNT + 12   # 6 slots per held object


@needs_cuda
def test_self_collision_fires_when_the_legs_cross():
    """The zeros above mean something only if the model can report a collision: with the left hip rolled inward at
    the default pose, the left shank passes through the right thigh."""
    tools = _tools_module()
    kin = _kin()
    assert _self_collision(kin, _q(kin, {**tools.DEFAULT_POSE, "left_hip_roll_joint": -0.5})) > 0.0


@needs_cuda
def test_spheres_follow_a_locked_curl():
    """Fingers locked at 0.5 rad: each coupled joint follows its driver (the URDF's mimic tags), the finger spheres
    move with their links, and cuRobo reports no collision. cuRobo never checks one hand's links against each other
    (the skip list's "hand" reason), so this does not say that curled fingers clear each other: their spheres overlap."""
    build = _build_module()
    lock = {j: (0.5 if "thumb" in j or "proximal" in j else 0.0) for j in build.LOCK_JOINTS}
    kin = _kin(lock_joints=lock)
    q = _q(kin, {})
    assert _self_collision(kin, q) == 0.0
    urdf = yourdfpy.URDF.load(str(T2 / "t2_planner.urdf"), load_meshes=False, build_scene_graph=True)
    urdf.update_cfg({j: lock.get(j, 0.0) for j in urdf.actuated_joint_names})   # yourdfpy applies the mimic tags
    want = urdf.get_transform("left_index_distal_link", "trunk")
    kin_spheres = _link_spheres_in_trunk(kin, q, "left_index_distal_link")       # [n, 4]
    file_spheres = _spheres()["left_index_distal_link"]
    assert file_spheres and len(kin_spheres) == len(file_spheres)
    for got, s in zip(kin_spheres, file_spheres):
        np.testing.assert_allclose(got[:3], want[:3, :3] @ s["center"] + want[:3, 3], atol=1e-4)


def test_right_is_the_left_mirrored_and_the_count_is_recorded():
    build = _build_module()
    source = yaml.safe_load((T2 / "t2_spheres_source.yml").read_text())["collision_spheres"]
    spheres = {link: rows for link, rows in _spheres().items() if link not in build.MASS_ONLY}
    assert spheres == build.mirror_spheres(source, build.build_urdf())
    assert not any(k.startswith("right_") for k in source)
    assert sum(map(len, spheres.values())) == SPHERE_COUNT          # the approved layout's total, written here


@needs_meshes
@pytest.mark.slow
def test_coverage_is_no_worse_than_the_approved_layout():
    tools = _tools_module()
    recorded = yaml.safe_load((T2 / "coverage.yml").read_text())
    gaps = tools.link_gaps(_spheres())
    assert set(recorded) == set(gaps)
    for link, value in gaps.items():
        assert value * 1e3 <= recorded[link] + 0.05, (link, value * 1e3, recorded[link])


@needs_meshes
def test_gap_measure_does_not_hang_on_its_sample():
    """The gap is a maximum over sampled surface points, so a thin sample reads low and moves with the seed. With
    the measure's own sampling, another seed moves the largest links' gaps by less than half a millimetre."""
    tools = _tools_module()
    links = ["trunk", "waist_roll_link", "left_shoulder_pitch_link", "left_knee_pitch_link", "right_knee_pitch_link",
             "left_ankle_roll_link"]
    first, second = (tools.link_gaps(_spheres(), seed=seed, links=links) for seed in (0, 1))
    for link in links:
        assert abs(first[link] - second[link]) < 0.0005, (link, first[link] * 1e3, second[link] * 1e3)


def test_overhang_counts_a_sphere_poking_past_a_tilted_side_of_the_shell():
    """An object presses on the grasp side squarely or somewhat off: a sphere that rises above nothing straight on can
    still stand outside the link's outer shell seen from 30 degrees off, and that counts."""
    tools = _tools_module()
    slab = np.asarray(trimesh.creation.box(extents=[0.08, 0.08, 0.02]).vertices)   # top face z = 0.01, edges +-0.04
    up = np.array([0.0, 0.0, 1.0])
    beside = np.array([[0.045, 0.0, 0.0, 0.008]])                                  # below the top, 5 mm past the edge
    assert tools.overhang(slab, up, beside, cone=0.0) == 0.0
    assert 0.0015 < tools.overhang(slab, up, beside) < 0.0022                      # 1.8 mm, 30 degrees off


def test_home_is_boosters_prepare_pose_standing_flat():
    build = _build_module()
    assert build.HOME_POSE == PREPARE
    home, mid_sole, sole_y = build.home(build.build_urdf())
    base = [home[j] for j in build.BASE_JOINTS]
    np.testing.assert_allclose(base, [-0.037032, 0.0, 0.974646, -0.05, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(mid_sole, [0.042485, 0.0, 0.0], atol=1e-6)
    assert abs(sole_y - 0.099997) < 1e-6
    assert set(home) == set(build.BASE_JOINTS) | {j for j in _body_joints() if j not in build.LOCK_JOINTS}
    # an independent FK: with that base, both soles are flat, straight, and on the floor
    u = yourdfpy.URDF.load(str(T2 / "t2_planner.urdf"), load_meshes=False, build_scene_graph=True)
    u.update_cfg({j: home.get(j, 0.0) for j in u.actuated_joint_names})
    world = np.eye(4)
    world[:3, :3], world[:3, 3] = _ry(home["base_j_pitch"]), base[:3]
    for side in build.SIDES:
        sole = world @ u.get_transform(f"{side}_ankle_roll_link", "trunk")
        np.testing.assert_allclose(sole[:3, :3], np.eye(3), atol=1e-9)
        assert abs((sole @ [*build.SOLE_OFFSET, 1.0])[2]) < 1e-9


def test_home_refuses_a_pose_whose_soles_are_not_flat(monkeypatch):
    build = _build_module()
    crouch = {f"{s}_{j}_joint": v for s in build.SIDES
              for j, v in (("hip_pitch", -0.2), ("knee_pitch", 0.4), ("ankle_pitch", -0.2))}
    monkeypatch.setattr(build, "HOME_POSE", crouch)   # bfm_wm's T1-style crouch: the canted hip tips each foot
    with pytest.raises(ValueError, match="flat"):
        build.home(build.build_urdf())


@needs_booster
def test_sole_numbers_are_boosters_foot_box():
    build = _build_module()
    xml = ET.parse(BOOSTER / "robots/T2/T2_31dof_Revo2Hand/T2_31dof_Revo2Hand.xml").getroot()
    for side in build.SIDES:
        (geom,) = [g for g in xml.iter("geom") if g.get("name") == f"{side}_ankle_collision"]
        half, at = [float(v) for v in geom.get("size").split()], [float(v) for v in geom.get("pos").split()]
        np.testing.assert_allclose(build.SOLE_OFFSET, [at[0], at[1], at[2] - half[2]], atol=1e-9)
        np.testing.assert_allclose(build.SOLE_BOX, [2 * half[0], 2 * half[1]], atol=1e-9)
        np.testing.assert_allclose(build.FOOT_BOX, [2 * half[0], 2 * half[1], 2 * half[2]], atol=1e-9)
    assert build.SOLE_BOX == build.FOOT_BOX[:2]  # the sole is the foot box's bottom face
    assert build.SOLE_FRAMES == ("left_sole_link", "right_sole_link")


@pytest.mark.skipif(not DEPLOY.is_file(), reason="needs booster_deploy")
def test_home_pose_is_boosters_file():
    """HOME_POSE against prepare_state.joint_pos of booster_deploy's T2 config, read with ast (no import)."""
    (call,) = [node.value for node in ast.parse(DEPLOY.read_text()).body
               if isinstance(node, ast.Assign) and node.targets[0].id == "T2_31DOF_CFG"]
    keywords = {k.arg: k.value for k in call.keywords}
    names = ast.literal_eval(keywords["joint_names"])
    prepare = {k.arg: k.value for k in keywords["prepare_state"].keywords}
    angles = ast.literal_eval(prepare["joint_pos"])
    assert names == _body_joints() and len(angles) == 31
    assert {n: a for n, a in zip(names, angles) if a != 0.0} == PREPARE == _build_module().HOME_POSE
    source = _provenance()["sources"]["home_pose"]
    assert _sha1(DEPLOY) == source["sha1"] and source["path"] == "booster_deploy/robots/t2.py"


@pytest.mark.slow
def test_base_limits_are_the_legs_reach():
    """The six base joints exist only because cuRobo needs a fixed root, so their limits are the legs' reach over the
    soft limits, never a bound of their own: x, y and z 1 cm past the overlap of the two legs' reach, pitch and yaw
    the whole turn, roll 0.1 rad short of YXZ's singularity (the trunk on its side)."""
    build = _build_module()
    root = build.build_urdf()
    home, _, _ = build.home(root)
    reach = [build.leg_reach(root, home, side) for side in build.SIDES]
    box = build.base_limits(reach)
    cap = math.pi / 2 - 0.1
    assert box["pitch"] == (-math.pi, math.pi) and box["yaw"] == (-math.pi, math.pi) and box["roll"] == (-cap, cap)
    assert all(box[n][0] <= home[f"base_j_{n}"] <= box[n][1] for n in box)
    for n in "xyz":  # the overlap of the two legs, 10 mm wider, rounded out to the millimetre
        lo, hi = max(r[n][0] for r in reach), min(r[n][1] for r in reach)
        assert box[n] == (math.floor((lo - 0.01) * 1000) / 1000, math.ceil((hi + 0.01) * 1000) / 1000)
    assert {n: box[n] for n in "xyz"} == {"x": (-0.776, 0.689), "y": (-0.434, 0.434), "z": (-0.268, 1.031)}
    extra = _robot_yaml()["robot_cfg"]["kinematics"]["extra_links"]
    assert {n: tuple(extra[f"base_link_{n}"]["joint_limits"]) for n in box} == box  # the robot file holds them

    # yourdfpy's FK, not the generator's: the trunk's pose in a sole's frame, and each sole's home pose in the world.
    u = yourdfpy.URDF.load(str(T2 / "t2_planner.urdf"), load_meshes=False, build_scene_graph=True)
    sole = np.eye(4)
    sole[:3, 3] = build.SOLE_OFFSET

    def trunk_on_sole(q, side="left"):
        u.update_cfg({j: q.get(j, 0.0) for j in u.actuated_joint_names})
        return np.linalg.inv(u.get_transform(f"{side}_ankle_roll_link", "trunk") @ sole)

    joints = {j.get("name"): j for j in root.findall("joint")}
    base_at_home = np.array([home[j] for j in build.BASE_JOINTS[:3]])
    base_home = np.eye(4)
    base_home[:3, :3], base_home[:3, 3] = _ry(home["base_j_pitch"]), base_at_home
    sole_home = {side: base_home @ np.linalg.inv(trunk_on_sole(home, side)) for side in build.SIDES}
    rng = np.random.default_rng(1)
    for side, one in zip(build.SIDES, reach):
        np.testing.assert_allclose(sole_home[side][:3, :3], np.eye(3), atol=1e-9)  # flat and straight at home
        leg = build.leg_chain(side)
        lower, upper = np.array([build.soft_limits(joints[name]) for name in leg]).T
        at_home, _ = build._trunk_on_sole(joints, leg, np.array([[home[name] for name in leg]]))
        shift = base_at_home - at_home[0]  # the sole on its home pose
        q = rng.uniform(lower, upper, size=(100_000, len(leg)))
        trunk, turn = build._trunk_on_sole(joints, leg, q)

        # The generator places the trunk where yourdfpy does, with the sole on its home pose.
        for i in range(40):
            want = sole_home[side] @ trunk_on_sole(dict(zip(leg, q[i])), side)
            np.testing.assert_allclose(trunk[i] + shift, want[:3, 3], atol=1e-9)
            np.testing.assert_allclose(turn[i], want[:3, :3], atol=1e-9)

        # Its extremes hold against a search of the test's own: bounded L-BFGS-B from the 8 best of these 100,000
        # poses finds nothing further out. (Random poses alone stop 2 to 26 mm short, so they could not show a
        # missed extreme; a search from the best points of a grid missed the sideways one by 4.6 mm.)
        for k, n in enumerate("xyz"):
            for sign, end in ((-1.0, one[n][0]), (1.0, one[n][1])):
                starts = q[np.argsort(-sign * trunk[:, k])[:8]]
                found = max(-minimize(lambda x: -sign * build._trunk_on_sole(joints, leg, x[None])[0][0, k], start,
                                      method="L-BFGS-B", bounds=list(zip(lower, upper))).fun for start in starts)
                assert sign * end >= found + sign * shift[k] - 1e-6, (side, n, sign, end, sign * found + shift[k])

    # Planted soles: the knees and ankle pitches bent alike, the waist anywhere, keep both soles on their home poses,
    # so every trunk pose they reach lies inside the box. (The hips stay out: the T2's hip pitch axis is canted 15
    # degrees, so bending both alike turns the feet against each other.)
    left_sole_home = sole_home["left"]
    moved = ("left_knee_pitch_joint", "left_ankle_pitch_joint", *build.WAIST_JOINTS)
    ranges = [build.soft_limits(joints[name]) for name in moved]
    samples = np.concatenate([np.stack(np.meshgrid(*[np.linspace(lo, hi, 5) for lo, hi in ranges]), -1).reshape(-1, 5),
                              rng.uniform(*np.array(ranges).T, size=(400, 5))])
    for knee, ankle, *waist in samples:
        q = {**{f"{s}_knee_pitch_joint": knee for s in build.SIDES},
             **{f"{s}_ankle_pitch_joint": ankle for s in build.SIDES}, **dict(zip(build.WAIST_JOINTS, waist))}
        trunk = left_sole_home @ trunk_on_sole(q)
        pitch, roll, yaw = Rotation.from_matrix(trunk[:3, :3]).as_euler("YXZ")
        base = dict(zip("xyz", trunk[:3, 3]), pitch=pitch, roll=roll, yaw=yaw)
        assert all(box[n][0] <= v <= box[n][1] for n, v in base.items()), (q, base)


def test_sole_base_reach_is_written_as_t1s():
    """sole_base_reach.json holds each leg's x and y reach (leg_reach) about its own home sole centre, rebuilt here by
    T1's lines (t1_29dof/build_planner_model.py, main) from the robot file's home mid-sole and sole spacing."""
    build = _build_module()
    root = build.build_urdf()
    home, _, _ = build.home(root)
    reach = [build.leg_reach(root, home, side) for side in build.SIDES]
    cfg = _robot_yaml()
    mid_sole, sole_y = cfg["cutamp"]["home_mid_sole"], cfg["cutamp"]["sole_y"]
    sole_base_xy = []
    for limits, lateral_offset in zip(reach, (sole_y, -sole_y)):
        sole_xy = np.array([mid_sole[0], mid_sole[1] + lateral_offset])
        sole_base_xy.append((np.array([limits["x"], limits["y"]]) - sole_xy[:, None]).round(9).tolist())
    written = json.loads((T2 / "sole_base_reach.json").read_text())
    assert written == {"sole_base_xy": sole_base_xy, "base_margin": 0.01}
    # Each leg's box, moved back to its home sole, widened by the margin and rounded out to the mm: their overlap is
    # the robot file's base x and y limits (base_limits).
    extra = cfg["robot_cfg"]["kinematics"]["extra_links"]
    for k, n in enumerate("xy"):
        boxes = [(math.floor((box[k][0] + sole[k] - 0.01) * 1000) / 1000,
                  math.ceil((box[k][1] + sole[k] + 0.01) * 1000) / 1000)
                 for box, sole in zip(written["sole_base_xy"], ([mid_sole[0], sole_y], [mid_sole[0], -sole_y]))]
        overlap = (max(lo for lo, _ in boxes), min(hi for _, hi in boxes))
        assert overlap == tuple(extra[f"base_link_{n}"]["joint_limits"]), n


# The hip point's height over the soles, metres, at home and in the deepest flat-footed squat: the robot file's
# cutamp.hip_heights as the generator wrote it on 2026-11-30, checked below by yourdfpy and by a search of the test's
# own. Home is the URDF's offsets: the trunk at 0.9746 m leaning back 0.05 rad, the pelvis 0.2566 m below it. The
# squat has the trunk 0.6 rad forward, the knees at their limit and the hip pitch at its own, the hips 0.25 m behind
# the sole centre and 0.13 m below the knees.
HIP_HEIGHTS = (0.7214, 0.2272)


def test_hip_point_and_heights():
    """The hip point is midway between the two hip pitch joints, in the pelvis (waist_yaw_link) they hang from, at the
    end of the waist's three joints. Its height over the soles, by yourdfpy's FK and not the generator's: at home, and
    in the deepest squat (deepest_squat, T1's rule: both soles flat on their home poses, the knees at their upper soft
    limit, every leg joint inside its soft range, the trunk and so the pelvis pitched forward by T1's deep-squat
    hinge, unrolled and unturned)."""
    from cutamp.utils.reachability_fk import POSTURES
    build = _build_module()
    assert build.SQUAT_TRUNK_PITCH == POSTURES["deep_squat_hinge"].trunk_pitch  # the generator holds T1's literal
    hinge = _ry(build.SQUAT_TRUNK_PITCH)
    root = build.build_urdf()
    block = _robot_yaml()["cutamp"]
    assert block["hip_point"] == build.hip_point(root) == [0.0, 0.0, -0.090904]
    assert block["hip_chain"] == build.hip_chain(root)
    assert [joint[0] for joint in block["hip_chain"]] == list(build.WAIST_JOINTS)
    assert tuple(block["hip_heights"]) == HIP_HEIGHTS
    home = dict(zip(block["joint_order"], block["home"]))
    joints = {j.get("name"): j for j in root.findall("joint")}
    u = yourdfpy.URDF.load(str(T2 / "t2_planner.urdf"), load_meshes=False, build_scene_graph=True)
    hip, sole = np.array([*block["hip_point"], 1.0]), np.eye(4)
    sole[:3, 3] = build.SOLE_OFFSET

    def in_trunk(q: dict):
        """The pelvis's pose and each sole's, in the trunk's frame, at ``q``."""
        u.update_cfg({j: q.get(j, 0.0) for j in u.actuated_joint_names})
        return u.get_transform(build.HIP_LINK, "trunk"), {s: u.get_transform(f"{s}_ankle_roll_link", "trunk") @ sole
                                                           for s in build.SIDES}

    world = np.eye(4)
    world[:3, :3], world[:3, 3] = _ry(home["base_j_pitch"]), [home[f"base_j_{n}"] for n in "xyz"]
    pelvis, soles = in_trunk(home)
    sole_home = {side: world @ soles[side] for side in build.SIDES}
    assert abs((world @ pelvis @ hip)[2] - block["hip_heights"][0]) < 5e-5

    squat = build.deepest_squat(root, home)
    assert sorted(squat) == sorted(f"{s}_{n}_joint" for s in build.SIDES for n in build.LEG_JOINTS)
    for name, angle in squat.items():
        lower, upper = build.soft_limits(joints[name])
        assert lower <= angle <= upper, name
        assert angle == upper or "knee" not in name, name
    pelvis, soles = in_trunk({**home, **squat})
    world = sole_home["left"] @ np.linalg.inv(soles["left"])  # the left sole on its home pose
    np.testing.assert_allclose(world @ soles["right"], sole_home["right"], atol=1e-6)
    np.testing.assert_allclose(world[:3, :3], hinge, atol=1e-6)  # the trunk 0.6 rad forward, unrolled and unturned
    np.testing.assert_allclose((world @ pelvis)[:3, :3], hinge, atol=1e-6)  # the waist at home: the pelvis too
    assert abs((world @ pelvis @ hip)[2] - block["hip_heights"][1]) < 5e-5

    # No start of T1's 13 ends lower: from home with the knee at its upper soft limit and the ankle pitch at each of 13
    # values across its soft range, trust-constr (not the generator's SLSQP) lowers the hip point under the same rule,
    # the pelvis held at the hinge by its pitch, roll and yaw over the sole (YXZ, the base's own order).
    leg = tuple(f"left_{n}_joint" for n in build.LEG_JOINTS)
    lower, upper = np.array([build.soft_limits(joints[name]) for name in leg]).T
    knee, ankle = leg.index("left_knee_pitch_joint"), leg.index("left_ankle_pitch_joint")
    hip_joint = np.array([float(v) for v in joints[leg[0]].find("origin").get("xyz").split()])

    def in_sole(x, point):
        """``point`` of the pelvis in the left sole's frame, and the sole's rotation in the pelvis, at the left leg's
        joints ``x`` with the knee left out (at its upper soft limit) or in."""
        q = np.insert(x, knee, upper[knee]) if len(x) < len(leg) else x
        pos, rot = build._chain_pose(joints, leg, q[None])
        return rot[0].T @ (point - pos[0] - rot[0] @ build.SOLE_OFFSET), rot[0]

    sideways = in_sole(np.array([home[name] for name in leg]), hip_joint)[0][1]

    def rule(x):
        point, rot = in_sole(x, hip_joint)
        return np.r_[Rotation.from_matrix(rot.T).as_euler("YXZ") - [build.SQUAT_TRUNK_PITCH, 0.0, 0.0],
                     point[1] - sideways]

    free = [k for k in range(len(leg)) if k != knee]
    ends = []
    for value in np.linspace(lower[ankle], upper[ankle], 13):
        start = np.array([home[name] for name in leg])
        start[ankle] = value
        end = minimize(lambda x: in_sole(x, hip[:3])[0][2], start[free], method="trust-constr",
                       bounds=list(zip(lower[free], upper[free])), constraints=[NonlinearConstraint(rule, 0.0, 0.0)],
                       options={"xtol": 1e-12, "gtol": 1e-12, "maxiter": 2000})
        if np.abs(in_sole(end.x, hip_joint)[1].T - hinge).max() < 1e-9 and np.abs(rule(end.x)).max() < 1e-9:
            ends.append(end.fun)
    assert ends and min(ends) > block["hip_heights"][1] - 5e-5, ends


def test_urdf_speed_and_torque_are_the_motor_table():
    """Booster's URDF already holds bfm_wm's motor table on all 31 body joints, the linkage-driven waist and ankles
    included, so the planner needs no cap of its own (T1 needed one on ankle pitch)."""
    limits = {j.get("name"): j.find("limit") for j in ET.parse(T2 / "t2_planner.urdf").getroot().findall("joint")}
    for joint in _body_joints():
        effort, speed = _motor(joint)
        assert abs(float(limits[joint].get("effort")) - effort) < 1e-6, joint
        assert abs(float(limits[joint].get("velocity")) - speed) < 1e-6, joint


def test_every_link_with_mass_is_kept():
    """cuRobo keeps only tool frames, collision links and the parents of extra links, and drops every other link's
    mass. The logo and the ten fingertip touch pads (21 g) hold no spheres, so they are listed as collision links."""
    build = _build_module()
    kin = _robot_yaml()["robot_cfg"]["kinematics"]
    root = ET.parse(T2 / "t2_planner.urdf").getroot()
    heavy = {link.get("name") for link in root.findall("link") if link.find("inertial") is not None}
    assert heavy <= set(kin["collision_link_names"])
    assert kin["collision_link_names"][-11:] == build.MASS_ONLY
    assert build.MASS_ONLY[0] == "logo" and all(name.endswith("_touch_link") for name in build.MASS_ONLY[1:])


@pytest.mark.parametrize("joint,value", [("knee_pitch_joint", 0.1), ("ankle_pitch_joint", -0.62)])
def test_a_home_outside_its_limits_is_refused(tmp_path, monkeypatch, joint, value):
    """The knee's soft range starts at 0.1292 rad and the ankle pitch's at -0.5969."""
    build = _build_module()
    other = {"knee_pitch_joint": "ankle_pitch_joint", "ankle_pitch_joint": "knee_pitch_joint"}[joint]
    total = build.HOME_POSE["left_knee_pitch_joint"] + build.HOME_POSE["left_ankle_pitch_joint"]
    pose = dict(build.HOME_POSE)
    for side in build.SIDES:  # keep the feet's pitch against the trunk, so the soles can still lie flat
        pose[f"{side}_{joint}"], pose[f"{side}_{other}"] = value, total - value
    monkeypatch.setattr(build, "HOME_POSE", pose)
    with pytest.raises(ValueError, match=f"left_{joint}"):
        build.main(["--out", str(tmp_path)])
    assert not list(tmp_path.iterdir())  # nothing half-written


@needs_cuda
def test_joint_order_is_curobos():
    """cuRobo orders the cspace by walking the tool frames and collision links, then adds position_limit_clip (the
    soft limits) without reordering it, so the file must list the cspace in cuRobo's own order already."""
    build, cfg = _build_module(), _robot_yaml()
    names = list(_kin().joint_names)
    assert names == build.JOINT_ORDER == cfg["robot_cfg"]["kinematics"]["cspace"]["joint_names"]
    assert names == cfg["cutamp"]["joint_order"] and names[:6] == build.BASE_JOINTS and len(names) == 35
    assert sorted(names[6:]) == sorted(j for j in _body_joints() if j not in build.LOCK_JOINTS)
    # T1's layout: the two arms together (6-20), then the waist and legs as one block (20-35)
    assert names[6:20] == [f"{s}_{n}_joint" for s in build.SIDES for n in build.ARM_JOINTS]
    assert names[20:23] == list(build.WAIST_JOINTS)


@needs_cuda
def test_limits_are_the_middle_ninety_percent():
    build, cfg = _build_module(), _robot_yaml()
    kin = _kin()
    names = list(kin.joint_names)
    lo, hi = kin.get_joint_limits().position.double().cpu().numpy()
    urdf = {j.get("name"): j.find("limit") for j in ET.parse(T2 / "t2_planner.urdf").getroot().findall("joint")}
    for joint in names[6:]:
        lower, upper = float(urdf[joint].get("lower")), float(urdf[joint].get("upper"))
        mid, half, i = (lower + upper) / 2, (upper - lower) / 2, names.index(joint)
        assert abs(lo[i] - (mid - 0.9 * half)) < 1e-6 and abs(hi[i] - (mid + 0.9 * half)) < 1e-6, joint
    for link in cfg["robot_cfg"]["kinematics"]["extra_links"].values():  # the base keeps its ranges (clip 0)
        if "joint_limits" in link:
            i = names.index(link["joint_name"])
            assert np.abs([lo[i], hi[i]] - np.array(link["joint_limits"])).max() < 1e-6, link["joint_name"]
    expected = {"left_knee_pitch_joint": (0.1292, 2.4539), "right_ankle_pitch_joint": (-0.5969, 0.2827),
                "waist_yaw_joint": (-2.1677, 2.1677)}
    for joint, (want_lo, want_hi) in expected.items():
        assert abs(lo[names.index(joint)] - want_lo) < 1e-3 and abs(hi[names.index(joint)] - want_hi) < 1e-3, joint


@needs_cuda
def test_curobo_speed_and_torque_are_the_motor_table():
    """Read back from cuRobo, which applies velocity_scale twice: with every scale at 1 the URDF's values survive."""
    build = _build_module()
    kin = _kin()
    names = list(kin.joint_names)
    limits = kin.get_joint_limits()
    effort, velocity = limits.effort.double().cpu().numpy(), limits.velocity.double().cpu().numpy()
    for joint in names[6:]:
        i, (want_effort, want_speed) = names.index(joint), _motor(joint)
        assert effort[0, i] == -effort[1, i] and abs(effort[1, i] - want_effort) < 1e-4, joint
        assert velocity[0, i] == -velocity[1, i] and abs(velocity[1, i] - want_speed) < 1e-4, joint
    for joint in build.BASE_JOINTS:
        assert abs(velocity[1, names.index(joint)] - 2.0) < 1e-6, joint


@needs_cuda
def test_home_stands_flat_on_the_floor():
    import torch
    from curobo.types import JointState
    cfg = _robot_yaml()
    block, cspace = cfg["cutamp"], cfg["robot_cfg"]["kinematics"]["cspace"]
    assert cspace["default_joint_position"] == block["home"] and cspace["joint_names"] == block["joint_order"]
    home = dict(zip(block["joint_order"], block["home"]))
    assert {j: v for j, v in home.items() if v != 0.0 and not j.startswith("base_j_")} == PREPARE
    np.testing.assert_allclose([home[f"base_j_{n}"] for n in ("x", "y", "z", "pitch", "roll", "yaw")],
                               [-0.037032, 0.0, 0.974646, -0.05, 0.0, 0.0], atol=1e-6)
    kin = _kin()
    q = torch.tensor(block["home"], device=kin.device_cfg.device, dtype=torch.float32)
    lo, hi = kin.get_joint_limits().position
    assert bool(((q >= lo) & (q <= hi)).all())
    assert _self_collision(kin, q) == 0.0  # home, the cspace's default, clears itself
    poses = kin.compute_kinematics(JointState.from_position(q.view(1, 1, -1))).tool_poses
    frames = list(kin.tool_frames)
    position = poses.position[0, 0].double().cpu().numpy()
    quaternion = poses.quaternion[0, 0].double().cpu().numpy()
    soles = np.array([position[frames.index(f)] for f in ("left_sole_link", "right_sole_link")])
    for frame in ("left_sole_link", "right_sole_link"):        # flat, straight ahead, on the floor
        assert abs(position[frames.index(frame), 2]) < 1e-5, frame
        np.testing.assert_allclose(np.abs(quaternion[frames.index(frame)]), [1.0, 0.0, 0.0, 0.0], atol=1e-5)
    stance = position[frames.index("stance")]
    np.testing.assert_allclose(stance, soles.mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(stance, block["home_mid_sole"], atol=1e-6)
    assert abs(np.linalg.norm(soles[0] - soles[1]) - 2 * block["sole_y"]) < 1e-5


# ---- The simulator cross-check: write_mujoco_fixture.py runs once on bfm_wm's own MuJoCo and stores its view of
# bfm_wm's t2.xml in mujoco_fixture.npz; the planner model, which reads Booster's URDF, is held to it.

def _fixture():
    return np.load(T2 / "mujoco_fixture.npz")


def _joint_state(kin, fx):
    """The fixture's confs in ``kin``'s joint order, ``[n, 1, dof]``: the base joints at 0 put the trunk at the world
    origin, where MuJoCo's free joint at the identity puts it. The head, which the planner locks at 0, is 0 there."""
    from curobo.types import JointState
    names, fx_names, confs = list(kin.joint_names), [str(j) for j in fx["joint_names"]], fx["confs"]
    assert not confs[:, [fx_names.index(h) for h in ("aa_head_yaw_joint", "head_pitch_joint")]].any()
    q = np.zeros((len(confs), len(names)))
    for i, name in enumerate(names):
        if name in fx_names:
            q[:, i] = confs[:, fx_names.index(name)]
        else:
            assert name.startswith("base_j_"), name
    return JointState.from_position(kin.device_cfg.to_device(q).view(len(confs), 1, -1), joint_names=names)


def _welded(fx) -> dict:
    """``{MuJoCo body: [URDF links with mass that it holds]}``, in the fixture's body order. bfm_wm's t2.xml welds
    each fixed link into its parent (the palm into the hand base, each touch pad into its fingertip, the logo into the
    trunk), so a link belongs to the nearest link at or above it that the file keeps as a body."""
    root = ET.parse(T2 / "t2_planner.urdf").getroot()
    parent = {j.find("child").get("link"): j.find("parent").get("link") for j in root.findall("joint")}
    held = {str(body): [] for body in fx["body_names"]}
    for link in root.findall("link"):
        if link.find("inertial") is not None:
            at = link.get("name")
            while at not in held:
                at = parent[at]
            held[at].append(link.get("name"))
    return held


def test_fixture_is_bfm_wms_t2_xml():
    fx, source = _fixture(), _provenance()["sources"]["t2_xml"]
    assert str(fx["t2_xml_sha1"]) == source["sha1"] == "c9bb094c8f8e704ae51e33b145ff07ca09a8a03a"
    if (BFM_WM / source["path"]).is_file():
        assert _sha1(BFM_WM / source["path"]) == source["sha1"]  # a changed t2.xml: write the fixture again
    assert [str(j) for j in fx["joint_names"]] == _body_joints()
    assert fx["confs"].shape == (22, 31) and len(fx["body_names"]) == 54 and str(fx["body_names"][0]) == "trunk"
    urdf = {j.get("name"): j.find("limit") for j in ET.parse(T2 / "t2_planner.urdf").getroot().findall("joint")}
    # bfm_wm's soft limits on its MJCF ranges are the planner's on the URDF's. Booster's MJCF prints each range to six
    # digits where its URDF prints nine, so they agree to 1e-5 rad, not exactly (the largest difference is 3.9e-6).
    for k, joint in enumerate(_body_joints()):
        lower, upper = float(urdf[joint].get("lower")), float(urdf[joint].get("upper"))
        mid, half = (lower + upper) / 2, (upper - lower) / 2
        assert abs(fx["soft_lower"][k] - (mid - 0.9 * half)) < 1e-5, joint
        assert abs(fx["soft_upper"][k] - (mid + 0.9 * half)) < 1e-5, joint
    block = _robot_yaml()["cutamp"]
    home = dict(zip(block["joint_order"], block["home"]))
    np.testing.assert_allclose(fx["confs"][0], [home.get(j, 0.0) for j in _body_joints()], atol=1e-12)  # home first
    assert not fx["confs"][1].any()                                                                       # then zero


@needs_cuda
def test_fk_matches_mujoco():
    fx = _fixture()
    bodies = [str(b) for b in fx["body_names"]]
    build = _build_module()
    kin = _kin(lock_joints=dict.fromkeys(build.LOCK_JOINTS, 0.0), tool_frames=bodies)  # bfm_wm's hand, welded flat open
    assert list(kin.tool_frames) == bodies
    poses = kin.compute_kinematics(_joint_state(kin, fx)).tool_poses
    position = poses.position[:, 0].double().cpu().numpy()
    assert position.shape == fx["body_pos"].shape == (22, 54, 3)
    assert np.abs(position - fx["body_pos"]).max() < 1e-4
    ours = Rotation.from_quat(poses.quaternion[:, 0].double().cpu().numpy().reshape(-1, 4)[:, WXYZ_TO_XYZW])
    theirs = Rotation.from_quat(fx["body_quat"].reshape(-1, 4)[:, WXYZ_TO_XYZW])
    assert (ours.inv() * theirs).magnitude().max() < 1e-4


@needs_cuda
def test_masses_and_com_match_mujoco():
    fx = _fixture()
    build = _build_module()
    kin = _kin(lock_joints=dict.fromkeys(build.LOCK_JOINTS, 0.0))  # bfm_wm's hand, welded flat open
    kp = kin.kinematics_config
    mass = {name: float(kp.link_masses_com[i, 3]) for name, i in kp.link_name_to_idx_map.items()}
    welded = _welded(fx)
    for (body, links), ref in zip(welded.items(), fx["body_mass"]):
        assert abs(sum(mass[link] for link in links) - ref) < 1e-6, body
    counted = {link for links in welded.values() for link in links}
    assert all(m == 0.0 for name, m in mass.items() if name not in counted)  # the extra links weigh nothing
    assert abs(sum(mass.values()) - 42.2354) < 1e-3
    # The largest difference is 0.72 mm, nearly all of it the two hand bases, whose mass Booster's two files place
    # 46 mm apart (test_inertias_match_mujoco).
    com = kin.compute_kinematics(_joint_state(kin, fx)).robot_com[..., :3].reshape(-1, 3).double().cpu().numpy()
    assert np.abs(com - fx["com"]).max() < 1e-3


@needs_cuda
def test_inertias_match_mujoco():
    """Each MuJoCo body's mass centre and inertia about it, in the body's frame, against the links welded into it:
    their mass centres weighted by mass, and their inertias moved to the common centre by the parallel-axis rule.

    The 42 bodies that are one URDF link agree, and so does the trunk with its logo. Booster's two files DISAGREE on
    the other twelve, and the test holds the disagreement as it stood on 2026-11-29 so that a change either way shows:
    each hand base (wrist roll link plus palm, 0.394 kg) has its mass centre 46 mm from where the URDF's two links
    put it, and each fingertip (distal link plus touch pad, 11 or 12 g) 1.6 to 5.3 mm. The masses agree. The URDF's
    composition follows its own joint origins, which the FK test confirms against MuJoCo's. For the hand bases the
    meshes settle which file is right: the MJCF's mass centre lies outside the body
    (test_the_hand_base_mass_centre_is_inside_its_meshes_by_the_urdf_only), so the planner's side is the sound one
    and the simulator's is not. The fingertips are not settled."""
    fx = _fixture()
    kp = _kin().kinematics_config
    u = yourdfpy.URDF.load(str(T2 / "t2_planner.urdf"), load_meshes=False, build_scene_graph=True)

    def link(name):
        i = kp.link_name_to_idx_map[name]
        x, y, z, m = kp.link_masses_com[i, :4].double().tolist()
        ixx, iyy, izz, ixy, ixz, iyz = kp.link_inertias[i, :6].double().tolist()
        return m, np.array([x, y, z]), np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])

    for k, (body, links) in enumerate(_welded(fx).items()):
        parts = []
        for name in links:
            m, centre, inertia = link(name)
            pose = u.get_transform(name, body)  # a welded link's frame in its body's: fixed joints only
            parts.append((m, pose[:3, :3] @ centre + pose[:3, 3], pose[:3, :3] @ inertia @ pose[:3, :3].T))
        total = sum(m for m, _, _ in parts)
        centre = sum(m * c for m, c, _ in parts) / total
        whole = sum(inertia + m * ((d @ d) * np.eye(3) - np.outer(d, d))
                    for m, c, inertia in parts for d in [c - centre])
        apart = float(np.linalg.norm(centre - fx["body_ipos"][k]))
        if body.endswith("_wrist_roll_link"):
            assert links == [body, body.replace("wrist_roll_link", "base_link")] and 0.045 < apart < 0.047, (body, apart)
        elif body.endswith("_distal_link"):
            assert links == [body, body.replace("distal_link", "touch_link")] and 0.0015 < apart < 0.0055, (body, apart)
        else:
            assert apart < 1e-6, body
            assert np.abs(whole - fx["body_inertia"][k]).max() < 1e-6, body


@needs_meshes
def test_the_hand_base_mass_centre_is_inside_its_meshes_by_the_urdf_only():
    """Booster's URDF and MJCF place the hand base's mass 46 mm apart (test_inertias_match_mujoco). The body is the
    wrist roll link and the palm, and both meshes lie within 25 mm of the wrist roll frame's z = 0 plane, so its mass
    centre must too. The URDF's two links put it 3 mm from that plane. The MJCF, which bfm_wm's t2.xml copies, puts it
    38 mm away: outside the body, which no mass distribution inside those meshes can give."""
    tools, fx = _tools_module(), _fixture()
    root = ET.parse(T2 / "t2_planner.urdf").getroot()
    bodies = [str(b) for b in fx["body_names"]]

    def inertial(link):
        element = root.find(f"link[@name='{link}']/inertial")
        return float(element.find("mass").get("value")), np.array([float(v) for v in element.find("origin").get("xyz").split()])

    for side in ("left", "right"):
        body, palm = f"{side}_wrist_roll_link", f"{side}_base_link"
        pose = tools._relative_pose(body, palm)  # the palm's frame in the wrist roll link's
        z = np.concatenate([tools.link_mesh(body).vertices[:, 2],
                            (tools.link_mesh(palm).vertices @ pose[:3, :3].T + pose[:3, 3])[:, 2]])
        assert -0.026 < z.min() and z.max() < 0.026, (side, z.min(), z.max())
        (m1, c1), (m2, c2) = inertial(body), inertial(palm)
        by_urdf = (m1 * c1 + m2 * (pose[:3, :3] @ c2 + pose[:3, 3])) / (m1 + m2)
        by_mjcf = fx["body_ipos"][bodies.index(body)]
        assert abs(by_urdf[2]) < 0.005 and abs(by_mjcf[2]) > 0.035, (side, by_urdf, by_mjcf)
