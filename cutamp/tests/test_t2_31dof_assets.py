"""The pinned copy of Booster's T2 (the robot bfm_wm trains on) and the collision model derived from it:
``robots/assets/t2_31dof``. The meshes stay in a booster_assets checkout, so the tests that need them skip without
one."""

import hashlib
import importlib.util
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml

T2 = Path(__file__).resolve().parents[1] / "robots" / "assets" / "t2_31dof"
BOOSTER = Path(os.environ.get("BOOSTER_ASSETS", "~/booster_assets")).expanduser()
needs_booster = pytest.mark.skipif(not (BOOSTER / "robots" / "T2").is_dir(), reason="needs booster_assets")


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


def test_planner_urdf_is_the_vendor_file_with_bfm_wm_ankles():
    build = _build_module()
    vendor, planner = ET.parse(build.VENDOR_URDF).getroot(), ET.parse(T2 / build.PLANNER_URDF).getroot()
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
    run = subprocess.run([sys.executable, "-B", str(T2 / "build_planner_model.py"), "--out", str(tmp_path)],
                         capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    for name in ("t2_planner.urdf", "t2_31dof_spheres.yml", "t2_31dof.yml"):
        data = (tmp_path / name).read_bytes()
        assert data == (T2 / name).read_bytes(), name
        assert str(tmp_path).encode() not in data and b"/home/" not in data, name


def test_robot_file_lists():
    build = _build_module()
    kin = yaml.safe_load((T2 / "t2_31dof.yml").read_text())["robot_cfg"]["kinematics"]
    spheres = yaml.safe_load((T2 / "t2_31dof_spheres.yml").read_text())["collision_spheres"]
    assert kin["base_link"] == "trunk" and kin["tool_frames"] == ["left_base_link", "right_base_link"]
    assert kin["lock_joints"] == build.LOCK_JOINTS and len(build.LOCK_JOINTS) == 14
    assert kin["extra_collision_spheres"] == {"attached_object_left": 6, "attached_object_right": 6}
    assert kin["collision_sphere_buffer"] == {} and kin["self_collision_buffer"] == {}
    held = ["attached_object_left", "attached_object_right"]
    assert [n for n in kin["collision_link_names"] if n not in held] == list(spheres) == build.LINKS
    assert kin["collision_link_names"][-2:] == ["left_ankle_roll_link", "right_ankle_roll_link"]  # feet last
    assert kin["collision_link_names"].index("attached_object_left") == kin["collision_link_names"].index(
        "right_pinky_distal_link") + 1                                                            # after the hands
