"""The pinned copy of Booster's T2 (the robot bfm_wm trains on) and the collision model derived from it:
``robots/assets/t2_31dof``. The meshes stay in a booster_assets checkout, so the tests that need them skip without
one."""

import hashlib
import importlib.util
import os
import xml.etree.ElementTree as ET
from pathlib import Path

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
