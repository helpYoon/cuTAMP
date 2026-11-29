"""Derive cuTAMP's collision model of the Booster T2 from the pinned copy of Booster's URDF (PROVENANCE.yml).

Writes into ``--out`` (default: this folder), byte for byte the same each run, on the CPU and without the meshes:

- ``t2_planner.urdf``: ``urdf/T2_31dof_Revo2Hand.urdf`` with bfm_wm's ankle pitch range.

Run with cuTAMP's python: ``python build_planner_model.py [--out DIR]``.
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR_URDF = HERE / "urdf" / "T2_31dof_Revo2Hand.urdf"
PLANNER_URDF = "t2_planner.urdf"

SIDES = ("left", "right")
# bfm_wm utils/build_t2_mjcf.py: the base T2_31dof.xml's ankle pitch range, which bfm_wm trains and retargets with, in
# place of the Revo2 file's [-0.837758, 0.575959].
ANKLE_PITCH_RANGE = (-0.645771823, 0.331612558)


def build_urdf() -> ET.Element:
    """The planner URDF's root: the vendor file with ANKLE_PITCH_RANGE on both ankles."""
    root = ET.parse(VENDOR_URDF).getroot()
    for side in SIDES:
        limit = root.find(f"joint[@name='{side}_ankle_pitch_joint']/limit")
        limit.set("lower", repr(ANKLE_PITCH_RANGE[0]))
        limit.set("upper", repr(ANKLE_PITCH_RANGE[1]))
    return root


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE, help="output folder (default: this script's)")
    out = parser.parse_args(argv).out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    root = build_urdf()
    ET.indent(root, space="  ")
    (out / PLANNER_URDF).write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


if __name__ == "__main__":
    main()
