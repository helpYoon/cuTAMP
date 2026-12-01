"""The T2 clamp's GraspGenX swept-volume numbers, one description per hand, computed from that hand's touch pad
meshes: ``sweep_volume_left.json`` and ``sweep_volume_right.json``.

GraspGenX conditions on two boxes in its gripper frame G, the clamp open and half-open, plus a fingertip depth, as
for T1's gripper (``cutamp/scripts/graspgenx_sweep_volume.py``). G is each hand's tool frame by ``BASE_FROM_G``
(``build_planner_model.grasp_frame``): X_G closes from the thumb toward the fingers, Z_G approaches. Each box spans,
in G, the five ``*_touch_link`` meshes: X from the thumb pad's face toward the fingers to the nearest finger pad's
face toward the thumb, Y the four finger pads' whole extent (the design's width: as wide as the four fingers), Z all
five pads' whole extent. T1's rule, whose pads are alike, takes their common Y and Z extent instead.

Each hand gets its own description: the right's G is the left's mirrored with Y reversed, and the left hand's boxes
are off-centre across the fingers by different amounts open and half-open, so they do not fit the right hand.

Needs Booster's meshes (``sphere_tools.MESHES``). Run with cuTAMP's python: ``python write_sweep_volume.py``.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sphere_tools", HERE / "sphere_tools.py")
tools = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tools)
build = tools.build


def out_path(side: str) -> Path:
    """Where ``side``'s description is written."""
    return HERE / f"sweep_volume_{side}.json"


def _pad_vertices(side: str, shape: tuple) -> list:
    """``[V, 3]`` for each of FINGERS, thumb first: its touch pad's visual mesh vertices in ``side``'s G, with the
    hand's six driving joints at ``shape`` (FINGER_JOINTS' order)."""
    pose = {f"{side}_{name}_joint": value for name, value in zip(build.FINGER_JOINTS, shape)}
    g = tools.link_pose(f"{side}_base_link", pose) @ build.grasp_frame(tools._root(), side) @ np.array(
        build.BASE_FROM_G, dtype=float)
    g_inv = np.linalg.inv(g)
    out = []
    for finger in build.FINGERS:
        link = f"{side}_{finger}_touch_link"
        vertices = np.concatenate([mesh.vertices for mesh in tools._visuals(link)])
        out.append(trimesh.transform_points(vertices, g_inv @ tools.link_pose(link, pose)))
    return out


def box(side: str, shape: tuple) -> tuple[list, list]:
    """``(extents, offset)`` in ``side``'s G of the box between the clamp's pads with the hand at ``shape``: X from
    the thumb pad's face toward the fingers to the nearest finger pad's face toward the thumb, Y the four finger pads'
    whole extent, Z all five pads'. On both hands G's +X runs from the thumb to the fingers; on the right its +Y
    runs the other way across them (grasp_frame)."""
    thumb, *fingers = _pad_vertices(side, shape)
    fingers = np.concatenate(fingers)
    every = np.concatenate([thumb, fingers])
    x_lo, x_hi = thumb[:, 0].max(), fingers[:, 0].min()
    y_lo, y_hi = fingers[:, 1].min(), fingers[:, 1].max()
    z_lo, z_hi = every[:, 2].min(), every[:, 2].max()
    extents = [x_hi - x_lo, y_hi - y_lo, z_hi - z_lo]
    offset = [(x_hi + x_lo) / 2, (y_hi + y_lo) / 2, (z_hi + z_lo) / 2]
    return [float(v) for v in extents], [float(v) for v in offset]


def _shape(s: float) -> list:
    """The six driving joints' values the fraction ``s`` of the way from OPEN_CLAMP to CLOSED_CLAMP, each linearly."""
    return [o + s * (c - o) for o, c in zip(build.OPEN_CLAMP, build.CLOSED_CLAMP)]


def compute(side: str) -> dict:
    """``side``'s sweep volume, as T1's, from its own pads: the open box (``OPEN_CLAMP``), the half-open box at
    ``s_mid``, where the box's X extent is half the open one (rounded to 4 places as T1's ``theta_mid``), with its
    six joint values ``mid_clamp``; the fingertip depth, the open box's centre along the approach (T1's rule);
    ``base_from_G``; and the sha256 of the GraspGenX numbers, as T1's."""
    extents_open, offset_open = box(side, build.OPEN_CLAMP)
    s_mid = round(brentq(lambda s: box(side, _shape(s))[0][0] - extents_open[0] / 2, 0.0, 1.0), 4)
    mid_clamp = _shape(s_mid)
    extents_mid, offset_mid = box(side, mid_clamp)
    nums = {
        "extents_open": extents_open, "offset_open": offset_open,
        "extents_mid": extents_mid, "offset_mid": offset_mid,
        "fingertip_depth": offset_open[2],
    }
    sha = hashlib.sha256(json.dumps(nums, sort_keys=True).encode()).hexdigest()
    return {**nums, "base_from_G": [list(row) for row in build.BASE_FROM_G], "s_mid": s_mid,
            "mid_clamp": [float(v) for v in mid_clamp], "sha256": sha}


def mm(values) -> str:
    return "[" + ", ".join(f"{v * 1e3:.2f}" for v in values) + "]"


def main() -> None:
    described = {}
    for side in build.SIDES:
        described[side] = sv = compute(side)
        out_path(side).write_text(json.dumps(sv, indent=2) + "\n")
        print(f"wrote {out_path(side)}")
        print(f"  open box: extents {mm(sv['extents_open'])} mm, offset {mm(sv['offset_open'])} mm")
        print(f"  s_mid {sv['s_mid']}, mid_clamp {[round(v, 4) for v in sv['mid_clamp']]}: half-open box: extents "
              f"{mm(sv['extents_mid'])} mm, offset {mm(sv['offset_mid'])} mm")
    left, right = described["left"], described["right"]
    for name, label in (("open", "open"), ("mid", "half-open")):
        print(f"right less left, {label} box: extents "
              f"{mm(np.subtract(right[f'extents_{name}'], left[f'extents_{name}']))} mm, offset "
              f"{mm(np.subtract(right[f'offset_{name}'], left[f'offset_{name}']))} mm")


if __name__ == "__main__":
    main()
