"""Write each T2 hand's GraspGenX swept-volume description, measured from its touch pad meshes."""

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import brentq

from builders.robot_model import sphere_tools as tools

build = tools.build


def out_path(side: str) -> Path:
    """Return the path ``side``'s description is written to."""
    return build.ASSETS / f"sweep_volume_{side}.json"


def _pad_vertices(side: str, shape: tuple) -> list:
    """Return each touch pad's mesh vertices, thumb first, in ``side``'s gripper frame G with the hand at ``shape``."""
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
    """Return the ``(extents, offset)`` in ``side``'s G of the box between the pads with the hand at ``shape``."""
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
    """Return the six driving joints' values the fraction ``s`` of the way from OPEN_CLAMP to CLOSED_CLAMP."""
    return [o + s * (c - o) for o, c in zip(build.OPEN_CLAMP, build.CLOSED_CLAMP)]


def compute(side: str) -> dict:
    """Return ``side``'s GraspGenX sweep-volume description, measured from its own pads."""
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
