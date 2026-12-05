"""Tools for checking the T2's collision spheres. Unlike ``build_planner_model.py`` these need Booster's
meshes, which stay in a booster_assets checkout (``~/booster_assets``, or ``$BOOSTER_ASSETS``; PROVENANCE.yml).

The measures, on the CPU with a seeded surface sample:

- ``link_gaps``: how far each link's CAD surface stands outside the spheres (design 7.6).
- ``pad_overhang``: how far a finger's or the palm's spheres stick out on the side that closes on the object.
"""

import functools
import hashlib
import importlib.util
import os
from pathlib import Path

import numpy as np
import trimesh
import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("build_planner_model", HERE / "build_planner_model.py")
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)

MESHES = Path(os.environ.get("BOOSTER_ASSETS", "~/booster_assets")).expanduser() / "robots" / "T2" / "T2_31dof_Revo2Hand"

# The sole, in the ankle_roll_link frame, from the foot box of bfm_wm's assets/t2/t2_description/mjcf/t2.xml
# (size 0.10791 0.040886 0.037616, pos 0.042485 0 0.005110): its bottom and its length.
SOLE_Z = -0.032506  # 0.005110 - 0.037616
SOLE_LENGTH = 0.21582  # 2 * 0.10791
# How far the foot spheres stay above the sole, so a planted or landing foot's never meet the floor: T1's rule
# (t1_29dof/build_planner_model.py, SOLE_CLEARANCE), the sole contact band (5 mm) plus the landed tilt (0.05 rad) over
# half the sole's length.
SOLE_CLEARANCE = 0.005 + 0.05 * SOLE_LENGTH / 2  # m
# How far a sphere may stick out on the side of a finger or the palm that closes on the object: what T1's gripper
# spheres do. Its pad faces are 0.07 / 2 from the centre (t1_description/graspgenx/sweep_volume.json, extents_open[0])
# and its deepest finger sphere reaches 0.0445 - 0.012 (t1_29dof_spheres.yml, left_base_link): 0.035 - 0.0325.
PAD_LIMIT = 0.0025  # m
# The grasp side of a finger or the palm: the directions within this angle of the way its pad or inner face looks. An
# object is taken to press on it squarely or up to this far off. A modelling choice, not a robot fact.
PAD_CONE = np.radians(30.0)

# bfm_wm robot/t2.py DEFAULT_JOINT_POS: the joints not named are 0.
DEFAULT_POSE = {
    "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": -1.3, "left_elbow_yaw_joint": -0.5,
    "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": 1.3, "right_elbow_yaw_joint": 0.5,
    "left_hip_pitch_joint": -0.2, "left_knee_pitch_joint": 0.4, "left_ankle_pitch_joint": -0.2,
    "right_hip_pitch_joint": -0.2, "right_knee_pitch_joint": 0.4, "right_ankle_pitch_joint": -0.2,
}


# ---- The URDF's tree ------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _root():
    return build.build_urdf()


@functools.lru_cache(maxsize=None)
def _parents() -> dict:
    return build._parents(_root())


def _pose(element) -> np.ndarray:
    """``[4, 4]``: the pose of an element's ``origin`` child (identity without one)."""
    pose = np.eye(4)
    origin = element.find("origin")
    if origin is not None:
        pose[:3, :3] = build._origin_rotation(element)
        pose[:3, 3] = build._floats(origin.get("xyz", "0 0 0"))
    return pose


def _joint_pose(joint, angle: float = 0.0) -> np.ndarray:
    """``[4, 4]``: the child link's pose in the parent link's frame, with the joint at ``angle``."""
    pose = _pose(joint)
    if joint.get("type") != "fixed" and angle:
        axis = np.array(build._floats(joint.find("axis").get("xyz")))
        pose = pose @ trimesh.transformations.rotation_matrix(angle, axis / np.linalg.norm(axis))
    return pose


def _chain(link: str) -> list:
    """The joints from the root down to ``link``."""
    joints = []
    while link in _parents():
        link, joint = _parents()[link]
        joints.append(joint)
    return joints[::-1]


def _path(a: str, b: str) -> tuple:
    """The joints from link ``a`` up to the two links' common ancestor, and from there down to ``b``."""
    up, down = _chain(a), _chain(b)
    shared = next((i for i, (x, y) in enumerate(zip(up, down)) if x is not y), min(len(up), len(down)))
    return up[shared:], down[shared:]


def _relative_pose(a: str, b: str, moving=None, angle: float = 0.0) -> np.ndarray:
    """``[4, 4]``: link ``b``'s pose in link ``a``'s frame, with the joint ``moving`` at ``angle`` and the rest at 0."""
    up, down = _path(a, b)
    to_a, to_b = np.eye(4), np.eye(4)
    for joint in up:
        to_a = to_a @ _joint_pose(joint, angle if joint is moving else 0.0)
    for joint in down:
        to_b = to_b @ _joint_pose(joint, angle if joint is moving else 0.0)
    return np.linalg.inv(to_a) @ to_b


# ---- The meshes -----------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _checked_mesh(path: Path, sha1: str) -> trimesh.Trimesh:
    found = hashlib.sha1(path.read_bytes()).hexdigest()
    if found != sha1:
        raise RuntimeError(f"{path} is not the mesh PROVENANCE.yml pins: its sha1 is {found}, the pinned one {sha1}")
    return trimesh.load_mesh(path)


def _visuals(link: str) -> list:
    """``link``'s visual meshes in its own frame, each sha1-checked against PROVENANCE.yml."""
    if not (MESHES / "meshes").is_dir():
        raise RuntimeError(
            f"The T2's meshes are not at {MESHES}: clone booster_assets at the commit PROVENANCE.yml names into "
            "~/booster_assets, or point the BOOSTER_ASSETS variable at a checkout.")
    pinned = yaml.safe_load((HERE / "PROVENANCE.yml").read_text())["not_copied"]
    meshes = []
    for visual in _root().find(f"link[@name='{link}']").findall("visual"):
        file = visual.find("geometry/mesh").get("filename")
        mesh = _checked_mesh(MESHES / file, pinned[file]["sha1"]).copy()
        meshes.append(mesh.apply_transform(_pose(visual)))
    return meshes


def link_mesh(name: str) -> trimesh.Trimesh:
    """Link ``name``'s visual meshes in its own frame, with those of the links fixed to it that hold no spheres of
    their own (a fingertip's pad, the trunk's logo): every link below it through fixed joints that is not in LINKS."""
    parts, queue = [], [(name, np.eye(4))]
    while queue:
        link, pose = queue.pop()
        parts += [mesh.apply_transform(pose) for mesh in _visuals(link)]
        queue += [(child, pose @ _joint_pose(joint)) for child, (parent, joint) in _parents().items()
                  if parent == link and joint.get("type") == "fixed" and child not in build.LINKS]
    return trimesh.util.concatenate(parts)


# ---- The measures ---------------------------------------------------------------------------------------------------

def _rows(spheres: list) -> np.ndarray:
    """``[S, 4]``: a link's spheres as x, y, z, radius."""
    return np.array([[*s["center"], s["radius"]] for s in spheres], dtype=float).reshape(-1, 4)


def _outside(points: np.ndarray, spheres: np.ndarray) -> np.ndarray:
    """``[P]``: how far each point is outside the nearest of ``spheres`` ``[S, 4]`` (negative inside; inf with none)."""
    if not len(spheres):
        return np.full(len(points), np.inf)
    return (np.linalg.norm(points[:, None] - spheres[None, :, :3], axis=-1) - spheres[None, :, 3]).min(axis=1)


def gap(points: np.ndarray, own: np.ndarray, neighbours: list) -> float:
    """How far the worst of ``points`` ``[P, 3]`` stands outside the spheres, in metres. A point is covered by one of
    its own link's spheres ``own`` ``[S, 4]``, or by a neighbouring link's, whose spheres come in the points' frame at
    each of the joint's angles (``[A, Sn, 4]`` per neighbour): a neighbour counts only as far as it covers the point
    at every angle."""
    out = _outside(points, own)
    for at_angles in neighbours:
        out = np.minimum(out, np.max([_outside(points, spheres) for spheres in at_angles], axis=0))
    return float(np.clip(out, 0.0, None).max())


def _placed(spheres: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return np.concatenate([spheres[:, :3] @ pose[:3, :3].T + pose[:3, 3], spheres[:, 3:]], axis=1)


def bare(spheres: dict) -> list:
    """The links that hold no spheres and so lean on their neighbours' (the neck, a shoulder housing, an ankle's first
    link): their gap is still measured. Every such body link counts, and a hand's links once that hand holds any
    sphere: a hand not fitted yet is not measured at all."""
    out = []
    for link in build.LINKS:
        side, _, name = link.partition("_")
        in_hand = side in build.SIDES and name in build.HAND
        if not spheres.get(link) and (not in_hand or any(spheres.get(f"{side}_{n}") for n in build.HAND)):
            out.append(link)
    return out


def link_gaps(spheres: dict, samples: int = 60000, seed: int = 0, angles: int = 21, links=None) -> dict:
    """``{link: gap in metres}`` for every link that holds spheres, and those that hold none and lean on their
    neighbours (``bare``; design 7.6). A link's neighbours are the sphere-holding links one joint away: their spheres are
    taken at ``angles`` values across that joint's range, or once across a fixed joint. The slab of each foot below
    the sole clearance is left out. ``links`` limits the answer to those links.

    A gap is the largest over ``samples`` seeded surface points, so it is a lower bound on the true one: with 60,000
    points another seed moves a large link's gap by a few tenths of a millimetre (6,000 read up to 1.7 mm low)."""
    holders = [link for link in build.LINKS if spheres.get(link)]
    gaps = {}
    for link in [k for k in [*holders, *bare(spheres)] if links is None or k in links]:
        points = np.asarray(trimesh.sample.sample_surface(link_mesh(link), samples, seed=seed)[0])
        if link.endswith(build.FOOT):
            points = points[points[:, 2] >= SOLE_Z + SOLE_CLEARANCE]
        neighbours = []
        for other in holders:
            moving = [j for j in (lambda up, down: [*up, *down])(*_path(link, other)) if j.get("type") != "fixed"]
            if other == link or len(moving) > 1:
                continue
            rows = _rows(spheres[other])
            if moving:
                limit = moving[0].find("limit")
                values = np.linspace(float(limit.get("lower")), float(limit.get("upper")), angles)
                neighbours.append([_placed(rows, _relative_pose(link, other, moving[0], a)) for a in values])
            else:
                neighbours.append([_placed(rows, _relative_pose(link, other))])
        gaps[link] = gap(points, _rows(spheres.get(link) or []), neighbours)
    return gaps


def bulge(link: str, spheres: np.ndarray, directions: int = 600) -> float:
    """How far the worst of a link's ``spheres`` ``[S, 4]`` sticks out past the link's outer shell, in metres (0 if
    none does). The shell is the mesh's convex hull: Booster's CAD meshes carry inner surfaces, so the distance to the
    nearest mesh surface would understate it."""
    hull = link_mesh(link).convex_hull
    i = np.arange(directions) + 0.5
    polar, turn = np.arccos(1 - 2 * i / directions), np.pi * (1 + 5 ** 0.5) * i
    unit = np.stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)], axis=1)
    worst = 0.0
    for *centre, radius in np.asarray(spheres, dtype=float).reshape(-1, 4):
        inside = trimesh.proximity.signed_distance(hull, np.array(centre) + radius * unit)  # positive inside
        worst = max(worst, float(-inside.min()))
    return worst


def overhang(vertices: np.ndarray, normal: np.ndarray, spheres: np.ndarray, cone: float = PAD_CONE,
             directions: int = 20000) -> float:
    """How far the worst of ``spheres`` ``[S, 4]`` stands outside the outer shell of ``vertices`` ``[V, 3]`` on the
    side ``normal`` looks at, in metres (0 if none does).

    An object presses on that side squarely or up to ``cone`` radians off. Seen from each such direction, the shell
    reaches as far as its furthest vertex and a sphere as far as its centre plus its radius; the overhang is the most
    a sphere passes the shell over those directions. So a sphere that sits in a hollow of the surface, below its rim,
    has none, and one that pokes past a slanted edge has some."""
    normal = normal / np.linalg.norm(normal)
    i = np.arange(directions) + 0.5
    polar, turn = np.arccos(1 - 2 * i / directions), np.pi * (1 + 5 ** 0.5) * i
    unit = np.stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)], axis=1)
    # The normal itself, the cone around it, and the cone's rim every half degree: a sphere beside a sharp edge passes
    # the shell most at the rim, and scattered directions alone read that up to a millimetre low.
    across = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    across /= np.linalg.norm(across)
    around = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
    rim = np.cos(cone) * normal + np.sin(cone) * (np.outer(np.cos(around), across)
                                                  + np.outer(np.sin(around), np.cross(normal, across)))
    looks = np.vstack([normal, rim, unit[unit @ normal >= np.cos(cone)]])
    spheres = np.asarray(spheres, dtype=float).reshape(-1, 4)
    past = spheres[:, :3] @ looks.T + spheres[:, 3:] - (vertices @ looks.T).max(axis=0)
    return float(max(past.max(), 0.0)) if len(spheres) else 0.0


def _pad_normal(link: str) -> np.ndarray:
    """The unit normal of a finger link's pad side, in its own frame: the way the link swings as its joint closes
    (a positive finger angle closes the hand), the joint's axis crossed with the link's length."""
    axis = np.array(build._floats(_parents()[link][1].find("axis").get("xyz")))
    length = link_mesh(link).bounding_box.centroid
    normal = np.cross(axis, length - (length @ axis) * axis / (axis @ axis))
    return normal / np.linalg.norm(normal)


def pad_overhang(spheres: dict) -> dict:
    """``{link: overhang in metres}`` on the side that closes on the object, for every sphere-holding finger link
    (thumb and finger, proximal and distal) and palm. The palm's inner face looks the way the index finger's pad does
    at the open hand. The wrist link and the thumb's metacarpal link have no such side."""
    out = {}
    for side in build.SIDES:
        normals = {f"{side}_{n}": _pad_normal(f"{side}_{n}") for n in build.HAND[3:]}
        index = f"{side}_index_proximal_link"
        normals[f"{side}_base_link"] = _relative_pose(f"{side}_base_link", index)[:3, :3] @ normals[index]
        for link, normal in normals.items():
            if spheres.get(link):
                shell = np.asarray(link_mesh(link).convex_hull.vertices)  # the shell's corners carry all its reach
                out[link] = overhang(shell, normal, _rows(spheres[link]))
    return out


# ---- Poses ----------------------------------------------------------------------------------------------------------

def link_pose(link: str, pose: dict) -> np.ndarray:
    """``[4, 4]``: ``link``'s pose in the trunk's frame at the joint angles ``pose`` (by joint name, the rest 0). A
    coupled finger joint follows its driving joint through the URDF's mimic tag."""
    out = np.eye(4)
    for joint in _chain(link):
        mimic = joint.find("mimic")
        if mimic is not None:
            angle = float(mimic.get("multiplier", 1)) * pose.get(mimic.get("joint"), 0.0) + float(mimic.get("offset", 0))
        else:
            angle = pose.get(joint.get("name"), 0.0)
        out = out @ _joint_pose(joint, angle)
    return out


# ---- The commands ---------------------------------------------------------------------------------------------------

def table(write: bool) -> None:
    """Print each link's sphere count, gap and bulge (how far its spheres stick out past its outer shell) for the
    generated sphere file; ``write`` records the gaps in coverage.yml."""
    spheres = yaml.safe_load((HERE / build.SPHERES_YML).read_text())["collision_spheres"]
    gaps = link_gaps(spheres)
    out = {link: bulge(link, _rows(rows)) for link, rows in spheres.items() if rows}
    print(f"{'link':30s} {'spheres':>7s} {'gap mm':>7s} {'bulge mm':>8s}")
    for link in [k for k in spheres if k in gaps]:
        print(f"{link:30s} {len(spheres[link]):7d} {gaps[link] * 1e3:7.1f} "
              + (f"{out[link] * 1e3:8.1f}" if link in out else f"{'-':>8s}"))
    hands = sum(len(spheres[f"left_{n}"]) for n in build.HAND)
    total = sum(map(len, spheres.values()))
    print(f"total {total} spheres: {total - 2 * hands} on the body, {hands} per hand; worst gap "
          f"{max(gaps.values()) * 1e3:.1f} mm ({max(gaps, key=gaps.get)})")
    if write:
        recorded = {link: float(np.ceil(value * 1e4 - 1e-6) / 10) for link, value in gaps.items()}
        (HERE / "coverage.yml").write_text(
            "# Written by sphere_tools.py --write: how far each link's CAD surface stands outside the spheres of\n"
            "# the approved layout, in mm, rounded up to 0.1 (sphere_tools.link_gaps). A later edit may not exceed it.\n"
            + yaml.safe_dump(recorded, sort_keys=False))


def main(argv=None) -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Print each link's sphere count, gap and bulge.")
    parser.add_argument("--write", action="store_true", help="record the gaps in coverage.yml")
    table(parser.parse_args(argv).write)


if __name__ == "__main__":
    main()
