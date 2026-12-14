"""Tools that measure how well the T2's collision spheres fit Booster's meshes."""

import functools
import hashlib
import os
from pathlib import Path

import numpy as np
import trimesh
import yaml

from builders.robot_model import build_t2 as build

MESHES = Path(os.environ.get("BOOSTER_ASSETS", "~/booster_assets")).expanduser() / "robots" / "T2" / "T2_31dof_Revo2Hand"

# How far the foot spheres stay above the sole, so a planted or landing foot's never meet the floor.
SOLE_CLEARANCE = 0.005 + 0.05 * build.FOOT_BOX[0] / 2  # m
# How far a sphere may stick out on the side of a finger or the palm that closes on the object.
PAD_LIMIT = 0.0025  # m
# The angle off a pad's or palm's inner-face normal within which an object may press on it.
PAD_CONE = np.radians(30.0)


@functools.lru_cache(maxsize=None)
def _root():
    return build.build_urdf()


@functools.lru_cache(maxsize=None)
def _parents() -> dict:
    return build._parents(_root())


def _pose(element) -> np.ndarray:
    """Return the ``[4, 4]`` pose of an element's ``origin`` child, the identity without one."""
    pose = np.eye(4)
    origin = element.find("origin")
    if origin is not None:
        pose[:3, :3] = build._origin_rotation(element)
        pose[:3, 3] = build._floats(origin.get("xyz", "0 0 0"))
    return pose


def _joint_pose(joint, angle: float = 0.0) -> np.ndarray:
    """Return the child link's ``[4, 4]`` pose in the parent link's frame with the joint at ``angle``."""
    pose = _pose(joint)
    if joint.get("type") != "fixed" and angle:
        axis = np.array(build._floats(joint.find("axis").get("xyz")))
        pose = pose @ trimesh.transformations.rotation_matrix(angle, axis / np.linalg.norm(axis))
    return pose


def _chain(link: str) -> list:
    """Return the joints from the root down to ``link``."""
    joints = []
    while link in _parents():
        link, joint = _parents()[link]
        joints.append(joint)
    return joints[::-1]


def _path(a: str, b: str) -> tuple:
    """Return the joints from link ``a`` up to the two links' common ancestor, and from there down to ``b``."""
    up, down = _chain(a), _chain(b)
    shared = next((i for i, (x, y) in enumerate(zip(up, down)) if x is not y), min(len(up), len(down)))
    return up[shared:], down[shared:]


def _relative_pose(a: str, b: str, moving=None, angle: float = 0.0) -> np.ndarray:
    """Return link ``b``'s ``[4, 4]`` pose in link ``a``'s frame with joint ``moving`` at ``angle``, the rest at 0."""
    up, down = _path(a, b)
    to_a, to_b = np.eye(4), np.eye(4)
    for joint in up:
        to_a = to_a @ _joint_pose(joint, angle if joint is moving else 0.0)
    for joint in down:
        to_b = to_b @ _joint_pose(joint, angle if joint is moving else 0.0)
    return np.linalg.inv(to_a) @ to_b


@functools.lru_cache(maxsize=None)
def _checked_mesh(path: Path, sha1: str) -> trimesh.Trimesh:
    found = hashlib.sha1(path.read_bytes()).hexdigest()
    if found != sha1:
        raise RuntimeError(f"{path} is not the mesh PROVENANCE.yml pins: its sha1 is {found}, the pinned one {sha1}")
    return trimesh.load_mesh(path)


def _visuals(link: str) -> list:
    """Return ``link``'s visual meshes in its own frame, each sha1-checked against PROVENANCE.yml."""
    if not (MESHES / "meshes").is_dir():
        raise RuntimeError(
            f"The T2's meshes are not at {MESHES}: clone booster_assets at the commit PROVENANCE.yml names into "
            "~/booster_assets, or point the BOOSTER_ASSETS variable at a checkout.")
    pinned = yaml.safe_load((build.INPUTS / "PROVENANCE.yml").read_text())["not_copied"]
    meshes = []
    for visual in _root().find(f"link[@name='{link}']").findall("visual"):
        file = visual.find("geometry/mesh").get("filename")
        mesh = _checked_mesh(MESHES / file, pinned[file]["sha1"]).copy()
        meshes.append(mesh.apply_transform(_pose(visual)))
    return meshes


def link_mesh(name: str) -> trimesh.Trimesh:
    """Return link ``name``'s visual meshes in its frame, with those of the sphere-less links fixed below it."""
    parts, queue = [], [(name, np.eye(4))]
    while queue:
        link, pose = queue.pop()
        parts += [mesh.apply_transform(pose) for mesh in _visuals(link)]
        queue += [(child, pose @ _joint_pose(joint)) for child, (parent, joint) in _parents().items()
                  if parent == link and joint.get("type") == "fixed" and child not in build.LINKS]
    return trimesh.util.concatenate(parts)


def _rows(spheres: list) -> np.ndarray:
    """Return a link's spheres as ``[S, 4]`` rows of x, y, z, radius."""
    return np.array([[*s["center"], s["radius"]] for s in spheres], dtype=float).reshape(-1, 4)


def _outside(points: np.ndarray, spheres: np.ndarray) -> np.ndarray:
    """Return how far each point is outside the nearest of ``spheres``, negative inside and infinite with none."""
    if not len(spheres):
        return np.full(len(points), np.inf)
    return (np.linalg.norm(points[:, None] - spheres[None, :, :3], axis=-1) - spheres[None, :, 3]).min(axis=1)


def gap(points: np.ndarray, own: np.ndarray, neighbours: list) -> float:
    """Return how far the worst of ``points`` stands outside its own and its neighbours' spheres, in metres."""
    out = _outside(points, own)
    for at_angles in neighbours:
        out = np.minimum(out, np.max([_outside(points, spheres) for spheres in at_angles], axis=0))
    return float(np.clip(out, 0.0, None).max())


def _placed(spheres: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return np.concatenate([spheres[:, :3] @ pose[:3, :3].T + pose[:3, 3], spheres[:, 3:]], axis=1)


def bare(spheres: dict) -> list:
    """Return the links that hold no spheres but whose gap is still measured against their neighbours'."""
    out = []
    for link in build.LINKS:
        side, _, name = link.partition("_")
        in_hand = side in build.SIDES and name in build.HAND
        if not spheres.get(link) and (not in_hand or any(spheres.get(f"{side}_{n}") for n in build.HAND)):
            out.append(link)
    return out


def link_gaps(spheres: dict) -> dict:
    """Return the gap in metres of every sphere-holding or ``bare`` link, measured over a seeded surface sample."""
    holders = [link for link in build.LINKS if spheres.get(link)]
    gaps = {}
    for link in [*holders, *bare(spheres)]:
        points = np.asarray(trimesh.sample.sample_surface(link_mesh(link), 60000, seed=0)[0])
        if link.endswith(build.FOOT):
            points = points[points[:, 2] >= build.SOLE_OFFSET[2] + SOLE_CLEARANCE]
        neighbours = []
        for other in holders:
            moving = [j for j in (lambda up, down: [*up, *down])(*_path(link, other)) if j.get("type") != "fixed"]
            if other == link or len(moving) > 1:
                continue
            rows = _rows(spheres[other])
            if moving:
                limit = moving[0].find("limit")
                values = np.linspace(float(limit.get("lower")), float(limit.get("upper")), 21)
                neighbours.append([_placed(rows, _relative_pose(link, other, moving[0], a)) for a in values])
            else:
                neighbours.append([_placed(rows, _relative_pose(link, other))])
        gaps[link] = gap(points, _rows(spheres.get(link) or []), neighbours)
    return gaps


def bulge(link: str, spheres: np.ndarray) -> float:
    """Return how far the worst of a link's ``spheres`` sticks out past the link's convex hull, in metres."""
    hull = link_mesh(link).convex_hull
    i = np.arange(600) + 0.5
    polar, turn = np.arccos(1 - 2 * i / 600), np.pi * (1 + 5 ** 0.5) * i
    unit = np.stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)], axis=1)
    worst = 0.0
    for *centre, radius in np.asarray(spheres, dtype=float).reshape(-1, 4):
        inside = trimesh.proximity.signed_distance(hull, np.array(centre) + radius * unit)  # positive inside
        worst = max(worst, float(-inside.min()))
    return worst


def overhang(vertices: np.ndarray, normal: np.ndarray, spheres: np.ndarray) -> float:
    """Return how far the worst of ``spheres`` passes ``vertices``' shell within PAD_CONE of ``normal``, in metres."""
    normal, cone = normal / np.linalg.norm(normal), PAD_CONE
    i = np.arange(20000) + 0.5
    polar, turn = np.arccos(1 - 2 * i / 20000), np.pi * (1 + 5 ** 0.5) * i
    unit = np.stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)], axis=1)
    # the look directions: the normal, the cone's rim every half degree and scattered directions inside the cone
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
    """Return the unit normal of a finger link's pad side in its frame, the way the link swings as it closes."""
    axis = np.array(build._floats(_parents()[link][1].find("axis").get("xyz")))
    length = link_mesh(link).bounding_box.centroid
    normal = np.cross(axis, length - (length @ axis) * axis / (axis @ axis))
    return normal / np.linalg.norm(normal)


def pad_overhang(spheres: dict) -> dict:
    """Return each sphere-holding finger and palm link's overhang in metres on the side that closes on the object."""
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


def link_pose(link: str, pose: dict) -> np.ndarray:
    """Return ``link``'s ``[4, 4]`` pose in the trunk's frame at the joint angles ``pose``, with mimic joints."""
    out = np.eye(4)
    for joint in _chain(link):
        mimic = joint.find("mimic")
        if mimic is not None:
            angle = float(mimic.get("multiplier", 1)) * pose.get(mimic.get("joint"), 0.0) + float(mimic.get("offset", 0))
        else:
            angle = pose.get(joint.get("name"), 0.0)
        out = out @ _joint_pose(joint, angle)
    return out


def table(write: bool) -> None:
    """Print each link's sphere count, gap and bulge for the generated sphere file, and record the gaps if ``write``."""
    spheres = yaml.safe_load((build.ASSETS / build.SPHERES_YML).read_text())["collision_spheres"]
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
        build.COVERAGE.write_text(
            "# Written by sphere_tools.py --write: how far each link's CAD surface stands outside the spheres of\n"
            "# the approved layout, in mm, rounded up to 0.1 (sphere_tools.link_gaps). A later edit may not exceed it.\n"
            + yaml.safe_dump(recorded, sort_keys=False))


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Print each link's sphere count, gap and bulge.")
    parser.add_argument("--write", action="store_true", help="record the gaps in coverage.yml")
    table(parser.parse_args().write)


if __name__ == "__main__":
    main()
