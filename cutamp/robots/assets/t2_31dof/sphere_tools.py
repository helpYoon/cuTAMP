"""Tools for fitting and checking the T2's collision spheres. Unlike ``build_planner_model.py`` these need Booster's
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
# The default pose with every finger's driving joints at 0.5 rad: a half-closed hand, to see the spheres follow.
CURL_POSE = {**DEFAULT_POSE, **{j: 0.5 for j in build.LOCK_JOINTS if "head" not in j}}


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

POSES = {"zero": {}, "default": DEFAULT_POSE, "curl": CURL_POSE}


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


def _source_spheres(path: Path) -> dict:
    """Every link's spheres from a hand-kept source file, as the generator would write them."""
    source = yaml.safe_load(Path(path).read_text()) or {}
    return build.mirror_spheres(source.get("collision_spheres") or {}, _root())


# ---- The commands ---------------------------------------------------------------------------------------------------

def draft(link: str, count) -> None:
    """Print cuRobo's own fit of ``count`` spheres to ``link`` as a block for t2_spheres_source.yml (GPU)."""
    if link.startswith("right_"):
        raise SystemExit("Draft the left link: the right side is its mirror.")
    from curobo.sphere_fit import SphereFitType, fit_spheres_to_mesh
    fit = fit_spheres_to_mesh(link_mesh(link), num_spheres=count, fit_type=SphereFitType.MORPHIT)
    print(f"  {link}:  # fitter")
    centres, radii = fit.centers.cpu().numpy().astype(float).round(4), fit.radii.cpu().numpy().astype(float).round(4)
    for centre, radius in zip((centres + 0.0).tolist(), radii.tolist()):  # cuRobo may return fewer than asked
        print(f"  - {{center: {centre}, radius: {radius}}}")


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
            "# Written by sphere_tools.py table --write: how far each link's CAD surface stands outside the spheres of\n"
            "# the approved layout, in mm, rounded up to 0.1 (sphere_tools.link_gaps). A later edit may not exceed it.\n"
            + yaml.safe_dump(recorded, sort_keys=False))


# Each group of views: the links its caption counts, and what that count is of.
_IN_VIEW = {
    "body": (build.LINKS, "on the robot"),
    "upper": ([*build.MIDLINE, *(f"left_{n}" for n in build.ARM)], "on the trunk, head, waist and one arm"),
    "legs": ([f"left_{n}" for n in (*build.LEG, build.FOOT)], "per leg"),
    "hand": ([f"left_{n}" for n in build.HAND], "per hand"),
}


def _below(link: str) -> set:
    """link and every link under it in the tree."""
    below, grew = {link}, True
    while grew:
        more = {child for child, (parent, _) in _parents().items() if parent in below} - below
        below, grew = below | more, bool(more)
    return below


def _drawn(views: str) -> set:
    """The links a group of views draws: a close-up leaves out what would stand in the way (at the default pose the
    palm faces the thigh)."""
    legs = _below("waist_pitch_link")
    return {"body": _below("trunk"), "upper": _below("trunk") - legs, "legs": legs,
            "hand": _below("left_wrist_pitch_link")}[views]


def _cameras(views: str, pose: dict, body: trimesh.Trimesh) -> list:
    """``[(name, eye, target, up, (width, height))]`` for a group of views."""
    up = np.array([0.0, 0.0, 1.0])
    if views in ("body", "upper"):
        mid, far = body.bounds.mean(axis=0), 2.8 * np.ptp(body.bounds[:, 2])
        size = (520, 760) if views == "body" else (620, 620)
        cameras = [("front", mid + [far, 0, 0], mid, up, size), ("left side", mid + [0, far, 0], mid, up, size)]
        return cameras + ([("back", mid - [far, 0, 0], mid, up, size)] if views == "upper" else [])
    if views == "legs":
        feet = np.array([link_pose(f"{s}_{build.FOOT}", pose)[:3, 3] for s in build.SIDES])
        hips = np.array([link_pose(f"{s}_hip_pitch_link", pose)[:3, 3] for s in build.SIDES])
        mid = (feet.mean(axis=0) + hips.mean(axis=0)) / 2
        foot = link_pose(f"left_{build.FOOT}", pose) @ [0.04, 0.0, 0.0, 1.0]
        return [("legs, front-left", mid + np.array([1.0, 0.8, 0.35]) * 1.9, mid, up, (640, 760)),
                ("left foot, side", foot[:3] + [0.0, 0.75, 0.05], foot[:3], up, (640, 420))]
    palm = link_pose("left_base_link", pose)
    tips = np.array([link_pose(f"left_{n}", pose)[:3, 3] for n in build.HAND[2:]])
    mid = (palm[:3, 3] + tips.mean(axis=0)) / 2
    along = palm[:3, :3] @ _relative_pose("left_base_link", "left_middle_proximal_link")[:3, 3]
    along /= np.linalg.norm(along)  # from the palm toward the fingers
    index = "left_index_proximal_link"
    inner = palm[:3, :3] @ _relative_pose("left_base_link", index)[:3, :3] @ _pad_normal(index)  # the palm's inner face
    return [("left hand, palm side", mid + 0.62 * inner, mid, along, (560, 560)),
            ("left hand, back", mid - 0.62 * inner, mid, along, (560, 560)),
            ("left hand, thumb side", mid + 0.62 * np.cross(inner, along), mid, along, (560, 560))]


def picture(out: Path, views: str, pose_name: str, sources: list, labels: list) -> None:
    """Write a sheet: one row per view, the robot alone in the first column and with each source file's spheres in the
    next ones, each captioned with its label, its sphere count for the links in view and their worst gap."""
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyrender
    from PIL import Image, ImageDraw, ImageFont

    pose = POSES[pose_name]
    columns = [(label, _source_spheres(path)) for path, label in zip(sources, labels)] or [
        ("current", _source_spheres(build.SOURCE))]
    drawn = _drawn(views)
    links = [e.get("name") for e in _root().findall("link") if e.get("name") in drawn]
    body = trimesh.util.concatenate([m.apply_transform(link_pose(k, pose)) for k in links for m in _visuals(k)])
    cameras = _cameras(views, pose, body)

    def cell(spheres, eye, target, up, size):
        scene = pyrender.Scene(bg_color=[255, 255, 255, 255], ambient_light=[0.3, 0.3, 0.3])
        grey = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.5, 0.52, 0.56, 1.0], metallicFactor=0.1,
                                                  roughnessFactor=0.8)
        scene.add(pyrender.Mesh.from_trimesh(body, material=grey, smooth=False))
        balls = [trimesh.creation.icosphere(subdivisions=3, radius=s["radius"]).apply_translation(
            (link_pose(link, pose) @ [*s["center"], 1.0])[:3]) for link, rows in (spheres or {}).items() if link in drawn
            for s in rows]
        if balls:
            blue = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.15, 0.45, 0.95, 0.4], alphaMode="BLEND",
                                                      metallicFactor=0.0, roughnessFactor=0.9)
            scene.add(pyrender.Mesh.from_trimesh(trimesh.util.concatenate(balls), material=blue))
        forward = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(forward, up) / np.linalg.norm(np.cross(forward, up))
        camera = np.eye(4)
        camera[:3, 0], camera[:3, 1], camera[:3, 2], camera[:3, 3] = right, np.cross(right, forward), -forward, eye
        scene.add(pyrender.PerspectiveCamera(yfov=np.radians(24), aspectRatio=size[0] / size[1]), pose=camera)
        scene.add(pyrender.DirectionalLight(intensity=2.2), pose=camera)
        renderer = pyrender.OffscreenRenderer(*size)
        try:
            return Image.fromarray(renderer.render(scene)[0])
        finally:
            renderer.delete()

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    head, width = 70, max(size[0] for *_, size in cameras)
    sheet = Image.new("RGB", ((len(columns) + 1) * width, head + sum(size[1] + 22 for *_, size in cameras)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), f"robot alone ({pose_name} pose)", fill="black", font=font)
    for i, (label, spheres) in enumerate(columns, start=1):
        shown, scope = _IN_VIEW[views]
        gaps = link_gaps(spheres, links=shown)
        count = sum(len(spheres.get(k, [])) for k in shown)
        draw.text((i * width + 8, 6), label, fill="black", font=font)
        draw.text((i * width + 8, 26), f"{count} spheres {scope}", fill="black", font=font)
        if gaps:
            worst = max(gaps, key=gaps.get)
            draw.text((i * width + 8, 46), f"worst gap in view {gaps[worst] * 1e3:.1f} mm ({worst})", fill="black",
                      font=font)
    top = head
    for name, eye, target, up, size in cameras:
        draw.text((8, top), name, fill="black", font=font)
        for i, spheres in enumerate([None, *(s for _, s in columns)]):
            sheet.paste(cell(spheres, eye, target, up, size), (i * width, top + 22))
        top += size[1] + 22
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"wrote {out}")


def view(port: int, pose_name: str) -> None:
    """Open cuRobo's Viser viewer on the generated robot file, at http://127.0.0.1:<port>: the robot's meshes and the
    spheres cuRobo itself places (GPU). Runs until interrupted."""
    import time

    from curobo._src.util.viser_visualizer import ViserVisualizer
    kinematics = yaml.safe_load((HERE / build.ROBOT_YML).read_text())["robot_cfg"]["kinematics"]
    kinematics["urdf_path"] = str(HERE / kinematics["urdf_path"])
    # The spheres go in as data: given a file name, cuRobo loads it too, but first warns "Collision spheres cannot be
    # loaded from a file", which reads as a failure.
    kinematics["collision_spheres"] = yaml.safe_load((HERE / kinematics["collision_spheres"]).read_text())[
        "collision_spheres"]
    kinematics["asset_root_path"] = str(MESHES)  # the viewer loads the URDF's meshes/... from here
    kinematics["mesh_link_names"] = []  # the viewer turns load_tool_frames_with_mesh on, which needs a list
    viewer = ViserVisualizer(content_path={"robot_cfg": {"kinematics": kinematics}}, connect_ip="127.0.0.1",
                             connect_port=port, add_control_frames=False, visualize_robot_spheres=True)
    import torch
    names = list(viewer.joint_names)
    viewer.set_joint_positions(torch.tensor([[POSES[pose_name].get(j, 0.0) for j in names]], device="cuda"), names)
    print(f"viewer at http://127.0.0.1:{port} (Ctrl-C to stop)", flush=True)
    while True:
        time.sleep(1.0)


def main(argv=None) -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("draft", help="print cuRobo's fit of one link as a source-file block (GPU)")
    p.add_argument("link")
    p.add_argument("--n", type=int, default=None, help="sphere count (default: cuRobo's own estimate)")
    p = commands.add_parser("table", help="print each link's count, gap and bulge")
    p.add_argument("--write", action="store_true", help="record the gaps in coverage.yml")
    p = commands.add_parser("picture", help="render the robot with and without spheres")
    p.add_argument("out", type=Path)
    p.add_argument("--views", choices=list(_IN_VIEW), required=True)
    p.add_argument("--pose", choices=list(POSES), default="default")
    p.add_argument("--source", type=Path, action="append", default=[], help="a source file to show (repeatable)")
    p.add_argument("--label", action="append", default=[], help="its caption (one per --source)")
    p = commands.add_parser("view", help="open cuRobo's viewer on the generated robot file (GPU)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--pose", choices=list(POSES), default="default")
    args = parser.parse_args(argv)
    if args.command == "draft":
        draft(args.link, args.n)
    elif args.command == "table":
        table(args.write)
    elif args.command == "picture":
        if len(args.label) != len(args.source):
            parser.error("give one --label per --source")
        picture(args.out, args.views, args.pose, args.source, args.label)
    else:
        view(args.port, args.pose)


if __name__ == "__main__":
    main()
