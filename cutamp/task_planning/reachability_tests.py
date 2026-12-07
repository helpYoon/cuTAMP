"""What the plan search (``cutamp.task_planning.plan_search``) asks about sets of stances: whether the hand-reach map
reaches a pick or place target, and how far a pick or place reaches (:func:`reach_distance`). These are the paper's reachability tests that screen candidate stances (§III-A a), on the
stance-relative hand-reach map.

World geometry uses meters and radians, with left/right sole poses in that order.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from cutamp.task_planning.comfort import centre_distance, in_stance, low_centre, outside
from cutamp.task_planning.reachability import (
    ReachMap,
    _box_gaps_rows,
    yaw_rotation,
    stance_frame,
)
from cutamp.utils.common import file_version



def _tuples(rows):
    return tuple(tuple(float(v) for v in row) for row in rows)


def local_bounds(geometry):
    """cuRobo mesh bounds use the local object frame and include its scale."""
    if geometry is None:
        return None
    dims = getattr(geometry, "dims", None)
    if dims is not None:
        half = np.asarray(dims, dtype=float) / 2
        bounds = np.array([-half, half])
    elif callable(getattr(geometry, "get_trimesh_mesh", None)):
        bounds = np.asarray(geometry.get_trimesh_mesh().bounds, dtype=float)
    else:
        return None
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        return None
    return bounds


@dataclass(frozen=True)
class TargetRegion:
    """Upright world box; unknown center or extent leaves the estimate unresolved. ``spots`` are the half extents, in
    the box's own axes, of the rectangle about the center in which the object's middle can be: a point for a pick, for a
    place the surface less the object's smaller half width (the object may be turned)."""

    arm: str
    center: tuple | None
    size: tuple | None
    yaw: float = 0.0
    coarse: bool = False
    spots: tuple = (0.0, 0.0)

    @classmethod
    def pick(cls, arm, geometry):
        """Transform the object's local box once; a tilted box uses its world AABB."""
        bounds = local_bounds(geometry)
        pose = getattr(geometry, "pose", None)
        if bounds is None or pose is None:
            return cls(arm, None, None)
        pose = np.asarray(pose, dtype=float)
        rotation = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        center = rotation @ bounds.mean(axis=0) + pose[:3]
        size = bounds[1] - bounds[0]
        upright = np.allclose(rotation[2], (0, 0, 1), atol=1e-9, rtol=0)
        if upright:
            yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        else:
            size = np.abs(rotation) @ size
            yaw = 0.0
        solid = upright and getattr(geometry, "dims", None) is not None
        return cls(arm, center, size, yaw, coarse=not solid)

    @classmethod
    def place(cls, arm, geometry, surface):
        """Extrude a flat destination patch's top by the upright object's local height."""
        bounds = local_bounds(geometry)
        if bounds is None or surface is None:
            return cls(arm, None, None)
        patch = cls.pick(arm, surface)
        if patch.center is None or patch.coarse:
            # A mesh AABB or tilted plane does not establish a usable flat top.
            return cls(arm, None, None)
        height = bounds[1, 2] - bounds[0, 2]
        half = float((bounds[1, :2] - bounds[0, :2]).min()) / 2
        center = (*patch.center[:2], patch.center[2] + (patch.size[2] + height) / 2)
        return cls(
            arm,
            center,
            (*patch.size[:2], height),
            patch.yaw,
            coarse=getattr(geometry, "dims", None) is None,
            spots=tuple(max(float(side) / 2 - half, 0.0) for side in patch.size[:2]),
        )

    def __post_init__(self):
        if self.arm not in ("left", "right") or not np.isfinite(self.yaw):
            raise ValueError("expected a left/right arm and finite box yaw")
        for name in ("center", "size"):
            value = getattr(self, name)
            if value is None:
                continue
            v = np.asarray(value, dtype=float)
            if v.shape != (3,) or not np.isfinite(v).all() or (name == "size" and np.any(v <= 0)):
                raise ValueError(f"invalid target {name}")
            object.__setattr__(self, name, tuple(v))


def carried(pairs, local):
    """The point ``local`` (x, y) of the stance frame, at each of the sole pairs ``[k, 2, 3]``: ``[k, 2]``, world."""
    frame = stance_frame(pairs)
    return frame[:, :2] + local @ np.moveaxis(yaw_rotation(frame[:, 2]), -1, 0)


def _nearest_spots(pairs, target, comfort):
    """Per sole pair ``[k, 2, 3]``, in the pair's frame: the point of ``target``'s ``spots`` nearest the acting arm's
    standing shoulder ``[k, 2]``, and the one nearest its low pick spot (None where the region has no low part at the
    target's height). What the two measures of a reach are taken to."""
    turn = yaw_rotation(-target.yaw)
    centre = np.asarray(target.center[:2], dtype=float)

    def nearest(local):
        # ponytail: the box's point nearest the part's centre, not the nearest to the part; exact for a pick (a point)
        # and for a part that is a disc. Take the least over the box's edges if a place's charge must be exact.
        offset = np.clip((carried(pairs, np.asarray(local)) - centre) @ turn, -np.asarray(target.spots), target.spots)
        return in_stance(pairs, centre + offset @ turn.T)

    low = low_centre(comfort, target.arm, target.center[2])
    return nearest(comfort.shoulders[target.arm][:2]), None if low is None else nearest(low)


def reach_distances(pairs, target, comfort):
    """The metres a pick or place of ``target`` reaches from each of the sole pairs ``[k, 2, 3]``: ``[k]``. A pair's
    distance is horizontal, from the nearest centre of the comfort region at the target's height, where the standing
    robot has it on that pair (``comfort``, :class:`~cutamp.robots.model.ComfortReach`: the acting arm's shoulder, or
    low down the spot people pick over), to the nearest of the target's ``spots``. Without a comfort region or a
    target's box: ``None``."""
    if comfort is None or target.center is None:
        return None
    local, low = _nearest_spots(pairs, target, comfort)
    return centre_distance(comfort, target.arm, local, target.center[2], low=low)


def outside_distances(pairs, target, comfort):
    """The metres a pick or place of ``target`` is outside the comfort region from each of the sole pairs
    ``[k, 2, 3]``: ``[k]``, 0 where some spot of the target is inside (:func:`cutamp.task_planning.comfort.outside`).
    What the plan search charges a reach. Without a comfort region or a target's box: ``None``."""
    if comfort is None or target.center is None:
        return None
    local, low = _nearest_spots(pairs, target, comfort)
    return outside(comfort, target.arm, local, target.center[2], low=low)


def reach_distance(pairs, target, mask, comfort):
    """:func:`reach_distances` from the nearest of the pairs in ``mask`` (the ones the pick or place can be done
    from). Without a comfort region, a target's box or a pair in ``mask``: ``None``."""
    distances = reach_distances(pairs, target, comfort)
    return None if distances is None or not mask.any() else float(distances[mask].min())


class _HandIndex:
    """Index occupied nominal voxel centers; run exact cell-box geometry on a bounded candidate set."""

    def __init__(self, layers, voxel_size):
        self.voxel = voxel_size
        self._scaled = lru_cache()(self._scaled)
        self.layers = [layer for layer in layers if len(layer["ijk"])]
        if not self.layers:
            self.tree = None
            return
        cells = np.concatenate([layer["ijk"] for layer in self.layers])
        unique = np.unique(cells, axis=0)
        self.tree = cKDTree((unique + 0.5) * self.voxel)

    def within(self, centers, half, yaws):
        """Per row, whether some cell touches or overlaps the box (gap <= 1e-12)."""
        half_cell, limit = self.voxel / 2, 1e-12

        def passes(rows, cells):
            return _box_gaps_rows(self.tree.data[cells] - centers[rows], half, half_cell, yaws[rows]) <= limit

        # A cell within the limit has its centre this close to the upright box's centre in x, y and in z.
        r_xy = np.linalg.norm(half[:2]) + half_cell + limit
        r_z = half[2] + half_cell + limit
        tree, points = self._scaled(r_xy / r_z), centers * (1, 1, r_xy / r_z)
        # The cell deepest in the box's own proportions comes first: where one touches, it nearly always does.
        distance, seed = tree.query(points, p=np.inf, workers=-1)  # on every core: a search asks about 100 sets
        passed = passes(np.arange(len(centers)), seed)
        rest = np.flatnonzero(~passed & (distance <= r_xy))
        if len(rest):
            ids = tree.query_ball_point(points[rest], r_xy, p=np.inf, return_sorted=False, workers=-1)
            rows = np.repeat(rest, [len(i) for i in ids])
            passed[rows[passes(rows, np.concatenate(ids).astype(np.intp))]] = True
        return passed

    def _scaled(self, z_scale):
        return cKDTree(self.tree.data * (1, 1, z_scale))


class ReachabilityTests:
    """One immutable hand-reach map, shared by all queries in a planning run."""

    def __init__(self, atlas):
        meta = atlas.metadata
        if "home_soles" not in meta:
            raise ValueError("a transported map requires the nominal home_soles in its metadata")
        self.home = _tuples(meta["home_soles"])
        self.hands = {arm: _HandIndex(atlas.layers(self.home, arm), atlas.voxel_size) for arm in ("left", "right")}

    def _answers(self, target):
        """Whether the hand map has an answer for ``target``: it has a centre, a size and a non-empty map for its
        arm."""
        return target.center is not None and target.size is not None and self.hands[target.arm].tree is not None

    def allowed(self, pairs, target):
        """``(mask [k], answered)``: per sole pair, where ``answered``, whether the hand map reaches the target, else
        True. ``answered`` is whether the map has an answer for the target (:meth:`_answers`)."""
        pairs = np.asarray(pairs, dtype=np.float64)
        mask = np.ones(len(pairs), dtype=bool)
        answered = self._answers(target)
        if answered:
            mask &= self.reaches(pairs, target)
        return mask, answered

    def reaches(self, soles, target):
        """Per [n, 2, 3] sole pair, whether the hand map reaches the target: some mapped cell, carried to the pair's
        stance frame, touches or overlaps the target's box (gap <= 1e-12).

        The target must be one the map has an answer for (:meth:`_answers`).
        """
        soles = np.asarray(soles, dtype=np.float64)
        frame = stance_frame(soles)
        xy, yaw = frame[:, :2], frame[:, 2]
        center = np.asarray(target.center)
        local = np.empty((len(soles), 3))
        local[:, :2] = np.matmul((center[:2] - xy)[:, None], np.moveaxis(yaw_rotation(-yaw), -1, 0))[:, 0]
        local[:, 2] = center[2]
        return self.hands[target.arm].within(local, np.asarray(target.size) / 2, target.yaw - yaw)


def load_reachability_tests(model):
    """The run's :class:`ReachabilityTests` from ``model``'s hand reach map (``model.step.reach_map``), and a note on
    what was loaded. Kept in memory until the file changes. A missing map is not built here (about 4 minutes on the
    GPU): the error names the command that builds it."""
    version = file_version(model.step.reach_map)
    if version[1] is None:
        raise FileNotFoundError(f"Reach map is unavailable at {version[0]}; build it with "
                                f"python -B -m builders.reach_map.reach_map build --robot {model.robot}")
    return _step_tables(version)


@lru_cache(maxsize=4)
def _step_tables(map_version):
    path = Path(map_version[0])
    try:
        atlas = ReachMap.load(path)
    except (ValueError, KeyError, OSError) as e:
        raise ValueError(f"Reach map at {path} failed to load: {e}") from e
    return ReachabilityTests(atlas), {"map": str(path)}
