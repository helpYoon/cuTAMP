"""The reachability tests the plan search asks of sets of stances: whether the hand-reach map reaches a target,
and how far a pick or place reaches."""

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
    """The ``[2, 3]`` local-frame bounds of a cuRobo geometry, scale included, or None where unknown."""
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
    """An upright world box a pick or place reaches for, with None centre and size where unknown."""

    arm: str
    center: tuple | None
    size: tuple | None
    yaw: float = 0.0
    coarse: bool = False  # whether the box only bounds the object, as for a mesh or a tilted box
    spots: tuple = (0.0, 0.0)  # half extents, in the box's axes, of the rectangle the object's middle can lie in

    @classmethod
    def pick(cls, arm, geometry):
        """The target box of picking ``geometry`` with ``arm``, its world bounding box if tilted."""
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
        """The target box of placing ``geometry`` on ``surface``, the surface's top extruded by the object's height."""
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
    """The world ``[k, 2]`` positions of the stance-frame point ``local`` at each of the sole pairs ``[k, 2, 3]``."""
    frame = stance_frame(pairs)
    return frame[:, :2] + local @ np.moveaxis(yaw_rotation(frame[:, 2]), -1, 0)


def _nearest_spots(pairs, target, comfort):
    """Per sole pair ``[k, 2, 3]``, the stance-frame points of ``target``'s spots nearest the acting shoulder and
    nearest the low pick spot, the latter None where there is no low part."""
    turn = yaw_rotation(-target.yaw)
    centre = np.asarray(target.center[:2], dtype=float)

    def nearest(local):
        # ponytail: measures to the box point nearest the part's centre, not the point nearest the part itself.
        offset = np.clip((carried(pairs, np.asarray(local)) - centre) @ turn, -np.asarray(target.spots), target.spots)
        return in_stance(pairs, centre + offset @ turn.T)

    low = low_centre(comfort, target.arm, target.center[2])
    return nearest(comfort.shoulders[target.arm][:2]), None if low is None else nearest(low)


def reach_distances(pairs, target, comfort):
    """The ``[k]`` horizontal metres from the comfort region's nearest centre on each sole pair to the nearest of
    ``target``'s spots, or None without a box."""
    if target.center is None:
        return None
    local, low = _nearest_spots(pairs, target, comfort)
    return centre_distance(comfort, target.arm, local, target.center[2], low=low)


def outside_distances(pairs, target, comfort):
    """The ``[k]`` metres ``target`` lies outside the comfort region from each sole pair, 0 where some spot is inside,
    or None without a box."""
    if target.center is None:
        return None
    local, low = _nearest_spots(pairs, target, comfort)
    return outside(comfort, target.arm, local, target.center[2], low=low)


def reach_distance(pairs, target, mask, comfort):
    """:func:`reach_distances` from the nearest pair in ``mask``, or None without a box or a pair in ``mask``."""
    distances = reach_distances(pairs, target, comfort)
    return None if distances is None or not mask.any() else float(distances[mask].min())


class _HandIndex:
    """A k-d tree of one arm's occupied cell centres that tests boxes against the cells exactly."""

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
        """Per row, whether some cell touches or overlaps the box of half extents ``half`` at ``centers``, turned by
        ``yaws``."""
        half_cell, limit = self.voxel / 2, 1e-12

        def passes(rows, cells):
            return _box_gaps_rows(self.tree.data[cells] - centers[rows], half, half_cell, yaws[rows]) <= limit

        # A cell within the limit has its centre this close to the upright box's centre in x, y and in z.
        r_xy = np.linalg.norm(half[:2]) + half_cell + limit
        r_z = half[2] + half_cell + limit
        tree, points = self._scaled(r_xy / r_z), centers * (1, 1, r_xy / r_z)
        # each row's nearest cell in the box's proportions, tested first
        distance, seed = tree.query(points, p=np.inf, workers=-1)
        passed = passes(np.arange(len(centers)), seed)
        rest = np.flatnonzero(~passed & (distance <= r_xy))
        if len(rest):
            ids = tree.query_ball_point(points[rest], r_xy, p=np.inf, return_sorted=False, workers=-1)
            rows = np.repeat(rest, [len(i) for i in ids])
            passed[rows[passes(rows, np.concatenate(ids).astype(np.intp))]] = True
        return passed

    def _scaled(self, z_scale):
        """The tree of the cell centres with z scaled by ``z_scale``."""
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
        """Whether the hand map can answer for ``target``, which needs its box and a non-empty map for its arm."""
        return target.center is not None and target.size is not None and self.hands[target.arm].tree is not None

    def allowed(self, pairs, target):
        """The per-pair mask of where the hand map reaches ``target``, all True where it cannot answer, and whether it
        could."""
        pairs = np.asarray(pairs, dtype=np.float64)
        mask = np.ones(len(pairs), dtype=bool)
        answered = self._answers(target)
        if answered:
            mask &= self.reaches(pairs, target)
        return mask, answered

    def reaches(self, soles, target):
        """Per ``[n, 2, 3]`` sole pair, whether some mapped cell in its stance frame touches ``target``'s box."""
        soles = np.asarray(soles, dtype=np.float64)
        center = np.asarray(target.center)
        local = np.empty((len(soles), 3))
        local[:, :2] = in_stance(soles, center[:2])
        local[:, 2] = center[2]
        return self.hands[target.arm].within(local, np.asarray(target.size) / 2, target.yaw - stance_frame(soles)[:, 2])


def load_reachability_tests(model):
    """The run's :class:`ReachabilityTests` from ``model``'s hand-reach map, cached until the file changes, and a
    note of what was loaded."""
    version = file_version(model.step.reach_map)
    if version[1] is None:
        raise FileNotFoundError(f"Reach map is unavailable at {version[0]}; build it with "
                                "python -B -m builders.reach_map.reach_map build")
    return _step_tables(version)


@lru_cache(maxsize=4)
def _step_tables(map_version):
    path = Path(map_version[0])
    try:
        atlas = ReachMap.load(path)
    except (ValueError, KeyError, OSError) as e:
        raise ValueError(f"Reach map at {path} failed to load: {e}") from e
    return ReachabilityTests(atlas), {"map": str(path)}
