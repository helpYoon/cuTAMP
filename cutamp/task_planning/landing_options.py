"""What the plan search (``cutamp.task_planning.plan_search``) asks about a stance: the step menu, the hand-reach
map's distance to a pick or place target (the reach miss), and whether a sole stands on a pick object.

World geometry uses meters and radians, with left/right sole poses in that order.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from cutamp.task_planning.reachability import (
    COMMANDS,
    ReachMap,
    _box_gaps_rows,
    _rectangle_separation,
    _rot,
    canonical_stance,
    stance_frame,
)
from cutamp.utils.common import file_version


def _tuples(rows):
    return tuple(tuple(float(v) for v in row) for row in rows)


def _local_bounds(geometry):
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
    """Upright world box; unknown center or extent leaves the estimate unresolved."""

    arm: str
    center: tuple | None
    size: tuple | None
    yaw: float = 0.0
    solid_pick: bool = False
    coarse: bool = False

    @classmethod
    def pick(cls, arm, geometry):
        """Transform the object's local box once; a tilted box uses its world AABB."""
        bounds = _local_bounds(geometry)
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
        return cls(arm, center, size, yaw, solid_pick=solid, coarse=not solid)

    @classmethod
    def place(cls, arm, geometry, surface):
        """Extrude a flat destination patch's top by the upright object's local height."""
        bounds = _local_bounds(geometry)
        if bounds is None or surface is None:
            return cls(arm, None, None)
        patch = cls.pick(arm, surface)
        if patch.center is None or patch.coarse:
            # A mesh AABB or tilted plane does not establish a usable flat top.
            return cls(arm, None, None)
        height = bounds[1, 2] - bounds[0, 2]
        center = (*patch.center[:2], patch.center[2] + (patch.size[2] + height) / 2)
        return cls(
            arm,
            center,
            (*patch.size[:2], height),
            patch.yaw,
            coarse=getattr(geometry, "dims", None) is None,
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


class _HandIndex:
    """Index occupied nominal voxel centers; run exact cell-box geometry on a bounded candidate set."""

    def __init__(self, layers, voxel_size):
        self.voxel = voxel_size
        # Distinct sole pairs can put the same target at exactly the same hand-map coordinates.
        self.nearest = lru_cache(maxsize=2048)(self.nearest)
        self._scaled = lru_cache()(self._scaled)
        self.layers = [layer for layer in layers if len(layer["ijk"])]
        if not self.layers:
            self.tree = None
            return
        cells = np.concatenate([layer["ijk"] for layer in self.layers])
        unique = np.unique(cells, axis=0)
        self.tree = cKDTree((unique + 0.5) * self.voxel)

    def nearest(self, center, half, yaw):
        if self.tree is None:
            return None
        half_cell = self.voxel / 2
        _, seed = self.tree.query(center)
        (upper,) = _box_gaps_rows(self.tree.data[seed : seed + 1] - center, half, half_cell, np.full(1, yaw))
        # Triangular inequality about the two centers. Cells outside this ball
        # cannot improve on the initially found cell-to-box distance.
        gap = upper
        if upper > 1e-12:
            radius = np.linalg.norm(half) + np.sqrt(3) * half_cell + upper + 1e-12
            ids = self.tree.query_ball_point(center, radius, return_sorted=True)
            gaps = _box_gaps_rows(self.tree.data[ids] - center, half, half_cell, np.full(len(ids), yaw))
            gap = float(gaps.min())
        return 0.0 if gap <= 1e-12 else gap

    def within(self, centers, half, yaws):
        """Per row, whether some cell touches the box (gap <= 1e-12): ``nearest``'s answer without its minimum."""
        half_cell, limit = self.voxel / 2, 1e-12

        def passes(rows, cells):
            return _box_gaps_rows(self.tree.data[cells] - centers[rows], half, half_cell, yaws[rows]) <= limit

        _, seed = self.tree.query(centers)
        passed = passes(np.arange(len(centers)), seed)
        rest = np.flatnonzero(~passed)
        if len(rest):
            # A cell within the limit has its centre this close to the upright box's centre in x, y and in z.
            r_xy = np.linalg.norm(half[:2]) + half_cell + limit
            r_z = half[2] + half_cell + limit
            ids = self._scaled(r_xy / r_z).query_ball_point(
                centers[rest] * (1, 1, r_xy / r_z), r_xy, p=np.inf, return_sorted=False
            )
            rows = np.repeat(rest, [len(i) for i in ids])
            if len(rows):
                passed[rows[passes(rows, np.concatenate(ids).astype(np.intp))]] = True
        return passed

    def _scaled(self, z_scale):
        return cKDTree(self.tree.data * (1, 1, z_scale))


class LandingOptions:
    """One immutable map and menu shared by all queries in a planning run."""

    def __init__(self, atlas):
        meta = atlas.metadata
        if "home_soles" not in meta:
            raise ValueError("a transported map requires the nominal home_soles in its metadata")
        self.home = _tuples(meta["home_soles"])
        self.sole_half = np.asarray(meta["sole_box_m"], dtype=float) / 2
        self.foot_height = float(meta["foot_height_m"])
        self.hands = {arm: _HandIndex(atlas.layers(self.home, arm), atlas.voxel_size) for arm in ("left", "right")}
        if self.sole_half.shape != (2,) or not np.isfinite(self.sole_half).all() or (self.sole_half <= 0).any():
            raise ValueError("invalid sole footprint")
        template = _tuples(COMMANDS)
        #: The step menu per swing foot: the commands as given for the left, mirrored (x, -y, -yaw) for the right.
        self.commands = {"L": template, "R": tuple((x, -y, -yaw) for x, y, yaw in template)}

    def reach_miss(self, target, feet):
        """Metres between ``target`` and the hand-reach map of its arm, carried to the stance ``feet``: 0 when the map
        reaches it, ``None`` when the map has no answer (unknown bounds, or no map for that arm)."""
        if target.center is None or target.size is None:
            return None
        center, half = np.asarray(target.center), tuple(np.asarray(target.size) / 2)
        _, frame = canonical_stance(feet)
        local = (*((center[:2] - frame[:2]) @ _rot(-frame[2])), center[2])
        return self.hands[target.arm].nearest(local, half, target.yaw - frame[2])

    def blocked_feet(self, soles, target):
        """Soles known to overlap a solid pick object within the physical sole height band."""
        if not target.solid_pick or target.center is None or target.size is None:
            return ()
        half = np.asarray(target.size) / 2
        if target.center[2] - half[2] >= self.foot_height or target.center[2] + half[2] <= 0:
            return ()
        poses = np.asarray(soles)
        xy = (poses[:, :2] - target.center[:2]) @ _rot(-target.yaw)
        return tuple(
            side
            for side, offset, yaw in zip("LR", xy, poses[:, 2])
            if _rectangle_separation(offset, half[:2], self.sole_half, yaw - target.yaw) < -1e-12
        )

    def blocked(self, pairs, target):
        """Per [k, 2, 3] sole pair (array or tensor), whether :meth:`blocked_feet` names a sole."""
        pairs = np.asarray(pairs, dtype=np.float64)
        if not target.solid_pick or target.center is None or target.size is None:
            return np.zeros(len(pairs), dtype=bool)
        half = np.asarray(target.size) / 2
        if target.center[2] - half[2] >= self.foot_height or target.center[2] + half[2] <= 0:
            return np.zeros(len(pairs), dtype=bool)
        offset = np.matmul(pairs[..., :2] - np.asarray(target.center[:2]), _rot(-target.yaw))
        yaw = pairs[..., 2] - target.yaw
        c, s = np.cos(yaw), np.sin(yaw)
        eye = np.broadcast_to(np.eye(2), (*yaw.shape, 2, 2))
        axes = np.concatenate((eye, np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), -2)), -2)
        back = np.stack((np.stack((c, -s), -1), np.stack((s, c), -1)), -2)  # _rot(-yaw) per sole
        extent = np.abs(axes) @ half[:2] + np.abs(axes @ back) @ self.sole_half
        gap = np.max(np.abs(axes @ offset[..., None])[..., 0] - extent, axis=-1)
        return (gap < -1e-12).any(axis=-1)

    def allowed(self, pairs, target, pick: bool):
        """``(mask [k], answered)``: per sole pair, no sole on the pick object (a pick only) and, where ``answered``,
        the hand map reaches the target. ``answered`` is False without a centre, a size and a map for the arm."""
        pairs = np.asarray(pairs, dtype=np.float64)
        mask = ~self.blocked(pairs, target) if pick else np.ones(len(pairs), dtype=bool)
        answered = target.center is not None and target.size is not None and self.hands[target.arm].tree is not None
        if answered:
            mask &= self.reaches(pairs, target)
        return mask, answered

    def reaches(self, soles, target):
        """Per [n, 2, 3] sole pair, whether :meth:`reach_miss` is 0: the hand map reaches the target (gap <= 1e-12).

        The target needs a centre, a size and a non-empty map for its arm.
        """
        soles = np.asarray(soles, dtype=np.float64)
        frame = stance_frame(soles)
        xy, yaw = frame[:, :2], frame[:, 2]
        center = np.asarray(target.center)
        local = np.empty((len(soles), 3))
        local[:, :2] = np.matmul((center[:2] - xy)[:, None], np.moveaxis(_rot(-yaw), -1, 0))[:, 0]
        local[:, 2] = center[2]
        return self.hands[target.arm].within(local, np.asarray(target.size) / 2, target.yaw - yaw)


def load_landing_options():
    """The run's :class:`LandingOptions` from the shipped hand reach map (``REACH_MAP``), and a note on what was
    loaded. Kept in memory until the file changes."""
    # Read at call time, so a test can point it at another file.
    from cutamp.task_planning.reachability import REACH_MAP

    return _step_tables(file_version(REACH_MAP))


@lru_cache(maxsize=4)
def _step_tables(map_version):
    path = Path(map_version[0])
    if map_version[1] is None:
        raise FileNotFoundError(f"Reach map is unavailable at {path}")
    try:
        atlas = ReachMap.load(path)
    except (ValueError, KeyError, OSError) as e:
        raise ValueError(f"Reach map at {path} failed to load: {e}") from e
    return LandingOptions(atlas), {"map": str(path)}
