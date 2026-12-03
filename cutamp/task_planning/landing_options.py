"""What the plan search (``cutamp.task_planning.plan_search``) asks about sets of stances: whether the hand-reach
map reaches a pick or place target, whether a sole stands on a pick object, and which stances a pick or place keeps
inside the comfort line (:func:`comfortable`). A robot that cannot step has no map, and is not asked the first
(:class:`StandingOptions`).

World geometry uses meters and radians, with left/right sole poses in that order.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from cutamp.task_planning.reachability import (
    ReachMap,
    _box_gaps_rows,
    _rot,
    stance_frame,
)
from cutamp.utils.common import file_version

if TYPE_CHECKING:
    from cutamp.robots.model import RobotModel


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
    """Upright world box; unknown center or extent leaves the estimate unresolved. ``spots`` are the half extents, in
    the box's own axes, of the rectangle about the center in which the object's middle can be: a point for a pick, for a
    place the surface less the object's smaller half width (the object may be turned)."""

    arm: str
    center: tuple | None
    size: tuple | None
    yaw: float = 0.0
    solid_pick: bool = False
    coarse: bool = False
    spots: tuple = (0.0, 0.0)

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
    return frame[:, :2] + local @ np.moveaxis(_rot(frame[:, 2]), -1, 0)


def comfortable(pairs, target, mask, comfort):
    """``(mask [k], distance)``: which of the sole pairs ``[k, 2, 3]`` a pick or place of ``target`` keeps, of those in
    ``mask``, the ones it can be done from, and the metres it then reaches. A pair's distance is horizontal, from the
    acting arm's shoulder, where the standing robot has it on that pair, to the nearest of the target's ``spots``. Where
    some are inside the comfort line (``comfort``, :class:`~cutamp.robots.model.ComfortReach`), only those are kept,
    else all of them; the distance is the smallest of those kept. Without a line, a target's box or a pair in ``mask``:
    ``mask`` and ``None``."""
    if comfort is None or target.center is None or not mask.any():
        return mask, None
    offset = (carried(pairs, np.asarray(comfort.shoulders[target.arm])) - target.center[:2]) @ _rot(-target.yaw)
    distance = np.linalg.norm(np.maximum(np.abs(offset) - target.spots, 0.0), axis=1)
    near = mask & (distance <= comfort.metres)
    kept = near if near.any() else mask
    return kept, float(distance[kept].min())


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
        distance, seed = tree.query(points, p=np.inf)
        passed = passes(np.arange(len(centers)), seed)
        rest = np.flatnonzero(~passed & (distance <= r_xy))
        if len(rest):
            ids = tree.query_ball_point(points[rest], r_xy, p=np.inf, return_sorted=False)
            rows = np.repeat(rest, [len(i) for i in ids])
            passed[rows[passes(rows, np.concatenate(ids).astype(np.intp))]] = True
        return passed

    def _scaled(self, z_scale):
        return cKDTree(self.tree.data * (1, 1, z_scale))


class _SoleRule:
    """The rule for a sole on a pick object, on the footprint ``sole_half`` (``[2]``, half the sole box, metres) and
    the sole's height band, ``foot_height`` (metres), which a subclass sets."""

    def _sole_gaps(self, pairs, target):
        """Per [k, 2, 3] sole pair, each sole's largest separating-axis gap ``[k, 2]`` to the solid pick object's
        upright box in the plane (negative where they overlap), or ``None`` where no rule applies: the target is not a
        solid pick, has no centre or size, or lies outside the sole's height band."""
        half = None if target.size is None else np.asarray(target.size) / 2
        if (not target.solid_pick or target.center is None or half is None
                or target.center[2] - half[2] >= self.foot_height or target.center[2] + half[2] <= 0):
            return None
        offset = np.matmul(pairs[..., :2] - np.asarray(target.center[:2]), _rot(-target.yaw))
        yaw = pairs[..., 2] - target.yaw
        c, s = np.cos(yaw), np.sin(yaw)
        eye = np.broadcast_to(np.eye(2), (*yaw.shape, 2, 2))
        axes = np.concatenate((eye, np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), -2)), -2)
        back = np.stack((np.stack((c, -s), -1), np.stack((s, c), -1)), -2)  # _rot(-yaw) per sole
        extent = np.abs(axes) @ half[:2] + np.abs(axes @ back) @ self.sole_half
        return np.max(np.abs(axes @ offset[..., None])[..., 0] - extent, axis=-1)

    def blocked_feet(self, soles, target):
        """Soles known to overlap a solid pick object within the physical sole height band."""
        gap = self._sole_gaps(np.asarray(soles, dtype=np.float64)[None], target)
        return () if gap is None else tuple(side for side, g in zip("LR", gap[0]) if g < -1e-12)

    def blocked(self, pairs, target):
        """Per [k, 2, 3] sole pair (array or tensor), whether :meth:`blocked_feet` names a sole."""
        pairs = np.asarray(pairs, dtype=np.float64)
        gap = self._sole_gaps(pairs, target)
        return np.zeros(len(pairs), dtype=bool) if gap is None else (gap < -1e-12).any(axis=-1)


class StandingOptions(_SoleRule):
    """What the plan search asks for a robot that cannot step (``RobotModel.can_step`` False), which has no hand-reach
    map: only the sole rule, on the model's own sole box and foot height."""

    def __init__(self, model: RobotModel):
        self.sole_half = np.asarray(model.sole_box, dtype=float) / 2
        self.foot_height = float(model.foot_box[2])  # the foot box's height, the sole's height band

    def allowed(self, pairs, target, pick: bool):
        """``(mask [k], False)``: per sole pair, no sole on the pick object (a pick only); with no map, no answer for
        any target."""
        pairs = np.asarray(pairs, dtype=np.float64)
        return (~self.blocked(pairs, target) if pick else np.ones(len(pairs), dtype=bool)), False


class LandingOptions(_SoleRule):
    """One immutable hand-reach map, with the sole footprint, shared by all queries in a planning run."""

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

    def _answers(self, target):
        """Whether the hand map has an answer for ``target``: it has a centre, a size and a non-empty map for its
        arm."""
        return target.center is not None and target.size is not None and self.hands[target.arm].tree is not None

    def allowed(self, pairs, target, pick: bool):
        """``(mask [k], answered)``: per sole pair, no sole on the pick object (a pick only) and, where ``answered``,
        the hand map reaches the target. ``answered`` is whether the map has an answer for the target
        (:meth:`_answers`)."""
        pairs = np.asarray(pairs, dtype=np.float64)
        mask = ~self.blocked(pairs, target) if pick else np.ones(len(pairs), dtype=bool)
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
        local[:, :2] = np.matmul((center[:2] - xy)[:, None], np.moveaxis(_rot(-yaw), -1, 0))[:, 0]
        local[:, 2] = center[2]
        return self.hands[target.arm].within(local, np.asarray(target.size) / 2, target.yaw - yaw)


def load_landing_options(model):
    """The run's :class:`LandingOptions` from ``model``'s hand reach map (``model.step.reach_map``), and a note on
    what was loaded. Kept in memory until the file changes."""
    return _step_tables(file_version(model.step.reach_map))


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
