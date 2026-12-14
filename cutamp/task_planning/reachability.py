"""The sparse hand-reach map and the stance geometry the reachability tests use, in metres and radians."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from cutamp.stepping.stance import atan2_wrap

CORNER_SIGNS = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])  # the signs of a square's four corners


def yaw_rotation(yaw):
    """The matrix that turns row-vector points by ``yaw``."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s], [-s, c]])


def _soles_array(soles):
    soles = np.asarray(soles, dtype=np.float64)
    if soles.shape != (2, 3) or not np.isfinite(soles).all():
        raise ValueError("soles must be a finite left/right pair of (x, y, yaw)")
    return soles


def stance_yaw(soles, xp=np):
    """The unwrapped yaw of the stance frame of ``[..., 2, 3]`` sole pairs, half-way from the left sole's to the
    right's."""
    left = soles[..., 0, 2]
    return left + 0.5 * atan2_wrap(soles[..., 1, 2] - left, xp)


def stance_frame(soles):
    """The world pose ``(x, y, yaw)`` of the stance frame of ``[..., 2, 3]`` sole pairs, at the soles' midpoint."""
    frame = soles.mean(axis=-2)
    frame[..., 2] = atan2_wrap(stance_yaw(soles), np)
    return frame


def in_frame(xy, frame):
    """The world points ``xy`` ``[..., 2]`` in the planar frame ``frame`` (world x, y, yaw)."""
    return (xy - frame[:2]) @ yaw_rotation(-frame[2])


def canonical_stance(soles):
    """The soles in their stance frame, and that frame's world pose."""
    soles = _soles_array(soles)
    frame = stance_frame(soles)
    local = soles.copy()
    local[:, :2] = in_frame(soles[:, :2], frame)
    local[:, 2] = atan2_wrap(soles[:, 2] - frame[2], np)
    return local, frame


def stance_key(soles):
    """A hashable key of the soles in their stance frame, rounded to absorb float roundoff."""
    local, _ = canonical_stance(soles)
    return tuple(np.round(local.ravel(), 7))


class ReachMap:
    """The occupied hand cells per arm, posture and relative sole pair."""

    def __init__(self, voxel_size, metadata=None):
        self.voxel_size = float(voxel_size)
        if not np.isfinite(self.voxel_size) or self.voxel_size <= 0:
            raise ValueError("voxel_size must be finite and positive")
        self.metadata = dict(metadata or {})
        self._stances = {}

    def add_stance(self, soles, batches):
        """Store, for the stance ``soles``, the cells that hold the stance-frame points of each of ``batches``."""
        key = stance_key(soles)
        if key in self._stances:
            raise ValueError("stance has already been added")
        layers = []
        seen = set()
        for batch in batches:
            arm, posture = batch["arm"], batch["posture"]
            points = np.asarray(batch["points"], dtype=np.float64)
            if points.shape != (len(points), 3):
                raise ValueError("wrong FK batch dimensions")
            if not np.isfinite(points).all():
                raise ValueError("nonfinite FK sample")
            if (arm, posture) in seen:
                raise ValueError("duplicate arm/posture batch in this stance")
            seen.add((arm, posture))
            ijk = np.unique(np.floor(points / self.voxel_size).astype(np.int32), axis=0)
            layers.append({"arm": arm, "posture": posture, "ijk": ijk})
        self._stances[key] = layers

    def layers(self, soles, arm):
        return [layer for layer in self._stances.get(stance_key(soles), ()) if layer["arm"] == arm]

    def save(self, path):
        """Write the map to ``path`` atomically as a compressed npz with a JSON manifest, without pickle."""
        info = {"version": 1, "voxel_size": self.voxel_size, "metadata": self.metadata, "stances": []}
        arrays = {}
        for i, (key, layers) in enumerate(self._stances.items()):
            desc = {"soles": np.asarray(key).reshape(2, 3).tolist(), "layers": []}
            for j, layer in enumerate(layers):
                desc["layers"].append([layer["arm"], layer["posture"]])
                arrays[f"{i}_{j}_ijk"] = layer["ijk"]
            info["stances"].append(desc)
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False) as out:
            tmp = Path(out.name)
            try:
                np.savez_compressed(out, manifest=json.dumps(info), **arrays)
                out.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        """Read a map that :meth:`save` wrote."""
        with np.load(path, allow_pickle=False) as data:
            info = json.loads(data["manifest"].item())
            if info["version"] != 1:
                raise ValueError("unsupported reach map format")
            atlas = cls(info["voxel_size"], info["metadata"])
            for i, desc in enumerate(info["stances"]):
                layers = []
                for j, (arm, posture) in enumerate(desc["layers"]):
                    layers.append({"arm": arm, "posture": posture, "ijk": data[f"{i}_{j}_ijk"]})
                atlas._stances[tuple(np.asarray(desc["soles"]).ravel())] = layers
        return atlas


def _box_gaps_rows(relative, half, half_cell, yaw):
    """The distances from axis-aligned cubic cells, at ``relative`` cell-minus-box centres, to an upright box of yaw
    ``yaw`` per row."""
    c, s = np.cos(yaw), np.sin(yaw)
    abs_c, abs_s = np.abs(c), np.abs(s)
    (hx, hy), half_z = half[:2], half[2]
    vertical = np.maximum(np.abs(relative[:, 2]) - half_cell - half_z, 0.0)
    x, y = relative[:, 0], relative[:, 1]
    extent = np.stack((hx * abs_c + hy * abs_s, hx * abs_s + hy * abs_c), axis=1)
    aligned = (abs_s < 1e-12) | (abs_c < 1e-12)
    planar = np.maximum(np.abs(relative[:, :2]) - half_cell - extent, 0.0)
    planar_sq = np.where(aligned, np.sum(planar**2, axis=1), 0.0)

    in_box = np.stack((x * c + y * s, x * -s + y * c), axis=1)
    intersects = (np.abs(relative[:, :2]) <= half_cell + extent).all(axis=1) & (
        np.abs(in_box) <= np.array([hx, hy]) + (half_cell * (abs_c + abs_s))[:, None]
    ).all(axis=1)
    outer = ~aligned & ~intersects
    if np.any(outer):
        ox, oy, oc, os_ = x[outer], y[outer], c[outer], s[outer]
        best = np.full(len(ox), np.inf)
        for sx, sy in CORNER_SIGNS:
            vx, vy = ox + half_cell * sx, oy + half_cell * sy
            gx = np.maximum(np.abs(vx * oc + vy * os_) - hx, 0.0)
            gy = np.maximum(np.abs(vx * -os_ + vy * oc) - hy, 0.0)
            best = np.minimum(best, gx**2 + gy**2)
            gx = np.maximum(np.abs(hx * sx * oc + hy * sy * -os_ - ox) - half_cell, 0.0)
            gy = np.maximum(np.abs(hx * sx * os_ + hy * sy * oc - oy) - half_cell, 0.0)
            best = np.minimum(best, gx**2 + gy**2)
        planar_sq[outer] = best
    return np.sqrt(planar_sq + vertical**2)
