"""The step commands the learned step model accepts from standing, stored on the step set's grid."""

import hashlib
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch

from cutamp.robots.model import RobotModel
from cutamp.stepping.step_set import load_checked, step_set_fingerprint


class StepRegionMismatch(ValueError):
    """Raised when the step region was built from other files than the tree's."""


class StepRegion(NamedTuple):
    accepted: np.ndarray  # [2, nx, ny, nyaw] bool, whether a left and a right swing to each left-swing command pass
    xs: np.ndarray  # [nx] m
    ys: np.ndarray  # [ny] m
    ps: np.ndarray  # [nyaw] rad


def step_region_fingerprint(model: RobotModel) -> str:
    """The sha256 of the step set and the step facts, a colon, and the sha256 of the step model's bytes."""
    f = model.step
    facts = repr((f.x_max, f.y_range, f.yaw_range, f.travel, f.sole_gap, f.lag)).encode()
    made_of = hashlib.sha256(step_set_fingerprint(model).encode() + f.step_set.read_bytes() + facts).hexdigest()
    return f"{made_of}:{hashlib.sha256(f.bundle.read_bytes()).hexdigest()}"


@lru_cache(maxsize=4)
def load_step_region(model: RobotModel) -> StepRegion:
    """``model``'s step region, raising :class:`StepRegionMismatch` when it was built from other files."""
    z = load_checked(model.step.step_region, step_region_fingerprint(model), "builders.step_set.step_region",
                     StepRegionMismatch)
    return StepRegion(z["accepted"], z["xs"], z["ys"], z["ps"])


def reach_per_step(model: RobotModel) -> float:
    """The reach one of ``model``'s steps is worth, half the farthest landing ahead its step region accepts."""
    region = load_step_region(model)
    return float(region.xs[region.accepted.any(axis=(0, 2, 3))].max()) / 2


def inside(region: StepRegion, side: int, c: torch.Tensor) -> torch.Tensor:
    """Which left-swing commands ``c`` lie in a grid cube whose eight corners are all accepted for sole ``side``."""
    a = torch.as_tensor(region.accepted[side], device=c.device)
    cube = a[:-1, :-1, :-1].clone()  # a grid cube is in when its eight corners are
    for dx, dy, dp in ((0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)):
        cube &= a[dx:a.shape[0] - 1 + dx, dy:a.shape[1] - 1 + dy, dp:a.shape[2] - 1 + dp]
    ok, index = torch.ones(len(c), dtype=torch.bool, device=c.device), []
    for k, axis in enumerate((region.xs, region.ys, region.ps)):
        lo, hi, n = float(axis[0]), float(axis[-1]), len(axis)
        ok &= (c[:, k] >= lo) & (c[:, k] <= hi)
        index.append(((c[:, k] - lo) / (hi - lo) * (n - 1)).floor().long().clamp(0, n - 2))
    return ok & cube[index[0], index[1], index[2]]
