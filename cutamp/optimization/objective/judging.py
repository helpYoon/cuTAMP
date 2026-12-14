# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#
# Modifications copyright (c) 2026 Yoonwoo Kim.

"""How a cost dict is judged: the weighted sum Adam descends and the pass or fail of its requirements."""

import functools
import logging
import operator
from typing import Dict, NamedTuple, Optional, Set

import torch

from cutamp.domain.constraints import KinematicConstraint

_log = logging.getLogger(__name__)


def _lookup(table: dict, kind: str, name: str):
    """``table``'s entry for ``(kind, name)``, else for the longest ``*suffix`` the name ends with, else the kind's
    ``default``, else ``None``."""
    direct = table.get((kind, name))
    if direct is not None:
        return direct
    suffixes = [n for (t, n) in table if t == kind and n.startswith("*") and name.endswith(n[1:])]
    if suffixes:
        return table[(kind, max(suffixes, key=len))]
    return table.get((kind, "default"))


class CostReducer:
    """Reduces a cost dict to one weighted-sum cost per particle."""

    def __init__(self, cost_config: Dict[str, Dict[str, float]]):
        # (cost type, name) -> multiplier.
        self.cost_to_multiplier = {
            (cost_type, name): multiplier
            for cost_type, costs in cost_config.items()
            for name, multiplier in costs.items()
        }

    def _get_multiplier(self, cost_type: str, name: str) -> Optional[float]:
        """``name``'s multiplier (:func:`_lookup`), or ``None`` to pass the value through unweighted."""
        return _lookup(self.cost_to_multiplier, cost_type, name)

    def get_cost(self, cost_dict: Dict[str, dict], consider_types: Set[str]) -> torch.Tensor:
        """The weighted sum per particle of the entries whose type is in ``consider_types``."""
        cost = None
        for entry in cost_dict.values():
            if entry["type"] not in consider_types:
                continue

            weights = entry.get("weights", {})
            for name, values in entry["values"].items():
                if name in weights:
                    values = values * weights[name]
                if values.ndim == 2:
                    values = values.sum(dim=1)  # Sum over time
                cost = values if cost is None else cost + values
        return cost

    def soft_costs(self, cost_dict: Dict[str, dict]) -> torch.Tensor:
        """Reduce only the soft costs."""
        return self.get_cost(cost_dict, consider_types={"cost"})

    def __call__(self, cost_dict: Dict[str, dict]) -> torch.Tensor:
        """Sum both soft and hard costs."""
        return self.get_cost(cost_dict, consider_types={"constraint", "cost"})


class ConstraintChecker:
    """Checks the constraints in a cost dict against the desired tolerances."""

    def __init__(self, constraint_config: Dict[str, Dict[str, float]]):
        # (constraint type, name) -> tolerance.
        self.constraint_to_tol = {}
        for constraint_type, constraint_info in constraint_config.items():
            for name, tol in constraint_info.items():
                self.constraint_to_tol[(constraint_type, name)] = tol
        self._warned_default_tol = set()

    def get_tol(self, constraint_type: str, name: str) -> float:
        """``name``'s tolerance (:func:`_lookup`), or 0 with one warning where the table has none."""
        tol = _lookup(self.constraint_to_tol, constraint_type, name)
        if tol is not None:
            return tol
        key = (constraint_type, name)
        if key not in self._warned_default_tol:
            _log.warning(f"No tolerance found for {constraint_type} {name}, using default 0.0")
            self._warned_default_tol.add(key)
        return 0.0

    def get_full_mask(self, cost_dict: Dict[str, dict]) -> Dict[str, Dict[str, torch.Tensor]]:
        """Per constraint type and name, the mask of the particles within tolerance."""
        mask_dict = {}
        for cost_type, cost_info in cost_dict.items():
            if cost_info["type"] != "constraint":
                continue

            mask_dict[cost_type] = {
                name: values <= self.get_tol(cost_type, name) for name, values in cost_info["values"].items()
            }
        return mask_dict

    def get_mask(self, cost_dict: Dict[str, dict]) -> torch.Tensor:
        """The particles that satisfy every constraint."""
        return all_satisfied(self.get_full_mask(cost_dict))


def all_satisfied(mask_dict: dict[str, dict[str, torch.Tensor]]) -> torch.Tensor:
    """``[n]``: the particles that satisfy every mask of ``mask_dict``, a time series at every step."""
    masks = [m.all(dim=1) if m.ndim == 2 else m for d in mask_dict.values() for m in d.values()]
    assert masks, "No constraints found in cost dict"
    return functools.reduce(operator.and_, masks)


class IKTol(NamedTuple):
    """The checker's tolerances on the hand's and the soles' pose errors that an IK conf must meet."""
    pos: float
    rot: float
    sole_pos: float
    sole_rot: float

    @classmethod
    def from_checker(cls, checker: ConstraintChecker) -> "IKTol":
        kc = KinematicConstraint.type
        return cls(*(checker.get_tol(kc, n) for n in ("pos_err", "rot_err", "sole_pos_err", "sole_rot_err")))

    def met(self, pos, rot):
        """Elementwise whether the hand's position and rotation errors are within ``pos`` and ``rot``, NaN failing."""
        return (pos <= self.pos) & (rot <= self.rot)

    def soles_met(self, pos, rot):
        """Elementwise whether a sole's position and rotation errors are within ``sole_pos`` and ``sole_rot``, NaN
        failing."""
        return (pos <= self.sole_pos) & (rot <= self.sole_rot)
