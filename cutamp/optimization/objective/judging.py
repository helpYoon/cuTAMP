# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""How a cost dict is judged: the weighted sum Adam descends (:class:`CostReducer`) and the pass or fail of its
requirements (:class:`ConstraintChecker`), each from a table of numbers by requirement type and name."""

import logging
from typing import Dict, NamedTuple, Optional, Set

import torch

from cutamp.domain.constraints import KinematicConstraint

_log = logging.getLogger(__name__)


def _lookup(table: dict, kind: str, name: str):
    """The entry of ``table`` (``(kind, name)`` -> number) for ``name``: its own, else that of the longest
    ``*suffix`` key the name ends with, else the kind's ``default``; ``None`` where the table has none. The suffix and
    the default let requirements whose names depend on the plan (a surface's, a posture's) share one number."""
    direct = table.get((kind, name))
    if direct is not None:
        return direct
    suffixes = [n for (t, n) in table if t == kind and n.startswith("*") and name.endswith(n[1:])]
    if suffixes:
        return table[(kind, max(suffixes, key=len))]
    return table.get((kind, "default"))


class CostReducer:
    """Reduces the cost dictionary to a single cost per particle by applying a weighted sum of costs."""

    def __init__(self, cost_config: Dict[str, Dict[str, float]]):
        self.cost_config = cost_config
        # Flatten the nested config for fast lookup
        self.cost_to_multiplier = {
            (cost_type, name): multiplier
            for cost_type, costs in cost_config.items()
            for name, multiplier in costs.items()
        }

    def _get_multiplier(self, cost_type: str, name: str) -> Optional[float]:
        """``name``'s multiplier (:func:`_lookup`); ``None`` means no multiplier: the value passes through."""
        return _lookup(self.cost_to_multiplier, cost_type, name)

    def get_cost(self, cost_dict: Dict[str, dict], consider_types: Set[str]) -> torch.Tensor:
        """Returns total cost per particle by taking weighted sum of considered cost types."""
        cost = None
        for cost_type, entry in cost_dict.items():
            if entry["type"] not in consider_types:
                continue

            weights = entry.get("weights", {})
            for name, values in entry["values"].items():
                if name in weights:
                    values = values * weights[name]
                    if values.ndim == 2:
                        values = values.sum(dim=1)
                    cost = values if cost is None else cost + values
                    continue
                if values.ndim == 2:
                    values = values.sum(dim=1)  # Sum over time
                multiplier = self._get_multiplier(cost_type, name)
                if multiplier is not None:
                    values = values * multiplier
                cost = values if cost is None else cost + values
        return cost

    def soft_costs(self, cost_dict: Dict[str, dict]) -> torch.Tensor:
        """Reduce only the soft costs."""
        return self.get_cost(cost_dict, consider_types={"cost"})

    def __call__(
        self, cost_dict: Dict[str, dict], consider_types: Set[str] = frozenset(("constraint", "cost"))
    ) -> torch.Tensor:
        """Sum both soft and hard costs."""
        return self.get_cost(cost_dict, consider_types=consider_types)


class ConstraintChecker:
    """Checks the constraints in a cost dict against the desired tolerances."""

    def __init__(self, constraint_config: Dict[str, Dict[str, float]], default_tol: float = 0.0):
        self.constraint_config = constraint_config
        self.default_tol = default_tol
        # Map from (constraint_type, name) to tolerance for quicker indexing
        self.constraint_to_tol = {}
        for constraint_type, constraint_info in constraint_config.items():
            for name, tol in constraint_info.items():
                self.constraint_to_tol[(constraint_type, name)] = tol
        self._warned_default_tol = set()

    def _get_tol(self, constraint_type: str, name: str) -> float:
        """``name``'s tolerance (:func:`_lookup`), or ``default_tol`` with one warning where the table has none."""
        tol = _lookup(self.constraint_to_tol, constraint_type, name)
        if tol is not None:
            return tol
        key = (constraint_type, name)
        if key not in self._warned_default_tol:
            _log.warning(f"No tolerance found for {constraint_type} {name}, using default {self.default_tol}")
            self._warned_default_tol.add(key)
        return self.default_tol

    def get_full_mask(self, cost_dict: Dict[str, dict]) -> Dict[str, Dict[str, torch.Tensor]]:
        """Get the "full" mask that maps the constraints to the satisfying masks."""
        mask_dict = {}
        for cost_type, cost_info in cost_dict.items():
            # Ignore non-constraints
            if cost_info["type"] != "constraint":
                continue

            mask_dict[cost_type] = {
                name: values <= self._get_tol(cost_type, name) for name, values in cost_info["values"].items()
            }
        return mask_dict

    def get_mask(self, cost_dict: Dict[str, dict], verbose: bool = True) -> torch.Tensor:
        """Get the satisfying mask for the constraints given the costs."""
        overall_mask = None
        for cost_type, cost_info in cost_dict.items():
            # Ignore non-constraints
            if cost_info["type"] != "constraint":
                continue

            for name, values in cost_info["values"].items():
                tol = self._get_tol(cost_type, name)
                mask = values <= tol
                if mask.ndim == 2:
                    mask = mask.all(dim=1)  # satisfy over time dimension
                overall_mask = mask if overall_mask is None else overall_mask & mask

                if verbose:
                    _log.debug(
                        f"[{cost_type}] {name} <= {tol} has {mask.sum()}/{mask.shape[0]} satisfying, "
                        f"{overall_mask.sum()} remaining"
                    )

        assert overall_mask is not None, "No constraints found in cost dict"
        return overall_mask


class IKTol(NamedTuple):
    """The constraint checker's tolerances an IK conf must meet: the hand's and the soles' pose errors
    (KinematicConstraint)."""
    pos: float
    rot: float
    sole_pos: float
    sole_rot: float

    @classmethod
    def from_checker(cls, checker: ConstraintChecker) -> "IKTol":
        kc = KinematicConstraint.type
        return cls(*(checker._get_tol(kc, n) for n in ("pos_err", "rot_err", "sole_pos_err", "sole_rot_err")))
