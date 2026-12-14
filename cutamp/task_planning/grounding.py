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

"""Operator grounding: the actions whose preconditions hold in a state, with fresh names for new variables."""

import re
import itertools
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Sequence

from .base_structs import Atom, GroundOperator, Operator

# the stem of a parameter type's fresh names, where it is not the type's own name
_BASE_NAMES = {"conf": "q"}


@dataclass(frozen=True)
class _Node:
    """A state reached from ``parent`` by ``operator``."""

    state: frozenset[Atom]
    parent: Optional["_Node"]
    operator: Optional[GroundOperator]

    def parameters(self) -> dict[str, set[str]]:
        """The literals of each parameter type on the path to this node."""
        param_type_to_literals = self.parent.parameters() if self.parent else defaultdict(set)

        for atom in self.state:
            param_types = [param.type for param in atom.fluent.parameters]
            literals = atom.values
            for param_type, literal in zip(param_types, literals):
                param_type_to_literals[param_type].add(literal)

        if self.operator is not None:
            for param, values in zip(self.operator.operator.parameters, self.operator.values):
                param_type_to_literals[param.type].add(values)

        return param_type_to_literals

    def _actions(self):
        """The nodes of the path from the start, in order."""
        path, node = [], self
        while node.parent is not None:
            path.append(node)
            node = node.parent
        return reversed(path)

    def extract_solution(self) -> list[GroundOperator]:
        """The operators of the path from the start."""
        return [node.operator for node in self._actions()]

def _extract_number(s: str) -> int:
    """The trailing number of a name, 0 if none."""
    match = re.search(r'(\d+)$', s)
    return int(match.group(1)) if match else 0

def _extract_prefix(s: str, param_type: str) -> str:
    """The part of a name before its type's stem, such as ``left_`` in ``left_q0``."""
    base = _BASE_NAMES.get(param_type, param_type)

    idx = s.find(base)
    return s[:idx] if idx > 0 else ""


def _fresh(literals: dict[str, set[str]], param_type: str, prefix: str) -> str:
    """A new name of ``param_type`` with ``prefix``, numbered one past the largest such name in ``literals``, which
    it joins."""
    used = literals.setdefault(param_type, set())
    number = max((_extract_number(lit) for lit in used if _extract_prefix(lit, param_type) == prefix), default=0) + 1
    name = f"{prefix}{_BASE_NAMES.get(param_type, param_type)}{number}"
    used.add(name)
    return name


def get_valid_ground_operators(node: _Node, operators: Sequence[Operator]) -> list[GroundOperator]:
    """The ground operators that apply in ``node``'s state, with fresh names for parameters no precondition binds."""
    state, ground_ops = node.state, []
    atoms_of: dict[str, list[Atom]] = defaultdict(list)  # the state's atoms by fluent name
    for atom in state:
        atoms_of[atom.name].append(atom)
    path = node.parameters()
    for operator in operators:
        if any(fluent.name not in atoms_of for fluent in operator.preconditions):
            continue
        # the literals on the path, copied so one operator's fresh names do not reach the next
        literals = {param_type: set(names) for param_type, names in path.items()}
        # the prefix of fresh conf names, ``left_`` or ``right_`` for Left* and Right* operators
        prefix = "left_" if operator.name.startswith("Left") else "right_" if operator.name.startswith("Right") else ""
        # each parameter's candidate values, from the state's atoms of the precondition fluents
        candidates: dict[str, set[str]] = defaultdict(set)
        for fluent in operator.preconditions:
            for atom in atoms_of[fluent.name]:
                for param, value in zip(fluent.parameters, atom.values):
                    candidates[param.name].add(value)
        for param in operator.parameters:  # a parameter no precondition binds gets a fresh name
            if param.name not in candidates:
                candidates[param.name].add(_fresh(literals, param.type, prefix if param.type == "conf" else ""))
        # ground every combination of candidate values, keeping those whose preconditions hold
        for combo in itertools.product(*candidates.values()):
            ground_op = operator.ground(dict(zip(candidates, combo)))
            if ground_op.preconditions.issubset(state):
                ground_ops.append(ground_op)
    return ground_ops
