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
from time import monotonic
from typing import Optional, Sequence

from .base_structs import Atom, GroundOperator, Operator

# the stem of the fresh names made for each parameter type
_BASE_NAMES = {"conf": "q", "traj": "traj", "pose": "pose", "grasp": "grasp", "sole": "sole"}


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

def get_valid_ground_operators(
    node: _Node,
    operators: Sequence[Operator],
    *,
    deadline: float | None = None,
) -> list[GroundOperator]:
    """The ground operators that apply in ``node``'s state, with fresh names for parameters no precondition binds."""
    ground_ops = []
    state = node.state

    # the state's atoms by fluent name
    fluent_to_atoms: dict[str, set[Atom]] = defaultdict(set)
    for atom in state:
        fluent_to_atoms[atom.name].add(atom)

    # the literals on the path, copied per operator so one operator's fresh names do not reach the next
    base_param_type_to_literals = node.parameters()

    for operator in operators:
        param_type_to_literals: dict[str, set[str]] = defaultdict(set)
        for param_type, literals in base_param_type_to_literals.items():
            param_type_to_literals[param_type] = set(literals)

        # the prefix of fresh conf names, ``left_`` or ``right_`` for Left* and Right* operators
        op_name = operator.name
        arm_prefix = ""
        if op_name.startswith("Left"):
            arm_prefix = "left_"
        elif op_name.startswith("Right"):
            arm_prefix = "right_"
        
        def _sample_param_type(param_type: str) -> str:
            base = _BASE_NAMES[param_type]
            if param_type not in param_type_to_literals:
                return f"{base}1"
            prefix = arm_prefix if param_type == "conf" else ""
            numbers = [_extract_number(lit) for lit in param_type_to_literals[param_type]
                       if _extract_prefix(lit, param_type) == prefix]
            return f"{prefix}{base}{max(numbers, default=-1) + 1}"

        def sample_param_type(param_type: str) -> str:
            new_sample = _sample_param_type(param_type)
            param_type_to_literals[param_type].add(new_sample)
            return new_sample

        # each parameter's candidate values, from the state's atoms of the precondition fluents
        param_to_literals: dict[str, set[str]] = defaultdict(set)
        pre_check = True
        for pre_fluent in operator.preconditions:
            if pre_fluent.name not in fluent_to_atoms:
                pre_check = False
                break

            atoms = fluent_to_atoms[pre_fluent.name]
            for atom in atoms:
                if len(atom.values) != len(pre_fluent.parameters):
                    raise RuntimeError(
                        f"Number of values in atom {atoms} does not match number of parameters in {pre_fluent}"
                    )
                for param, value in zip(pre_fluent.parameters, atom.values):
                    param_to_literals[param.name].add(value)

        if not pre_check:
            continue

        # a parameter no precondition binds gets a fresh name
        for param in operator.parameters:
            if param.name not in param_to_literals:
                sampled_value = sample_param_type(param.type)
                param_to_literals[param.name].add(sampled_value)

        if len(param_to_literals) != len(operator.parameters) + len(operator.context):
            raise RuntimeError(
                f"Number of parameter bindings {len(param_to_literals)} "
                f"does not match number of parameters in {operator}"
            )

        # ground every combination of candidate values, keeping those whose preconditions hold
        param_names = list(param_to_literals.keys())
        for combo in itertools.product(*param_to_literals.values()):
            if deadline is not None and monotonic() >= deadline:
                return []
            substitutions = dict(zip(param_names, combo))
            ground_op = operator.ground(substitutions)

            if ground_op.preconditions.issubset(state):
                ground_ops.append(ground_op)

    return ground_ops

