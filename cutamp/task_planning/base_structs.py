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

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence


@dataclass(frozen=True)
class OperatorMetadata:
    """How an operator behaves in the TAMP pipeline."""
    is_actionable: bool = False  # whether it creates action parameters (grasps, placements) that need IK
    is_motion: bool = False  # whether it is a motion between configurations
    arm: Optional[Literal["left", "right"]] = None  # the arm it uses, None for a step
    action_type: Optional[Literal["pick", "place", "retract", "step"]] = None  # its kind, None for a plain move


@dataclass(frozen=True)
class Parameter:
    name: str
    type: str

    def __str__(self) -> str:
        return f"{self.name}: {self.type}"

    def __repr__(self) -> str:
        return str(self)


@dataclass(frozen=True)
class Fluent:
    """A predicate with typed parameters."""

    name: str
    parameters: Sequence[Parameter] = field(default_factory=list)

    # whether its facts tell search states apart, False for a fact that only records a unique binding
    tells_states_apart: bool = True

    def __call__(self, *parameters: Parameter) -> "Fluent":
        """A copy of this fluent with ``parameters``, whose types must match."""
        if len(parameters) != len(self.parameters):
            raise ValueError(f"Expected {len(self.parameters)} parameters, got {len(parameters)}")

        for param, new_param in zip(self.parameters, parameters):
            if param.type != new_param.type:
                raise ValueError(f"Expected type {param.type}, got {new_param.type}")

        return Fluent(self.name, parameters, self.tells_states_apart)

    def ground(self, *values: str) -> "Atom":
        """The atom of this fluent with ``values`` for its parameters."""
        if not values:
            if self.parameters:
                raise ValueError(f"Expected {len(self.parameters)} values, got 0")
            return Atom(self)

        if len(self.parameters) != len(values):
            raise ValueError(f"Expected {len(self.parameters)} values, got {len(values)}")

        return Atom(self, values)

    def __str__(self) -> str:
        param_str = ", ".join(str(param) for param in self.parameters)
        return f"{self.name}({param_str})"

    def __repr__(self) -> str:
        return str(self)


@dataclass(frozen=True)
class Atom:
    """A fluent with concrete values."""

    fluent: Fluent
    values: Sequence[str] = field(default_factory=list)

    def __post_init__(self):
        # the identity key (fluent name, values) that hashing and equality use
        object.__setattr__(self, "_key", (self.fluent.name, tuple(self.values)))

    @property
    def name(self) -> str:
        return self.fluent.name

    def __str__(self) -> str:
        val_str = ", ".join(str(val) for val in self.values)
        return f"{self.name}({val_str})"

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, Atom) and self._key == other._key

    def __repr__(self) -> str:
        return str(self)


State = frozenset[Atom]


def _ground_fluents(fluents: Sequence[Fluent], substitutions: dict[str, str]) -> set[Atom]:
    """The atoms of ``fluents`` with their parameter names replaced by ``substitutions``."""
    ground_atoms = set()
    for fluent in fluents:
        param_names = [param.name for param in fluent.parameters]
        values = [substitutions[name] for name in param_names]
        ground_atoms.add(fluent.ground(*values))
    return ground_atoms


@dataclass(frozen=True)
class Operator:
    """A lifted (parameterized) planning operator."""

    name: str
    parameters: Sequence[Parameter] = field(default_factory=list)
    preconditions: Sequence[Fluent] = field(default_factory=list)
    add_effects: Sequence[Fluent] = field(default_factory=list)
    del_effects: Sequence[Fluent] = field(default_factory=list)
    metadata: OperatorMetadata = field(default_factory=OperatorMetadata)

    # names the preconditions bind that are not positional parameters, kept as the ground operator's context
    context: tuple[str, ...] = field(default=(), kw_only=True)

    def ground(self, substitutions: dict[str, str]) -> "GroundOperator":
        """This operator grounded with ``substitutions`` for its parameter and context names."""
        values = [substitutions[param.name] for param in self.parameters]
        context = {name: substitutions[name] for name in self.context}
        ground_name = f"{self.name}({', '.join(values)})"
        return GroundOperator(
            name=ground_name,
            values=values,
            context=context,
            operator=self,
            preconditions=_ground_fluents(self.preconditions, substitutions),
            add_effects=_ground_fluents(self.add_effects, substitutions),
            del_effects=_ground_fluents(self.del_effects, substitutions),
        )

    def __str__(self) -> str:
        param_str = ", ".join(str(param) for param in self.parameters)
        return f"{self.name}({param_str})"

    def __repr__(self) -> str:
        return str(self)


@dataclass(frozen=True)
class GroundOperator:
    """A ground (fully instantiated) planning operator."""

    name: str
    values: Sequence[str]
    operator: Operator
    preconditions: set[Atom]
    add_effects: set[Atom]
    del_effects: set[Atom]

    context: dict[str, str] = field(default_factory=dict, kw_only=True)  # the values of the operator's context names

    def arg(self, name: str) -> str:
        """The value of the positional argument or context name ``name``."""
        if name in self.context:
            return self.context[name]
        for parameter, value in zip(self.operator.parameters, self.values):
            if parameter.name == name:
                return value
        raise KeyError(f"{self.operator.name} has no argument {name!r}")

    def apply(self, state: State) -> State:
        """The state after this operator acts on ``state``, whose preconditions must hold."""
        if not self.preconditions.issubset(state):
            raise ValueError(f"Not all preconditions are satisfied for {self.name}")

        new_state = set(state)
        for eff in self.del_effects:
            if eff not in new_state:
                raise RuntimeError(f"Effect {eff} not in state {state} for operator {self.name}")
        new_state.difference_update(self.del_effects)
        new_state.update(self.add_effects)
        return frozenset(new_state)

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return str(self)
