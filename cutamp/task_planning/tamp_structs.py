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

from typing import List

from .base_structs import GroundOperator

PlanSkeleton = List[GroundOperator]


class _TypeName:
    """Non-data descriptor so ``SomeClass.type`` and ``instance.type`` both return the class
    name. Replaces chained ``@classmethod @property``, which was removed in CPython 3.13."""

    def __get__(self, obj, owner):
        return owner.__name__


class Constraint:
    """A kind of constraint: its class name (``type``) keys its rows in the cost dict, the checker's tolerances and
    the reducer's weights."""

    type = _TypeName()

