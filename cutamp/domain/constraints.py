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

from cutamp.task_planning.tamp_structs import Constraint


class Collision(Constraint):
    """The robot and the held objects clear of the scene."""


class KinematicConstraint(Constraint):
    """A pick's or place's hand at its target, the soles on their stance."""


class Motion(Constraint):
    """A move's or retract's posture inside the joint limits and clear of the robot itself."""


class StablePlacement(Constraint):
    """A placed object resting inside its surface's footprint."""


class FunctionalStability(Constraint):
    """At every posture, the projected CoM inside the functional stability region of the two soles."""


class StepCommand(Constraint):
    """A step's command is legal, with the swing travel in the controller's range and the landing inside the step
    bound."""



class StepTests(Constraint):
    """The step the learned dynamics model predicts lands supported, with the soles clear of each other and the
    scene."""



class NoLeanBack(Constraint):
    """At every posture, the trunk leans back no further than the IK projection's limit ``GN_LEAN_BACK``."""
