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
    """At every posture: the projected CoM inside the functional stability region, the hull of the two soles with
    each side pulled toward its centre to the human limit for the posture's hip height and that side's direction
    (Sugama et al., 2020; ``cutamp.optimization.objective.balance.functional_region_planes``)."""


class StepCommand(Constraint):
    """A step's command is legal: the swing travel in the controller's range and the landing inside the step bound
    (``cutamp.optimization.loop.step_refresh.command_rows``)."""



class StepTests(Constraint):
    """The step the learned dynamics model predicts passes its tests: it lands, the landing posture is supported on the
    pair of soles it reaches, and the soles clear each other and the scene on the way
    (``cutamp.stepping.step_validation``; read at each refresh, pass or fail per particle)."""



class NoLeanBack(Constraint):
    """At every posture: the trunk leans back no further than the limit the IK projection holds
    (``cutamp.optimization.ik.projection.GN_LEAN_BACK``, from human reaches; the lean is
    ``cutamp.optimization.objective.plan_costs.forward_lean``). Read by the checker, nothing added to the loss."""
