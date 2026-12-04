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
    """This constraint is used more for typing purposes."""


class KinematicConstraint(Constraint):
    def __init__(self, conf, target_pose):
        super().__init__(conf, target_pose)


class Motion(Constraint):
    def __init__(self, q_start, traj, q_end):
        super().__init__(q_start, traj, q_end)


class StablePlacement(Constraint):
    def __init__(self, obj, grasp, placement, surface):
        super().__init__(obj, grasp, placement, surface)


class FunctionalStability(Constraint):
    """At every posture: the projected CoM inside the functional stability region, the hull of the two soles with
    each side pulled toward its centre to the human limit for the posture's hip height and that side's direction
    (Sugama et al., 2020; ``cutamp.optimization.objective.balance.functional_region_planes``)."""


class StepCommand(Constraint):
    """A step's command is legal: the swing travel in the controller's range and the landing inside the step bound
    (``cutamp.optimization.loop.step_refresh.command_rows``)."""

    def __init__(self, sole_from, sole_planted, sole_to):
        super().__init__(sole_from, sole_planted, sole_to)


class StepTests(Constraint):
    """The step the world model predicts passes its tests: it lands, the landing posture is supported on the pair of
    soles it reaches, and the soles clear each other and the scene on the way
    (``cutamp.stepping.step_validation``; read at each refresh, pass or fail per particle)."""

    def __init__(self, q_stand, q_land, sole_l, sole_r):
        super().__init__(q_stand, q_land, sole_l, sole_r)


class NoLeanBack(Constraint):
    """At every posture: the trunk leans back no further than the limit the IK projection holds
    (``cutamp.optimization.ik.projection.GN_LEAN_BACK``, from human reaches; the lean is
    ``cutamp.optimization.objective.step_costs.forward_lean``). Read by the checker, nothing added to the loss."""
