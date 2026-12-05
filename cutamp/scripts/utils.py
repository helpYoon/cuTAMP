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

import logging
import sys

from cutamp.domain.constraints import (
    FunctionalStability,
    KinematicConstraint,
    StablePlacement,
    Collision,
    Motion,
    NoLeanBack,
    StepCommand,
    StepTests,
)
from cutamp.optimization.objective.cost_function import TRAJECTORY_LENGTH
from cutamp.optimization.objective.balance import COM_TOL, SOLE_POS_TOL, SOLE_ROT_TOL


default_constraint_to_mult = {
    # No KinematicConstraint entry: put-back holds the hand and sole rows, so their loss weight is 0
    # (plan_costs.start_weight).
    StablePlacement.type: {"*_support": 2.0},
    TRAJECTORY_LENGTH: {"traj_length": 1e-3},
    # FunctionalStability penalty values are O(1e-4 to 1e-3) in m²; 10 is the weight its rows start at in Adam's
    # loss (plan_costs.start_weight), set to match the hand's pos_err (mult 1.0 × value O(1e-2)) back when that row
    # was in the loss. "default" applies to every per-conf name — relies on CostReducer's (type, "default") fallback.
    FunctionalStability.type: {"default": 10.0},
    # A stepped plan's commands: the travel range and step bound rows (step_refresh.command_rows).
    StepCommand.type: {"default": 1.0},
    # The pass-or-fail tests read from the world model's rollout at each refresh: read by the checker,
    # nothing added to the loss.
    StepTests.type: {"refresh_tests": 0.0},
    # The trunk's lean back past its limit: held by the IK projection, read by the checker, nothing added to the loss.
    NoLeanBack.type: {"lean_back": 0.0},
}


default_constraint_to_tol = {
    Collision.type: {"default": 1e-3},
    # cuRobo v0.9.0's defaults (MotionPlannerCfg.create's position_tolerance and orientation_tolerance):
    # https://github.com/NVlabs/curobo/blob/v0.9.0/curobo/_src/motion/motion_planner_cfg.py#L137-L138
    # Can lower position for high precision, but should be fine for now.
    # sole_*: the soles against the stance, on the hand's tolerances; the balance gate holds
    # every trajectory frame to the same two.
    KinematicConstraint.type: {
        "pos_err": 0.005, "rot_err": 0.05, "sole_pos_err": SOLE_POS_TOL, "sole_rot_err": SOLE_ROT_TOL,
        "retract_sole_pos_err": SOLE_POS_TOL, "retract_sole_rot_err": SOLE_ROT_TOL,
    },
    # retract_*: the retract confs, which join the motion constraints.
    Motion.type: {
        "joint_limit": 0.0,
        "self_collision": 0.0,
        "retract_joint_limit": 0.0,
        "retract_self_collision": 0.0,
    },
    StablePlacement.type: {
        # Matched by suffix, so every support surface shares them
        "*_in_xy": 1e-3,
        "*_support": 1e-2,
    },
    # FunctionalStability per-conf values are continuous penalty in m² from
    # compute_com_polygon_penalties. With the max-over-axes barrier, the
    # on-boundary penalty (edge OR corner) == COM_TOL == COM_INSIDE_WEIGHT *
    # COM_INSIDE_MARGIN² = 4e-4, so "at the boundary or inside" satisfies and any
    # excursion past an edge fails. "default" applies to every per-conf name
    # (left_q0, right_q1, ...).
    FunctionalStability.type: {"default": COM_TOL},
    StepCommand.type: {"default": 0.0},
    StepTests.type: {"refresh_tests": 0.0},
    # Radians past projection.GN_LEAN_BACK; the projection drives a trunk GN_LEAN_MARGIN inside it.
    NoLeanBack.type: {"lean_back": 0.0},
}


def setup_logging():
    # Define a custom formatter with ANSI escape codes for colors
    class CustomFormatter(logging.Formatter):
        level_colors = {
            "DEBUG": "\033[34m",  # Blue
            "INFO": "\033[32m",  # Green
            "WARNING": "\033[33m",  # Yellow
            "ERROR": "\033[31m",  # Red
            "CRITICAL": "\033[35m",  # Magenta
        }
        reset = "\033[0m"

        def format(self, record):
            levelname_color = self.level_colors.get(record.levelname, "")
            levelname = f"{levelname_color}{record.levelname}{self.reset}"
            record.levelname = levelname
            return super().format(record)

    # Define the log format
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    formatter = CustomFormatter(log_format, datefmt="%Y-%m-%d %H:%M:%S")

    # Configure the root logger
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    logging.basicConfig(level=logging.INFO, handlers=[handler])

    # Set levels for specific loggers
    logging.getLogger("curobo").setLevel(logging.WARNING)
    logging.getLogger("cutamp").setLevel(logging.DEBUG)
    logging.getLogger("__main__").setLevel(logging.DEBUG)
