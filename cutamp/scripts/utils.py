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

"""The run's default cost weights and constraint tolerances, and its log setup."""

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
from cutamp.optimization.objective.balance import COM_TOL
from cutamp.stepping.stance import UNIT_M, UNIT_RAD


# Each constraint type's loss weights by cost name, where "default" covers every name of that type.
default_constraint_to_mult = {
    # KinematicConstraint has no entry because the IK projection holds its rows.
    StablePlacement.type: {"*_support": 2.0},
    FunctionalStability.type: {"default": 10.0},
    # A stepped plan's travel range and step bound rows.
    StepCommand.type: {"default": 1.0},
    # The learned model's pass-or-fail step tests, read by the checker and not added to the loss.
    StepTests.type: {"refresh_tests": 0.0},
    # The trunk's lean back past its limit, held by the IK projection and not added to the loss.
    NoLeanBack.type: {"lean_back": 0.0},
}


# Each constraint type's tolerances by cost name, where "default" covers every name of that type.
default_constraint_to_tol = {
    Collision.type: {"default": 1e-3},
    # The hand's and soles' tolerances, at cuRobo v0.9.0's MotionPlannerCfg.create defaults.
    KinematicConstraint.type: {
        "pos_err": UNIT_M, "rot_err": UNIT_RAD, "sole_pos_err": UNIT_M, "sole_rot_err": UNIT_RAD,
        "retract_sole_pos_err": UNIT_M, "retract_sole_rot_err": UNIT_RAD,
    },
    # The retract_* names are the retract confs' rows.
    Motion.type: {
        "joint_limit": 0.0,
        "self_collision": 0.0,
        "retract_joint_limit": 0.0,
        "retract_self_collision": 0.0,
    },
    StablePlacement.type: {
        # Matched by suffix, so every support surface shares them.
        "*_in_xy": 1e-3,
        "*_support": 1e-2,
    },
    # COM_TOL is the penalty on the region's boundary, so a conf on or inside it passes.
    FunctionalStability.type: {"default": COM_TOL},
    StepCommand.type: {"default": 0.0},
    StepTests.type: {"refresh_tests": 0.0},
    # Radians past projection.GN_LEAN_BACK.
    NoLeanBack.type: {"lean_back": 0.0},
}


def setup_logging():
    """Log to stdout with colored level names, cuTAMP at DEBUG and cuRobo at WARNING."""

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

    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    formatter = CustomFormatter(log_format, datefmt="%Y-%m-%d %H:%M:%S")

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    logging.basicConfig(level=logging.INFO, handlers=[handler])

    logging.getLogger("curobo").setLevel(logging.WARNING)
    logging.getLogger("cutamp").setLevel(logging.DEBUG)
    logging.getLogger("__main__").setLevel(logging.DEBUG)
