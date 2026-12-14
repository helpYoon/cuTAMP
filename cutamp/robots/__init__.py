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

"""The robot's planning model loader and its container of kinematics and tool transforms."""

from dataclasses import dataclass
from typing import Dict

import torch

from curobo.kinematics import Kinematics
from curobo.types import DeviceCfg

from .model import RobotModel, tool_from_ee
from .curobo import curobo_cfg, get_kinematics, get_motion_planner, load_rerun, strip_heading
from .t2 import load_t2

__all__ = ["RobotContainer", "RobotModel", "curobo_cfg", "get_kinematics", "get_motion_planner", "load_container",
           "load_rerun", "load_t2"]

@dataclass(frozen=True)
class RobotContainer:
    """The robot's model, kinematics, joint limits and per-tool-frame tool transforms."""

    model: RobotModel
    kinematics: Kinematics
    joint_limits: torch.Tensor  # [2, d] lower and upper position limits
    tool_from_ee: Dict[str, torch.Tensor]  # tool frame -> [4, 4] tool transform


def load_container(model: RobotModel, device_cfg: DeviceCfg) -> RobotContainer:
    """Return the container for ``model``, with kinematics whose heading joint is free."""
    kin = get_kinematics(model, device_cfg, unlock_heading=True)
    joint_limits = strip_heading(kin, kin.get_joint_limits().position)
    assert joint_limits.shape[0] == 2

    tools = tool_from_ee(model, device_cfg)

    return RobotContainer(
        model=model,
        kinematics=kin,
        joint_limits=joint_limits,
        tool_from_ee=tools,
    )

