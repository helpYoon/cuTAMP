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

"""Robot containers and loaders for cuTAMP (cuRobo single-MotionPlanner).

Every robot plans on one model type, :class:`~cutamp.robots.model.RobotModel`; the T1's is its planning
model (``T1``), the T2's ``load_t2()``'s, and ``load_model`` gives either by name, importing only that robot's module. The ``RobotContainer``
holds the model, its kinematics + per-tool-frame gripper spheres / tool transforms.
"""

from dataclasses import dataclass
from typing import Dict

import torch

from curobo.kinematics import Kinematics
from curobo.types import DeviceCfg

from cutamp.config import ROBOTS

from .model import RobotModel, tool_from_ee, tool_link_spheres
from .curobo import curobo_cfg, get_kinematics, get_motion_planner, load_rerun, strip_heading
from .t2 import load_t2


def load_model(name: str) -> RobotModel:
    """The planning model of the robot ``name``, one of ``cutamp.config.ROBOTS``: ``T1``, or the T2's
    (``load_t2``, read from its files only when first asked for)."""
    if name == "t1":
        from .t1 import T1
        return T1
    if name == "t2":
        return load_t2()
    raise ValueError(f"no robot {name!r}: the robots are {ROBOTS}")


@dataclass(frozen=True)
class RobotContainer:
    """Container for robot kinematics, gripper data, and tool frames.

    Each arm has a tool frame (``model.tool_frames``; T1's are ``left_base_link``, ``right_base_link``);
    ``tool_from_ee`` and ``gripper_spheres`` are dicts keyed by tool-frame
    name. The kinematics tracks more frames (the soles and stance).
    """

    model: RobotModel
    kinematics: Kinematics
    joint_limits: torch.Tensor  # [2, d]
    tool_from_ee: Dict[str, torch.Tensor]  # each [4, 4]
    gripper_spheres: Dict[str, torch.Tensor]  # each [n, 4]


def load_container(model: RobotModel, device_cfg: DeviceCfg) -> RobotContainer:
    """The robot on ``model``, as a single robot with a tool frame per arm."""
    # The planner's own kinematics: the heading joint free where the model has one, so each posture is read in its
    # own chart (curobo.joint_state); the limits are the model's joints'.
    kin = get_kinematics(model, device_cfg, unlock_heading=True)
    joint_limits = strip_heading(kin, kin.get_joint_limits().position)
    assert joint_limits.shape[0] == 2

    tools = tool_from_ee(model, device_cfg)
    spheres = {frame: tool_link_spheres(model, arm, device_cfg) for arm, frame in model.tool_frames.items()}

    return RobotContainer(
        model=model,
        kinematics=kin,
        joint_limits=joint_limits,
        tool_from_ee=tools,
        gripper_spheres=spheres,
    )

