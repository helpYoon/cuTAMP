"""Robot containers and loaders for cuTAMP (cuRobo single-MotionPlanner).

Every robot plans on one model type, :class:`~cutamp.robots.model.RobotModel`; the T1's is its real-leg planning
model (``REAL_LEGS``), the T2's ``load_t2()``'s, and ``load_model`` gives either by name. The ``RobotContainer``
holds the model, its kinematics + per-tool-frame gripper spheres / tool transforms.
"""

from dataclasses import dataclass
from typing import Dict

import torch

from curobo.kinematics import Kinematics
from curobo.types import DeviceCfg

from cutamp.config import ROBOTS

from .model import RobotModel, tool_from_ee, tool_link_spheres
from .t1 import (
    LEFT_TOOL_FRAME,
    REAL_LEGS,
    RIGHT_TOOL_FRAME,
    T1Model,
    get_t1_gripper_spheres,
    get_t1_kinematics,
    get_t1_tool_from_ee,
    load_t1_rerun,
)
# The model-generic names of the factories (their bodies read every robot fact from the model they are given).
from .t1 import get_t1_kinematics as get_kinematics
from .t1 import get_t1_motion_planner as get_motion_planner
from .t1 import load_t1_rerun as load_rerun
from .t1 import t1_curobo_cfg as curobo_cfg
from .t2 import T2_31DOF_DIR, load_t2


def load_model(name: str) -> RobotModel:
    """The planning model of the robot ``name``, one of ``cutamp.config.ROBOTS``: the T1's ``REAL_LEGS``, or the T2's
    (``load_t2``, read from its files only when first asked for)."""
    if name == "t1":
        return REAL_LEGS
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
    kin = get_kinematics(model, device_cfg)
    joint_limits = kin.get_joint_limits().position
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


load_t1_container = load_container
