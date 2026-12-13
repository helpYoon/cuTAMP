"""The plan ``--save_plan`` writes: :func:`raw_motion_plan` saves a ``solve_curobo`` plan as planned, schema
``"stage4-raw"``. See its docstring for the layout."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List

import numpy as np
import torch

from curobo.types import JointState

if TYPE_CHECKING:
    from cutamp.robots.model import RobotModel


# raw_motion_plan's schema_version: a plan as planned.
RAW_SCHEMA_VERSION = "stage4-raw"


def raw_motion_plan(curobo_plan: List[Dict[str, Any]], model: "RobotModel") -> Dict[str, Any]:
    """A ``solve_curobo`` plan as planned::

        {
            "schema_version": "stage4-raw",
            "model": model.name,                     # "t1_29dof" | "t2_31dof"
            "joint_names": [...],                    # the heading joint first on a robot that has one (the T2),
                                                     # then model.joint_names, the base's six joints included
            "segments": [{
                "arm": "left" | "right" | None,
                "dt": float,                         # s between frames: cuRobo's interpolation_dt
                "op_idx": int,                       # the segment's op in the plan skeleton
                "phase": "approach" | "insert" | "lift" | "back_out" | "retract" | "model_preparation" | "model_step_L"
                         | "model_step_R",
                "gripper": "close" | "open" | None,  # the gripper event at the segment's end
                "position": [T, n],                  # float32, in joint_names order
                "velocity": [T, n],
                "acceleration": [T, n],
                "head": [T, 2],                      # the head's angles: a step's as predicted, else held (head_series)
                "motion_source": str,                # an arm motion's only: what made it ("curobo", ...)
                # Step entries carry their source, the frozen policy and learned dynamics model.
                # A swing record also carries its foot, command, landing errors and hold ticks.
            }],
            # Each hand's shapes, for whoever executes the plan: its driven finger joints (the planner locks them, so
            # they are not among joint_names), and their values open (as planned) and closed (a "close" event's).
            "hand_shapes": {"joint_names": {"left": [...], "right": [...]}, "open": [...], "closed": [...]},
            # Only with a step from the frozen policy and learned dynamics model:
            "motion_validation": "model_predicted",
            "head_joint_names": list(model.head_joints),
        }

    The joint positions use the planner's columns; the head, which the planner locks, has its own array. A segment
    without native velocities or accelerations raises rather than having them fabricated.

    On a robot with a heading joint each segment's frames are as they were planned, in the heading of the stance the
    robot stands on (``entry["heading"]``, constant over the segment; a step's segments are the step model's, at
    heading 0): the first column holds that heading, and the base's six joints after it (x, y, z, pitch, roll, yaw)
    are the trunk's pose in the world frame turned by it about the world's origin (:mod:`cutamp.stepping.chart`). The
    robot's own chain, whose root is the heading joint, gives the world pose of any frame of a row. Two consecutive
    segments of different headings end and start on one pose, written in two headings. In the stance's heading the
    trunk's roll stays near 0, so the base's angles and their rates stay smooth through a deep bow on a stance that
    faces sideways in the world, where the world frame's own pitch and yaw jump by up to a full turn."""
    names = list(model.joint_names)
    charted = model.heading_joint is not None

    def frames(plan_js: JointState, heading) -> Dict[str, np.ndarray]:
        if plan_js.joint_names is None:
            raise ValueError("Motion plan segment has no joint names, so it cannot be put in the model's order")
        cols = [list(plan_js.joint_names).index(n) for n in names]
        out = {}
        for key in ("position", "velocity", "acceleration"):
            x = getattr(plan_js, key)
            if x is None:
                raise RuntimeError(f"Motion plan segment lacks native joint {key}; refusing to fabricate it")
            # One trajectory: any leading dims are 1.
            out[key] = x.detach().reshape(x.shape[-2:])[:, cols].to(torch.float32).cpu().numpy()
            if charted:  # the heading joint's column: the segment's heading, at rest
                first = np.full((len(out[key]), 1), heading if key == "position" else 0.0, dtype=np.float32)
                out[key] = np.concatenate((first, out[key]), axis=1)
        return out

    segments = []
    for entry in curobo_plan:
        segments.append({"arm": entry["arm"], "dt": float(entry["dt"]), "op_idx": entry["op_idx"],
                         "phase": entry["phase"], "gripper": entry["gripper"], **frames(entry["plan"], entry["heading"] if charted else None)})
        if "motion_source" in entry:
            segments[-1]["motion_source"] = entry["motion_source"]
        segments[-1]["head"] = entry["head"].detach().cpu().numpy().copy()
        if "step" in entry:
            # Preserve the exact command, landing errors and source.
            segments[-1]["step"] = {
                key: value.detach().cpu().numpy().copy() if torch.is_tensor(value) else value
                for key, value in entry["step"].items()
            }
    result = {"schema_version": RAW_SCHEMA_VERSION, "model": model.name,
              "joint_names": [model.heading_joint, *names] if charted else names, "segments": segments,
              "hand_shapes": {"joint_names": {arm: list(joints) for arm, joints in model.finger_joints.items()},
                              "open": list(model.fingers_open), "closed": list(model.fingers_closed)}}
    if any(s.get("step", {}).get("source") == "frozen_policy_world_model" for s in segments):
        result.update(motion_validation="model_predicted", head_joint_names=list(model.head_joints))
    return result
