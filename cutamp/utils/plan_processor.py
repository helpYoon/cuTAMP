"""The plan ``--save_plan`` writes: :func:`raw_motion_plan` saves a ``solve_curobo`` plan as planned, schema
``"stage4-raw"``, until stage 6's schema-4 export. See its docstring for the layout."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List

import numpy as np
import torch

from curobo.types import JointState

if TYPE_CHECKING:
    from cutamp.robots.model import RobotModel


# raw_motion_plan's schema_version: a plan as planned, until stage 6's schema 4.
RAW_SCHEMA_VERSION = "stage4-raw"


def raw_motion_plan(curobo_plan: List[Dict[str, Any]], model: "RobotModel") -> Dict[str, Any]:
    """A ``solve_curobo`` plan as planned (decision 9), until stage 6's schema-4 export::

        {
            "schema_version": "stage4-raw",
            "model": model.name,                     # "real_legs" | "t2_31dof"
            "joint_names": list(model.joint_names),  # the base's six joints included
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
                # A segment the balance gate retimed (slowed down: it sets the pace, never faster than the planner):
                # the same segment at the motion planner's own timing, as the same three arrays ([T', n] at the
                # same dt); else None.
                "planner_timing": {"position", "velocity", "acceleration"} | None,
                # Step entries carry their source, the frozen policy and world model.
                # A swing record also carries its foot, command, landing errors and hold ticks.
            }],
            # Each hand's shapes, for whoever executes the plan: its driven finger joints (the planner locks them, so
            # they are not among joint_names), and their values open (as planned) and closed (a "close" event's).
            "hand_shapes": {"joint_names": {"left": [...], "right": [...]}, "open": [...], "closed": [...]},
        }

    The joint positions use the planner's columns. Predicted trajectories also preserve the two head angles
    in a separate per-frame array. Their motion_validation is model_predicted. A segment
    without native velocities or accelerations raises rather than having them fabricated."""
    names = list(model.joint_names)

    def frames(plan_js: JointState) -> Dict[str, np.ndarray]:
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
        return out

    segments = []
    for entry in curobo_plan:
        fast = entry.get("planner_timing")
        segments.append({"arm": entry["arm"], "dt": float(entry["dt"]), "op_idx": entry["op_idx"],
                         "phase": entry["phase"], "gripper": entry["gripper"], **frames(entry["plan"]),
                         "planner_timing": None if fast is None else frames(fast["plan"])})
        if "motion_source" in entry:
            segments[-1]["motion_source"] = entry["motion_source"]
        segments[-1]["head"] = entry["head"].detach().cpu().numpy().copy()
        if "step" in entry:
            # Preserve the exact command, landing errors and source.
            segments[-1]["step"] = {
                key: value.detach().cpu().numpy().copy() if torch.is_tensor(value) else value
                for key, value in entry["step"].items()
            }
    result = {"schema_version": RAW_SCHEMA_VERSION, "model": model.name, "joint_names": names, "segments": segments,
              "hand_shapes": {"joint_names": {arm: list(joints) for arm, joints in model.finger_joints.items()},
                              "open": list(model.fingers_open), "closed": list(model.fingers_closed)}}
    if any(s.get("step", {}).get("source") == "frozen_policy_world_model" for s in segments):
        result.update(motion_validation="model_predicted", head_joint_names=list(model.head_joints))
    return result
