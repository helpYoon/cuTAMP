"""The saved form of a motion plan, as ``--save_plan`` writes it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List

import numpy as np
import torch

from curobo.types import JointState

from cutamp.robots.model import HEADING_JOINT

if TYPE_CHECKING:
    from cutamp.robots.model import RobotModel


# The schema version raw_motion_plan writes.
RAW_SCHEMA_VERSION = "stage4-raw"


def raw_motion_plan(curobo_plan: List[Dict[str, Any]], model: "RobotModel") -> Dict[str, Any]:
    """Return a ``solve_curobo`` plan as planned: its schema, model, joint names, numpy segments and hand shapes."""
    names = list(model.joint_names)

    def frames(plan_js: JointState, heading) -> Dict[str, np.ndarray]:
        if plan_js.joint_names is None:
            raise ValueError("Motion plan segment has no joint names, so it cannot be put in the model's order")
        cols = [list(plan_js.joint_names).index(n) for n in names]
        out = {}
        for key in ("position", "velocity", "acceleration"):
            x = getattr(plan_js, key)
            if x is None:
                raise RuntimeError(f"Motion plan segment lacks native joint {key}; refusing to fabricate it")
            # One trajectory, so any leading dims are 1.
            out[key] = x.detach().reshape(x.shape[-2:])[:, cols].to(torch.float32).cpu().numpy()
            # The heading joint's column holds the segment's heading, at rest.
            first = np.full((len(out[key]), 1), heading if key == "position" else 0.0, dtype=np.float32)
            out[key] = np.concatenate((first, out[key]), axis=1)
        return out

    segments = []
    for entry in curobo_plan:
        segments.append({"arm": entry["arm"], "dt": float(entry["dt"]), "op_idx": entry["op_idx"],
                         "phase": entry["phase"], "gripper": entry["gripper"], **frames(entry["plan"], entry["heading"])})
        if "motion_source" in entry:
            segments[-1]["motion_source"] = entry["motion_source"]
        segments[-1]["head"] = entry["head"].detach().cpu().numpy().copy()
        if "step" in entry:
            # A step's record, its command, landing errors and source, as numpy.
            segments[-1]["step"] = {
                key: value.detach().cpu().numpy().copy() if torch.is_tensor(value) else value
                for key, value in entry["step"].items()
            }
    result = {"schema_version": RAW_SCHEMA_VERSION, "model": model.name,
              "joint_names": [HEADING_JOINT, *names], "segments": segments,
              "hand_shapes": {"joint_names": {arm: list(joints) for arm, joints in model.finger_joints.items()},
                              "open": list(model.fingers_open), "closed": list(model.fingers_closed)}}
    if any(s.get("step", {}).get("source") == "frozen_policy_world_model" for s in segments):
        result.update(motion_validation="model_predicted", head_joint_names=list(model.head_joints))
    return result
