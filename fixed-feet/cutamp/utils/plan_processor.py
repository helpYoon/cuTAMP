"""The plan ``--save_plan`` writes: :func:`raw_motion_plan` saves a ``solve_curobo`` plan as planned, schema
``"stage4-raw"``, until stage 6's schema-4 export (design 7.6). See its docstring for the layout."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Sequence

import numpy as np
import torch

from curobo.types import JointState

if TYPE_CHECKING:
    from cutamp.robots.t1 import T1Model


# raw_motion_plan's schema_version: a plan as planned, until stage 6's schema 4.
RAW_SCHEMA_VERSION = "stage4-raw"


def raw_motion_plan(
    curobo_plan: List[Dict[str, Any]],
    model: "T1Model",
    *,
    revo2_grasp_commands: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]] | None = None,
) -> Dict[str, Any]:
    """A ``solve_curobo`` plan as planned (decision 9), until stage 6's schema-4 export (design 7.6)::

        {
            "schema_version": "stage4-raw",
            "model": model.name,                     # "real_legs"
            "joint_names": list(model.joint_names),  # the base's six joints included
            "segments": [{
                "arm": "left" | "right" | None,
                "dt": float,                         # s between frames: cuRobo's interpolation_dt
                "op_idx": int,                       # the segment's op in the plan skeleton
                "phase": "approach" | "insert" | "lift" | "back_out" | "retract" | "model_preparation" | "model_step_L"
                         | "model_step_R",
                "gripper": "close" | "open" | None,  # the gripper event at the segment's end
                # Optional on gripper events: index into the request's grasp pool for this object and arm.
                "grasp_selection": {"object": str, "candidate_index": int},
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
        }

    The joint positions use the planner's columns. Predicted trajectories also preserve the two head angles
    in a separate per-frame array. Their motion_validation is model_predicted. A segment
    without native velocities or accelerations raises rather than having them fabricated.

    The optional Revo2 command pools must use the same object/arm keys and candidate
    order as the grasp provider for this request. Bindings are selected by the winning
    particle and preserved at the planned close and release boundaries.
    """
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
        segments.append({"arm": entry.get("arm"), "dt": float(entry["dt"]), "op_idx": entry["op_idx"],
                         "phase": entry["phase"], "gripper": entry["gripper"], **frames(entry["plan"]),
                         "planner_timing": None if fast is None else frames(fast["plan"])})
        if "motion_source" in entry:
            segments[-1]["motion_source"] = entry["motion_source"]
        if "grasp_selection" in entry:
            segments[-1]["grasp_selection"] = dict(entry["grasp_selection"])
        if "placement_target" in entry:
            segments[-1]["placement_target"] = entry["placement_target"]
        if "head" in entry:
            segments[-1]["head"] = entry["head"].detach().cpu().numpy().copy()
        if "step" in entry:
            # Preserve the exact command, landing errors and source.
            segments[-1]["step"] = {
                key: value.detach().cpu().numpy().copy() if torch.is_tensor(value) else value
                for key, value in entry["step"].items()
            }
    if revo2_grasp_commands is not None:
        _bind_revo2_commands(segments, revo2_grasp_commands)
    result = {"schema_version": RAW_SCHEMA_VERSION, "model": model.name, "joint_names": names, "segments": segments}
    if any(s.get("step", {}).get("source") == "frozen_policy_world_model" for s in segments):
        result.update(motion_validation="model_predicted", head_joint_names=["AAHead_yaw", "Head_pitch"])
    return result

def _bind_revo2_commands(segments, pools):
    held = {}
    for i, segment in enumerate(segments):
        event = segment["gripper"]
        if event not in ("close", "open"):
            continue
        arm = segment["arm"]
        selection = segment.get("grasp_selection")
        if arm not in ("left", "right") or selection is None:
            raise ValueError("Revo2 events require an arm and a selected grasp")
        name, index = selection["object"], selection["candidate_index"]
        if event == "open":
            placement = segment.get("placement_target")
            if held.pop(arm, None) != (name, index) or placement is None or placement["object"] != name:
                raise ValueError("Revo2 release must match its closing grasp and planned placement")
            segment["revo2_placement"] = placement
            continue
        pool = pools.get((name, arm), ())
        if arm in held or not 0 <= index < len(pool) or i == 0:
            raise ValueError(f"Cannot bind Revo2 grasp {index} for {name!r} with the {arm} hand")
        approach = segments[i - 1]
        if approach["arm"] != arm or approach["phase"] != "approach" or approach["gripper"] is not None:
            raise ValueError("Expected a same-arm approach immediately before Revo2 close")
        hand = pool[index]
        joints = list(hand["active_joint_names"])
        targets = [np.asarray(hand[key], dtype=float) for key in ("q_open", "q_grasp", "q_squeeze")]
        if (not joints or len(set(joints)) != len(joints) or not all(n.startswith(arm + "_") for n in joints)
                or any(q.shape != (len(joints),) or not np.isfinite(q).all() for q in targets)):
            raise ValueError(f"Invalid joint command for Revo2 grasp {index} with the {arm} hand")
        command = {"joint_names": joints, "start": targets[0].tolist(), "closure_mode": hand["closure_mode"]}
        approach["revo2_finger_command"] = {**command, "end_sequence": []}
        segment["revo2_finger_command"] = {**command, "end_sequence": [q.tolist() for q in targets[1:]]}
        held[arm] = name, index
