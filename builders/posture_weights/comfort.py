"""Measure, by forward kinematics, the robot's numbers in its comfort region's record: arm length, shoulders, ankles.

The record is ``human_posture_fit.json`` beside the robot's assets; ``cutamp.robots.model.read_comfort`` reads it.
"""

import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from builders.posture_lookup.build import planner_urdf
from cutamp.robots import curobo_cfg
from cutamp.robots.model import RobotModel, trunk_pose_from_q
from cutamp.task_planning.reachability import in_frame, stance_frame

#: The folder of people's measured reach curve and pick region.
HERE = Path(__file__).resolve().parent
ARM = "right"  # the arm whose length is measured
#: The links measured: the shoulders (left, right) and the trunk, the frame the others are read in.
LINKS = {"shoulders": ("left_shoulder_pitch_link", "right_shoulder_pitch_link"), "trunk": "trunk"}


def links(urdf, model: RobotModel, q, trunk=None) -> dict:
    """Return the world positions of the shoulders and the measured arm's tool at conf ``q``."""
    q = [float(v) for v in q]
    cfg = dict(zip(model.joint_names, q))
    urdf.update_cfg({j: cfg.get(j, 0.0) for j in urdf.actuated_joint_names})
    if trunk is None:
        trunk = trunk_pose_from_q(model, torch.tensor(q, dtype=torch.float64)[None])[0].numpy()

    def at(link):
        return (trunk @ urdf.get_transform(link, LINKS["trunk"]))[:3, 3]

    ls, rs = LINKS["shoulders"]
    return {"ls": at(ls), "rs": at(rs), "shoulder": at(rs), "tool": at(model.tool_frames[ARM])}


def arm_length(urdf, model: RobotModel) -> float:
    """Return the arm's length, the farthest the tool gets from the shoulder over random right-arm configurations."""
    arm = model.joint_names[model.right_arm]
    lim = {j.name: (j.limit.lower, j.limit.upper) for j in urdf.robot.joints if j.limit is not None}
    rng, best = np.random.default_rng(0), 0.0
    for _ in range(4000):
        cfg = dict(zip(model.joint_names, model.home))
        cfg.update({n: rng.uniform(*lim[n]) for n in arm})
        at = links(urdf, model, [cfg[n] for n in model.joint_names], trunk=np.eye(4))
        best = max(best, float(np.linalg.norm(at["tool"] - at["shoulder"])))
    return best


def _standing(model: RobotModel):
    """Return the measured links' positions at home, the home stance's frame, the soles' height and the ankles' x, y."""
    urdf = planner_urdf(model)
    at = links(urdf, model, model.home)  # leaves the URDF at home
    trunk = trunk_pose_from_q(model, torch.tensor(model.home, dtype=torch.float64)[None])[0].numpy()
    extra = curobo_cfg(model)["robot_cfg"]["kinematics"]["extra_links"]
    soles, heights, ankles = [], [], []
    for frame in model.sole_frames:
        x, y, z, qw, qx, qy, qz = extra[frame]["fixed_transform"]
        fixed = np.eye(4)
        fixed[:3, :3], fixed[:3, 3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix(), (x, y, z)
        ankle = trunk @ urdf.get_transform(extra[frame]["parent_link_name"], LINKS["trunk"])
        sole = ankle @ fixed
        soles.append([sole[0, 3], sole[1, 3], math.atan2(sole[1, 0], sole[0, 0])])
        heights.append(sole[2, 3])
        ankles.append(ankle[:2, 3])
    return at, stance_frame(np.array(soles)), float(np.mean(heights)), np.array(ankles)


def standing_shoulders(model: RobotModel) -> dict:
    """Return each arm's shoulder position at home, with x and y in the home stance's frame and z above the soles."""
    at, frame, height, _ = _standing(model)
    return {arm: [*in_frame(at[name][:2], frame).tolist(), float(at[name][2] - height)]
            for arm, name in (("left", "ls"), ("right", "rs"))}


def standing_ankle_x(model: RobotModel) -> float:
    """Return the x of the ankles' midpoint at home in the home stance's frame, in metres."""
    _, frame, _, ankles = _standing(model)
    return float(in_frame(ankles.mean(0), frame)[0])
