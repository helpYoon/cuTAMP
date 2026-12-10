"""Fit a robot's human posture weights to the human reach curve, and measure its cut.

Each of the nine bins of ``human_reach_curve.json`` (BONES-SEED's planted-feet, one-hand reaches) gives a hand target:
the bin's median vector from the standing shoulder, in the people's arm lengths, scaled by the robot's arm length and
put ahead of the robot's own standing right shoulder (:func:`targets`). The planner's IK settles a posture for it as it
settles a plan's (:func:`~cutamp.optimization.ik.projection.settled_posture`, the hand's position only: the people's
wrists were measured, not their hand's turn), from home on the home stance, and the posture is measured as the
people's were (:func:`measure`): chest turn, pelvis turn, forward bend, arm extension.

The fit (:func:`fit`) moves one weight per group of ``human_posture.json`` (the arms' stays 1) until bins 0 to 7 match
people (:func:`loss`): CMA-ES, each generation's weight sets settled in one batched solve (:func:`tables`). A robot
with people's own postures at their reaches (``t2_human_reach_postures.json``, :func:`reach_postures`: the T2's, from
bfm_wm's retargeted BONES-SEED clips; the file records its sources) is fitted to those instead: each reach's full hand
pose settled from standing in the ground scene (:func:`settle_reaches`), its base, waist and leg joints compared with
the person's (:func:`joint_misfits`), with a penalty on extreme weights (:func:`weight_penalty`); its record adds
that misfit and a per-band table (:func:`band_table`). The cut
is bin 7's posture cost (1.3 to 1.5 arm lengths, the farthest reach people make short of a full stretch) for either.
A fit writes its weights into the robot's ``human_posture.json`` (which the IK reads and the step set's fingerprint
hashes); every run writes its record, the cut, the misfit and the table, into
``human_posture_fit.json`` beside it, with the sha1 of the weights it was measured on
(:func:`~cutamp.robots.model.posture_sha1`, of the parsed weights, not the file's bytes;
:func:`~cutamp.robots.model.read_posture_cut` refuses a record of other weights). ``--keep-weights`` measures the
file's own weights and leaves the weights file alone, so re-measuring a robot never makes its step set stale. Both
modes run where the record is missing or stale (:func:`load`).

The arm length, the links, ``measure``, the targets and the loss are ported from an earlier what-if study ("the
what-if" below), on the planner's own IK with nothing patched, for both robots.

usage (GPU, under the lock), from the repository root: python -B -m builders.posture_weights.fit --robot t1|t2
[--keep-weights]
"""

import argparse
import copy
import dataclasses
import datetime
import hashlib
import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yourdfpy
from curobo.config_io import load_yaml
from scipy.spatial.transform import Rotation

from cutamp.robots import load_container, load_model
from cutamp.robots.model import RobotModel, posture_fit_path, posture_sha1, trunk_pose_from_q
from cutamp.stepping.chart import ROOM
from cutamp.task_planning.reachability import yaw_rotation, stance_frame

HERE = Path(__file__).resolve().parent
#: How people share a standing reach between the arm and the trunk, by distance (BONES-SEED, 768 reaches at table to
#: chest height with the feet planted).
CURVE_PATH = HERE / "human_reach_curve.json"
ARM = "right"  # the arm that reaches; the people's reaches are one-handed, mirrored to it (targets)
#: Bins 0 to 7 are fitted; bin 8 (1.5 arm lengths and beyond, a reach with a full stretch and a deep bend) is reported,
#: not fitted: the what-if's choice.
FIT_BINS = 8
CUT_BIN = 7  # 1.3 to 1.5 arm lengths: the farthest reach people make short of a full stretch
#: The links measured, the URDF joints' child links: the shoulders' and the hips' (left, right), the neck's, the
#: trunk's.
LINKS = {
    "t1": {"shoulders": ("AL1", "AR1"), "hips": ("Hip_Pitch_Left", "Hip_Pitch_Right"), "neck": "H1", "trunk": "Trunk"},
    "t2": {"shoulders": ("left_shoulder_pitch_link", "right_shoulder_pitch_link"),
           "hips": ("left_hip_pitch_link", "right_hip_pitch_link"), "neck": "head_yaw_link", "trunk": "trunk"},
}
#: The loss's scales: 10 deg for an angle, 0.05 of the arm, 1 cm off the target. The what-if's, not derived.
ANGLE_SCALE, ARM_SCALE, MISS_SCALE = 10.0, 0.05, 0.01


def posture_file(model: RobotModel) -> Path:
    return model.cfg_path.parent / "human_posture.json"


def reach_postures(model: RobotModel):
    """The robot's people's postures at their reaches (``<robot>_human_reach_postures.json`` here), or ``None``
    where it has none (the T1: bfm_wm has no T1 reaches)."""
    path = HERE / f"{model.robot}_human_reach_postures.json"
    return json.loads(path.read_text()) if path.exists() else None


@lru_cache(maxsize=4)
def _load_urdf(path: str) -> yourdfpy.URDF:
    return yourdfpy.URDF.load(path, load_meshes=False)


def planner_urdf(model: RobotModel) -> yourdfpy.URDF:
    """The robot's planner URDF (the cuRobo config's ``urdf_path``), loaded once a process."""
    kin = load_yaml(str(model.cfg_path))["robot_cfg"]["kinematics"]
    return _load_urdf(str(model.asset_root / kin["urdf_path"]))


def links(urdf, model: RobotModel, q, trunk=None) -> dict:
    """World positions of the measured links and the tool at conf ``q`` (``[dof]``, the model's joint order). The URDF's
    poses are the trunk's: the base joints are cuRobo extra links, so the trunk is placed by
    :func:`~cutamp.robots.model.trunk_pose_from_q` (``trunk`` ``[4, 4]`` overrides it)."""
    q = [float(v) for v in q]
    cfg = dict(zip(model.joint_names, q))
    urdf.update_cfg({j: cfg.get(j, 0.0) for j in urdf.actuated_joint_names})
    if trunk is None:
        trunk = trunk_pose_from_q(model, torch.tensor(q, dtype=torch.float64)[None])[0].numpy()
    names = LINKS[model.robot]

    def at(link):
        return (trunk @ urdf.get_transform(link, names["trunk"]))[:3, 3]

    (ls, rs), (lh, rh) = names["shoulders"], names["hips"]
    return {"ls": at(ls), "rs": at(rs), "lh": at(lh), "rh": at(rh), "neck": at(names["neck"]),
            "shoulder": at(rs), "tool": at(model.tool_frames[ARM])}  # the reaching (right) arm's


def arm_length(urdf, model: RobotModel, samples: int = 4000, seed: int = 0) -> float:
    """The arm's length: the farthest the tool gets from the shoulder over ``samples`` uniform configurations of the
    right arm's joints (``model.right_arm``) in the URDF's limits, the rest at home. 4000 and seed 0 are the what-if's
    choices."""
    arm = model.joint_names[model.right_arm]
    lim = {j.name: (j.limit.lower, j.limit.upper) for j in urdf.robot.joints if j.limit is not None}
    rng, best = np.random.default_rng(seed), 0.0
    for _ in range(samples):
        cfg = dict(zip(model.joint_names, model.home))
        cfg.update({n: rng.uniform(*lim[n]) for n in arm})
        at = links(urdf, model, [cfg[n] for n in model.joint_names], trunk=np.eye(4))
        best = max(best, float(np.linalg.norm(at["tool"] - at["shoulder"])))
    return best


def _standing(model: RobotModel):
    """The robot at home: the measured links' world positions, the home stance's frame, the soles' height and the two
    ankles' ``[2, 2]`` world x, y (the origins of the links the soles hang from: the last ankle joints')."""
    urdf = planner_urdf(model)
    at = links(urdf, model, model.home)  # leaves the URDF at home
    trunk = trunk_pose_from_q(model, torch.tensor(model.home, dtype=torch.float64)[None])[0].numpy()
    extra = load_yaml(str(model.cfg_path))["robot_cfg"]["kinematics"]["extra_links"]
    soles, heights, ankles = [], [], []
    for frame in model.sole_frames:
        x, y, z, qw, qx, qy, qz = extra[frame]["fixed_transform"]
        fixed = np.eye(4)
        fixed[:3, :3], fixed[:3, 3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix(), (x, y, z)
        ankle = trunk @ urdf.get_transform(extra[frame]["parent_link_name"], LINKS[model.robot]["trunk"])
        sole = ankle @ fixed
        soles.append([sole[0, 3], sole[1, 3], math.atan2(sole[1, 0], sole[0, 0])])
        heights.append(sole[2, 3])
        ankles.append(ankle[:2, 3])
    return at, stance_frame(np.array(soles)), float(np.mean(heights)), np.array(ankles)


def standing_shoulders(model: RobotModel) -> dict:
    """Per arm, its shoulder's ``[x, y, z]`` at home, metres: ``x, y`` in the frame of the home stance and ``z`` above
    the soles. What the plan search carries with the feet to measure a reach from
    (:class:`~cutamp.robots.model.ComfortReach`)."""
    at, frame, height, _ = _standing(model)
    return {arm: [*((at[name][:2] - frame[:2]) @ yaw_rotation(-frame[2])).tolist(), float(at[name][2] - height)]
            for arm, name in (("left", "ls"), ("right", "rs"))}


def standing_ankle_x(model: RobotModel) -> float:
    """The x of the ankles' midpoint at home in the frame of the home stance, metres: where people's low pick spot is
    measured from (:class:`~cutamp.robots.model.ComfortReach`)."""
    _, frame, _, ankles = _standing(model)
    return float(((ankles.mean(0) - frame[:2]) @ yaw_rotation(-frame[2]))[0])


def _yaw_deg(left_minus_right) -> float:
    """The heading of a left-to-right line, deg: 0 when the left point is straight left (+y) of the right one."""
    return math.degrees(math.atan2(-left_minus_right[0], left_minus_right[1]))


def measure(urdf, model: RobotModel, q, ref: dict) -> dict:
    """The posture ``q`` measured as the people's were: ``chest`` turn (the shoulders' line), ``pelvis`` turn (the hips'
    line) and forward ``bend`` (the hips-to-neck line), deg, each from ``ref``'s; ``arm``, the tool's distance from the
    shoulder over ``ref["arm_length"]``; and ``hand``, the tool's world position."""
    at = links(urdf, model, q)
    spine = at["neck"] - (at["lh"] + at["rh"]) / 2
    return {"chest": _yaw_deg(at["ls"] - at["rs"]) - ref["chest"],
            "pelvis": _yaw_deg(at["lh"] - at["rh"]) - ref["pelvis"],
            "bend": math.degrees(math.atan2(spine[0], spine[2])) - ref["bend"],
            "arm": float(np.linalg.norm(at["tool"] - at["shoulder"])) / ref["arm_length"], "hand": at["tool"]}


def targets(curve: dict, shoulder0, L: float) -> np.ndarray:
    """``[bins, 3]`` world hand targets: ``shoulder0 + L * (vx, -vy, vz)`` of each bin's ``target_vec_arm_lengths``
    (people's arm lengths). The people's sideways part is positive toward the reaching side; the robot's right arm's
    side is -y."""
    vec = np.array([b["target_vec_arm_lengths"] for b in curve["bins"]], dtype=np.float64)
    return np.asarray(shoulder0, dtype=np.float64) + L * np.stack([vec[:, 0], -vec[:, 1], vec[:, 2]], -1)


def loss(rows, curve: dict) -> float:
    """The misfit of bins 0 to 7 to people: each measure's difference by its scale, squared, summed, plus the miss."""
    total = 0.0
    for row, b in list(zip(rows, curve["bins"]))[:FIT_BINS]:
        total += ((row["chest"] - b["chest_turn_deg"]) / ANGLE_SCALE) ** 2 \
            + ((row["pelvis"] - b["pelvis_turn_deg"]) / ANGLE_SCALE) ** 2 \
            + ((row["bend"] - b["bend_fwd_deg"]) / ANGLE_SCALE) ** 2 \
            + ((row["arm"] - b["arm_extension"]) / ARM_SCALE) ** 2 + (row["miss"] / MISS_SCALE) ** 2
    return total


def reach_world(model: RobotModel, height: float = 0.2):
    """blocks with its table lowered to 0.2 m (``run_cutamp --surface_height 0.2``), out of the reaches' way, on
    ``model``, at its home, with no grasps; ``height`` 0 is blocks as it is, its blocks on the floor (the ground
    scene the joint-data fit settles people's reaches in, as its what-if did)."""
    from curobo.types import DeviceCfg

    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.problem.utils import load_env, raise_surface_height, resolve_env_path

    env = raise_surface_height(load_env(resolve_env_path("blocks")), height)
    dc = DeviceCfg()
    return TAMPWorld(env=env, device_cfg=dc, robot=load_container(model, dc),
                     q_init=torch.as_tensor(model.home, dtype=torch.float32, device=dc.device), grasps={})


def with_model(world, model: RobotModel):
    """``world``, or a shallow copy of it on ``model`` (a weights-only ``dataclasses.replace`` of its own)."""
    if model is world.model:
        return world
    trial = copy.copy(world)
    trial.robot_container = dataclasses.replace(world.robot_container, model=model)
    return trial


def with_weights(model: RobotModel, groups: dict, weights: dict) -> RobotModel:
    """``model`` with ``weights`` (group -> weight) on the joints of ``groups`` (``human_posture.json``'s); every other
    joint (the arms') keeps its own."""
    of = {n: g for g, spec in groups.items() for n in spec["joints"]}
    w = tuple(float(weights[of[n]]) if n in of else x for n, x in zip(model.joint_names, model.posture_weights))
    return dataclasses.replace(model, posture_weights=w)


#: Per robot (its cuRobo YAML): the arm length, the standing right shoulder and home's measures. They depend on the URDF
#: and home only, which a weights-only replace of the model leaves alone.
_GEOMETRY = {}


def _geometry(model: RobotModel):
    if model.cfg_path not in _GEOMETRY:
        urdf = planner_urdf(model)
        L = arm_length(urdf, model)
        zero = {"chest": 0.0, "pelvis": 0.0, "bend": 0.0, "arm_length": L}
        ref = {**measure(urdf, model, model.home, zero), "arm_length": L}
        _GEOMETRY[model.cfg_path] = L, links(urdf, model, model.home)["shoulder"], ref
    return _GEOMETRY[model.cfg_path]


def _settle(world, goal, weights=None):
    """``(q, stances)``: the posture the IK settles for each hand target of ``goal`` ``[n, 3]`` from home on the home
    stance, the hand's position only; ``weights`` ``[n, dof]`` gives each row its own joint weights."""
    from cutamp.optimization.ik.projection import settled_posture
    from cutamp.optimization.objective.balance import hand_poses
    from cutamp.stepping.stance import planar

    n = len(goal)
    q0 = world.q_init[None].repeat(n, 1)
    stances = planar(world.stance_soles)[None].repeat(n, 1, 1)
    target = hand_poses(world, q0, ARM, heading=ROOM)
    target[:, :3, 3] = torch.as_tensor(goal, dtype=target.dtype, device=target.device)
    return settled_posture(world, q0, target, ARM, stances, position_only=True, weights=weights,
                           heading=ROOM), stances


def _measured(model: RobotModel, curve: dict, q, goal, cost) -> list:
    """One table's rows: each bin's settled posture ``q`` measured, with its ``miss`` (m), ``q`` and ``cost``."""
    urdf, ref = planner_urdf(model), _geometry(model)[2]
    rows = []
    for b, qi, gi, ci in zip(curve["bins"], q, goal, cost):
        m = measure(urdf, model, qi, ref)
        rows.append({"target_arm_lengths": b["target_arm_lengths"],
                     **{k: m[k] for k in ("chest", "pelvis", "bend", "arm")},
                     "miss": float(np.linalg.norm(m["hand"] - gi)), "cost": float(ci), "q": qi})
    return rows


def table(world, model: RobotModel):
    """``(rows, loss)``: for each bin's target, the posture the IK settles on ``model`` (its weights) from home on the
    home stance, measured; each row holds the measures, the ``miss`` (m), the posture ``q`` and its ``cost``
    (:func:`~cutamp.optimization.objective.posture_cost.posture_cost`)."""
    from cutamp.optimization.objective.posture_cost import posture_cost

    world = with_model(world, model)
    curve = json.loads(CURVE_PATH.read_text())
    L, shoulder0, _ = _geometry(model)
    goal = targets(curve, shoulder0, L)
    q, stances = _settle(world, goal)
    rows = _measured(model, curve, q.cpu().numpy(), goal, posture_cost(q, stances, model, heading=ROOM).cpu().numpy())
    return rows, loss(rows, curve)


def tables(world, model: RobotModel, weight_sets) -> list:
    """``[(rows, loss)]``, :func:`table`'s for each of ``weight_sets`` (each ``{group: weight}``, as
    :func:`with_weights` takes), all settled in ONE batched solve: every set's bins are rows of one call, each row on
    its own set's joint weights (``settled_posture``'s ``weights``). The solve's time grows little with its rows, so a
    population of weight sets costs about what one set does; that is what makes the fit fast."""
    from cutamp.optimization.objective.posture_cost import posture_offset, standing_posture

    world = with_model(world, model)
    groups = json.loads(posture_file(model).read_text())["groups"]
    curve = json.loads(CURVE_PATH.read_text())
    L, shoulder0, _ = _geometry(model)
    goal = targets(curve, shoulder0, L)
    n = len(goal)
    w = torch.tensor([with_weights(model, groups, ws).posture_weights for ws in weight_sets], dtype=torch.float64,
                     device=world.q_init.device).repeat_interleave(n, 0)                    # [sets * n, dof]
    q, stances = _settle(world, np.tile(goal, (len(weight_sets), 1)), weights=w)
    cost = (posture_offset(q, standing_posture(model, stances, heading=ROOM), model) ** 2 * w).sum(-1).cpu().numpy()
    q = q.cpu().numpy()
    out = []
    for k in range(len(weight_sets)):
        rows = _measured(model, curve, q[k * n:(k + 1) * n], goal, cost[k * n:(k + 1) * n])
        out.append((rows, loss(rows, curve)))
    return out


# --- The joint-data misfit, for a robot with people's postures at their reaches (reach_postures: the T2's) ---
#: A reach counts as reached within 5 mm and 0.05 rad of the hand's pose: the what-if's, not derived.
REACHED_M, REACHED_RAD = 0.005, 0.05


#: The scene the joint-data fit settles people's reaches in: blocks as it is, its blocks on the floor, no table
#: (``reach_world(model, 0.0)``), as its what-if did.
GROUND_SCENE = "blocks"


def _scene(env) -> tuple:
    """``env``'s name and its objects' kinds, names and poses, to tell one scene from another."""
    return env.name, sorted((type(o).__name__, o.name, tuple(o.pose)) for o in [*env.statics, *env.movables])


def settle_reaches(world, model: RobotModel, weight_sets, people: dict) -> tuple:
    """``(q, pos, rot)``, ``[sets * M, ...]``: for each of ``weight_sets`` (each ``{group: weight}``, as :func:`tables`
    takes) and each of the M reaches of ``people`` (:func:`reach_postures`), the posture the IK settles for the
    person's full hand pose from home on the home stance, as the planner settles a grasp, all in ONE batched solve; and
    the hand's position (m) and rotation (rad) misses. ``world`` must be the ground scene (:data:`GROUND_SCENE`,
    :func:`reach_world` at 0); any other is a ``ValueError``, before any solve."""
    from cutamp.optimization.ik.projection import settled_posture
    from cutamp.optimization.objective.balance import hand_poses
    from cutamp.problem.utils import load_env, resolve_env_path
    from cutamp.stepping.stance import planar
    from cutamp.utils.common import curobo_pose_error

    if _scene(world.env) != _scene(load_env(resolve_env_path(GROUND_SCENE))):
        raise ValueError(f"people's reaches are settled in the ground scene ({GROUND_SCENE} as it is, "
                         f"reach_world(model, 0.0)), not in {world.env.name} with "
                         f"{', '.join(o.name for o in world.env.statics)}")

    groups = json.loads(posture_file(model).read_text())["groups"]
    qh = torch.tensor([r["q"] for r in people["reaches"]], dtype=torch.float32, device=world.device)
    w = torch.tensor([with_weights(model, groups, ws).posture_weights for ws in weight_sets], dtype=torch.float64,
                     device=world.device).repeat_interleave(len(qh), 0)                     # [sets * M, dof]
    q0 = world.q_init[None].repeat(len(w), 1)
    target = hand_poses(world, qh, ARM, heading=ROOM).detach().repeat(len(weight_sets), 1, 1).to(q0)
    q = settled_posture(world, q0, target, ARM, planar(world.stance_soles)[None].repeat(len(w), 1, 1), weights=w,
                        heading=ROOM)
    return (q, *curobo_pose_error(hand_poses(world, q, ARM, heading=ROOM), target))


def compared_joints(model: RobotModel) -> list:
    """The joints the joint-data misfit compares (indices in the model's order): every one but the arms', on the T2
    the base's six, the waist's three and the legs' twelve. The arms are not compared: the retargeter's arm and the
    IK's may differ by the arm's redundancy."""
    joints = range(len(model.joint_names))
    arms = set(joints[model.left_arm]) | set(joints[model.right_arm])
    return [i for i in joints if i not in arms]


def joint_misfits(q, pos, people: dict, model: RobotModel) -> np.ndarray:
    """``[sets]``: each weight set's misfit to ``people``'s postures (:func:`settle_reaches`' ``q`` and hand miss
    ``pos``): over :func:`compared_joints`, each one's difference from the person's (the base yaw wrapped) over its
    spread, squared and summed, plus (hand miss / 1 cm) squared; the mean over the reaches. The spread is the reach
    file's ``spread``: each compared joint's standard deviation over ALL the candidate reaches the file's were drawn
    from, so the misfit's units do not depend on which reaches were drawn. A set with a non-finite posture scores
    infinity. A file without a spread, with one of another length, or with a joint that never moves (no spread) is
    a ``ValueError``."""
    from cutamp.optimization.objective.posture_cost import posture_offset

    qh = torch.tensor([r["q"] for r in people["reaches"]], dtype=torch.float64, device=q.device)
    cols = compared_joints(model)
    m = len(qh)
    if len(people.get("spread", ())) != len(cols):
        raise ValueError(f"the reach file's spread has {len(people.get('spread', ()))} entries for {len(cols)} "
                         "compared joints: the joint-data misfit divides each joint's difference by its spread")
    names = [model.joint_names[c] for c in cols]
    if people.get("spread_joints") != names:
        raise ValueError("the reach file's spread_joints are not the model's compared joints in order: the "
                         "joint-data misfit divides each joint's difference by its spread")
    spread = torch.tensor(people["spread"], dtype=torch.float64, device=q.device)
    still = [model.joint_names[c] for c, s in zip(cols, spread.tolist()) if not s > 0]
    if still:
        raise ValueError(f"the reach file's spread is not positive in {', '.join(still)}: the joint-data misfit "
                         "divides each joint's difference by its spread")
    d = posture_offset(q, qh.repeat(len(q) // m, 1), model)[:, cols]
    per = ((d / spread) ** 2).sum(-1) + (pos.double() / MISS_SCALE) ** 2
    values = per.view(-1, m).mean(1)
    finite = torch.isfinite(q).all(-1).view(-1, m).all(1) & torch.isfinite(values)
    return torch.where(finite, values, torch.inf).cpu().numpy()


def deepest_bow(model: RobotModel, people: dict) -> float:
    """People's deepest bow on ``model``'s body, rad: the median forward lean
    (:func:`cutamp.optimization.objective.plan_costs.forward_lean`) of ``people``'s reaches in each hand-height band,
    the largest of those. The IK's refreshes pull the trunk upright only past it (``RobotModel.deepest_bow``)."""
    from cutamp.optimization.objective.plan_costs import forward_lean

    q = torch.tensor([r["q"] for r in people["reaches"]], dtype=torch.float64)
    lean = forward_lean(q, torch.zeros(len(q), 2, 3, dtype=torch.float64), model, heading=ROOM).numpy()
    band = np.array([r["band"] for r in people["reaches"]])
    return float(max(np.median(lean[band == k]) for k in np.unique(band)))


def band_table(model: RobotModel, people: dict, q, pos, rot) -> list:
    """Per hand-height band of ``people``: the people's and the robot's (``q`` ``[M, dof]``, one weight set) medians of
    the base's drop below home (m), the trunk's pitch, the knees', the waist's pitch and the hips' pitch (deg; the knees
    and hips the mean of left and right), and how many of the band's n reaches the hand reached (``pos``, ``rot``
    within :data:`REACHED_M`, :data:`REACHED_RAD`)."""
    at = {n: i for i, n in enumerate(model.joint_names)}
    home_z = model.home[at["base_j_z"]]

    def measured(x):
        x = x.double().cpu()
        deg = lambda *names: torch.rad2deg(x[:, [at[n] for n in names]].mean(1)).numpy()
        return {"base_drop_m": (home_z - x[:, at["base_j_z"]]).numpy(), "trunk_pitch_deg": deg("base_j_pitch"),
                "knee_deg": deg("left_knee_pitch_joint", "right_knee_pitch_joint"),
                "waist_pitch_deg": deg("waist_pitch_joint"),
                "hip_pitch_deg": deg("left_hip_pitch_joint", "right_hip_pitch_joint")}

    theirs = measured(torch.tensor([r["q"] for r in people["reaches"]], dtype=torch.float64))
    ours = measured(q)
    band = np.array([r["band"] for r in people["reaches"]])
    reached = ((pos < REACHED_M) & (rot < REACHED_RAD)).cpu().numpy()
    edges = people["band_edges_m"]
    return [{"band": k, "hand_z_m": edges[k:k + 2],
             **{key: {"people": float(np.median(theirs[key][band == k])),
                      "robot": float(np.median(ours[key][band == k]))} for key in theirs},
             "reached": int(reached[band == k].sum()), "n": int((band == k).sum())} for k in range(len(edges) - 1)]


def cma_es(evaluate, x0, sigma: float, popsize: int, max_evals: int, xtol: float, ftol: float = 0.0, seed: int = 0):
    """``(best, value, evals)``: the least point ``evaluate`` was given, by CMA-ES, the (mu/mu_w, lambda) evolution
    strategy with its default parameters (Hansen, "The CMA Evolution Strategy: A Tutorial", arXiv:1604.00772, its
    equations 38 to 47 and table 1). ``evaluate`` values a whole population ``[popsize, n]`` in one call and returns
    ``[popsize]``. The search starts at ``x0`` with step ``sigma`` and ends when the population's longest axis is
    shorter than ``xtol``, when the generations' best values over the last ``10 + ceil(30 n / popsize)`` generations
    lie within less than ``ftol`` of each other (the tutorial's TolHistFun stop, appendix B.3; 0, the default, turns
    it off), or when another generation would pass ``max_evals``."""
    rng = np.random.default_rng(seed)
    n, mu = len(x0), popsize // 2
    w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / float((w ** 2).sum())
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    mean, cov, pc, ps = np.array(x0, dtype=np.float64), np.eye(n), np.zeros(n), np.zeros(n)
    best, value, evals, generation = mean.copy(), math.inf, 0, 0
    history, span = [], 10 + math.ceil(30 * n / popsize)                # each generation's best value
    while evals + popsize <= max_evals:
        d2, b = np.linalg.eigh(cov)
        d = np.sqrt(np.maximum(d2, 1e-20))
        if sigma * d.max() < xtol or (len(history) >= span and np.ptp(history[-span:]) < ftol):  # an inf: never
            break
        y = (rng.standard_normal((popsize, n)) * d) @ b.T                # each row B D z, z ~ N(0, I)
        x = mean + sigma * y
        f = np.asarray(evaluate(x), dtype=np.float64)
        evals, generation = evals + popsize, generation + 1
        order = np.argsort(f)                                           # a nan sorts last
        history.append(float(f[order[0]]))
        if f[order[0]] < value:
            best, value = x[order[0]].copy(), float(f[order[0]])
        chosen = y[order[:mu]]
        step = w @ chosen
        mean = mean + sigma * step
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (b @ ((b.T @ step) / d))
        norm = float(np.linalg.norm(ps))
        hsig = norm / math.sqrt(1 - (1 - cs) ** (2 * generation)) / chi < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * step
        cov = ((1 - c1 - cmu) * cov + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * cov)
               + cmu * (chosen.T * w) @ chosen)
        sigma *= math.exp((cs / damps) * (norm / chi - 1))
    return best, value, evals


#: The fit's population and its budget of weight sets: 64 a generation (Hansen's default for six weights is 9; the
#: batched solve values 64 in about the time of one, and a wider population searches more of the space), at most 64
#: generations. This script's choices, not derived.
POPULATION, MAX_EVALS = 64, 4096
#: The joint-data fit's budget (a robot with people's postures at its reaches, the T2): 128 generations of 64 weight
#: sets, about 18 minutes at 8.6 s a generation for 120 reaches (a generation's time grows with the reaches). Its
#: ftol stop rarely fires (a generation's best is noisier than 0.05), so the budget is its practical end. The reason
#: is the misfit curve of an earlier fit on 48 reaches: 72.6 at all ones; the best 20.57 at generation 10, 19.39 at
#: 64, 18.84 at 100, 18.70 at 200, 18.63 at 302. After 100 generations it has all but about 0.2 of what it reaches at
#: 302. A choice, not derived; the nine-bin fit keeps MAX_EVALS.
JOINT_MAX_EVALS = 128 * POPULATION
#: The joint-data fit's penalty on extreme weights: this times the mean squared natural log of the weights, added to
#: the misfit the search minimises (0 at all ones). People's reaches leave several weights undetermined: without a
#: penalty the leg weights run to 1e-7 and the IK no longer settles (plans 19% slower on the benchmark, 2026-12-10).
#: Chosen among 0.01, 0.03, 0.1 and 0.3 by the misfit on 120 floor reaches of clips the fit never saw: 38.9, 36.5,
#: 37.7, 60.3. 0.1 is the strongest that costs nothing there. A measured choice, not derived.
WEIGHT_PENALTY = 0.1


def weight_penalty(x) -> np.ndarray:
    """``[sets]``: :data:`WEIGHT_PENALTY` times the mean squared log-weight of each row of ``x`` ``[sets, n]``."""
    return WEIGHT_PENALTY * (np.asarray(x) ** 2).mean(1)


def fit(world, model: RobotModel, max_evals: int | None = None, popsize: int = POPULATION) -> dict:
    """``{group: weight}`` of ``human_posture.json``'s groups that best fit people: CMA-ES (:func:`cma_es`) in
    log-weight from 0 (every weight 1) with step 1.5, each generation's ``popsize`` weight sets valued in one batched
    solve, until the population is within 0.05 in log-weight or ``max_evals`` sets are spent (by default
    :data:`MAX_EVALS`, or :data:`JOINT_MAX_EVALS` for the joint-data fit). The start, the step and the 0.05 are the
    what-if's settings, not derived. For a robot with people's postures at their reaches (:func:`reach_postures`, the
    T2), the misfit to them (:func:`settle_reaches`, :func:`joint_misfits`; ``world`` must be the ground scene, which
    ``settle_reaches`` checks) plus the penalty on extreme weights (:func:`weight_penalty`), and the search also ends
    when its generations' best misfits over the last
    ``10 + ceil(30 n / popsize)`` generations lie within 0.05 (``cma_es``'s ``ftol``; the fit's own 0.05 again, a
    choice); for one without (the T1), the nine-bin misfit (:func:`tables`, :func:`loss`; ``world``
    :func:`reach_world`)."""
    names = list(json.loads(posture_file(model).read_text())["groups"])
    people = reach_postures(model)
    generations = []

    def trial(x):
        t0 = time.perf_counter()
        sets = [dict(zip(names, np.exp(v))) for v in x]
        if people is None:
            values = np.array([misfit for _, misfit in tables(world, model, sets)])
        else:
            values = joint_misfits(*settle_reaches(world, model, sets, people)[:2], people, model) + weight_penalty(x)
        generations.append(float(np.nanmin(values)))
        print(f"generation {len(generations):3d}: best {generations[-1]:8.3f}, so far {min(generations):8.3f}, median "
              f"{float(np.nanmedian(values)):8.3f} ({time.perf_counter() - t0:.1f} s for {len(x)} weight sets)",
              flush=True)
        return values

    if max_evals is None:
        max_evals = MAX_EVALS if people is None else JOINT_MAX_EVALS
    best, value, evals = cma_es(trial, np.zeros(len(names)), sigma=1.5, popsize=popsize, max_evals=max_evals, xtol=0.05,
                                ftol=0.0 if people is None else 0.05)
    print(f"fit: loss {value:.3f} after {evals} weight sets in {len(generations)} generations", flush=True)
    return dict(zip(names, (float(v) for v in np.exp(best))))


def print_table(rows, curve: dict, misfit: float, label: str) -> None:
    print(f"== {label}  loss {misfit:.2f}")
    print("   target | chest turn: robot (people) | pelvis turn | forward bend | arm, share of length | hand off target"
          " | posture cost")
    for r, b in zip(rows, curve["bins"]):
        print(f"   {r['target_arm_lengths']:5.2f}  | {r['chest']:6.1f} ({b['chest_turn_deg']:5.1f}) |"
              f" {r['pelvis']:6.1f} ({b['pelvis_turn_deg']:5.1f}) | {r['bend']:6.1f} ({b['bend_fwd_deg']:5.1f}) |"
              f" {r['arm']:5.2f} ({b['arm_extension']:4.2f}) | {1000 * r['miss']:6.1f} mm | {r['cost']:6.2f}")


def load(robot: str):
    """``(model, world)``: the robot's model and :func:`reach_world` on it, which :func:`main` measures. Neither needs
    the fit's record (the model loads without a cut where the record is missing or stale), so a robot whose record is
    missing, stale or never written can be measured."""
    model = load_model(robot)
    return model, reach_world(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--robot", choices=("t1", "t2"), required=True)
    parser.add_argument("--keep-weights", action="store_true", help="measure the file's own weights; do not fit")
    args = parser.parse_args()

    model, world = load(args.robot)
    people = reach_postures(model)
    ground = None if people is None else reach_world(model, 0.0)  # the joint-data misfit's scene
    path = posture_file(model)
    raw = path.read_bytes()
    groups = json.loads(raw)["groups"]
    _geometry(model)  # the arm length's 4000 configurations, once, outside the timed table
    if not args.keep_weights:
        model = with_weights(model, groups, fit(world if ground is None else ground, model))
    t0 = time.perf_counter()
    rows, misfit = table(world, model)
    seconds = time.perf_counter() - t0
    curve = json.loads(CURVE_PATH.read_text())
    print_table(rows, curve, misfit, f"{args.robot}, {'its file' if args.keep_weights else 'fitted'} weights")
    print(f"one table: {seconds:.1f} s; arm length {_geometry(model)[0]:.6f} m; cut (bin {CUT_BIN}'s cost)"
          f" {rows[CUT_BIN]['cost']:.4f}")
    named = dict(zip(model.joint_names, model.posture_weights))
    weights = {g: named[spec["joints"][0]] for g, spec in groups.items()}
    extra = {}
    if people is not None:
        q, pos, rot = settle_reaches(ground, model, [weights], people)
        extra = {"posture_misfit": float(joint_misfits(q, pos, people, model)[0]),
                 "bands": band_table(model, people, q, pos, rot),
                 "deepest_bow_rad": deepest_bow(model, people)}
        print(f"misfit to people's postures at their {len(q)} reaches: {extra['posture_misfit']:.3f}; per band, median"
              f" people -> robot: base drop m | trunk pitch | knee | waist pitch | hip pitch | reached")
        for b in extra["bands"]:
            print(f"   {b['hand_z_m'][0]:.2f}-{b['hand_z_m'][1]:.2f} m: " + " | ".join(
                f"{b[k]['people']:+.3f} -> {b[k]['robot']:+.3f}" if k == "base_drop_m" else
                f"{b[k]['people']:+.0f} -> {b[k]['robot']:+.0f}"
                for k in ("base_drop_m", "trunk_pitch_deg", "knee_deg", "waist_pitch_deg", "hip_pitch_deg"))
                  + f" | {b['reached']}/{b['n']}")

    date = datetime.datetime.now().astimezone().date().isoformat()
    command = " ".join(["python -B -m builders.posture_weights.fit", *sys.argv[1:]])
    if not args.keep_weights:  # the weights file changes only with the weights (it is hashed into the step set's)
        data = json.loads(raw)
        for g, spec in data["groups"].items():
            spec["weight"] = weights[g]
        data["source"]["weights"] = ("fitted by builders/posture_weights/fit.py to "
                                     + ("bins 0 to 7 of human_reach_curve.json" if people is None else
                                        "people's postures at their reaches, t2_human_reach_postures.json")
                                     + "; the fit's record is human_posture_fit.json")
        data.update({"date": date, "command": command})
        raw = (json.dumps(data, indent=1) + "\n").encode()
        path.write_bytes(raw)
        print(f"wrote {path}")
    record = {
        "robot": args.robot,
        "cut": rows[CUT_BIN]["cost"],
        "misfit": misfit,
        "arm_length_m": _geometry(model)[0],
        "shoulders_m": standing_shoulders(model),  # the comfort region's (RobotModel.comfort)
        "ankle_x_m": standing_ankle_x(model),  # the comfort region's low part is measured from the ankles
        "table": [{k: v for k, v in r.items() if k != "q"} for r in rows],
        "curve_sha1": hashlib.sha1(CURVE_PATH.read_bytes()).hexdigest(),
        "posture_sha1": posture_sha1(json.loads(raw)),  # the weights it was measured on (read_posture_cut)
        **extra,  # for a robot with people's postures at their reaches: the misfit to them and the per-band table
        "date": date,
        "command": command,
    }
    posture_fit_path(path).write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {posture_fit_path(path)}")


if __name__ == "__main__":
    main()
