"""Fit a robot's human posture weights to the human reach curve, and measure its cut.

Each of the nine bins of ``human_reach_curve.json`` (BONES-SEED's planted-feet, one-hand reaches) gives a hand target:
the bin's median vector from the standing shoulder, in the people's arm lengths, scaled by the robot's arm length and
put ahead of the robot's own standing right shoulder (:func:`targets`). The planner's IK settles a posture for it as it
settles a plan's (:func:`~cutamp.optimization.ik.projection.settled_posture`, the hand's position only: the people's
wrists were measured, not their hand's turn), from home on the home stance, and the posture is measured as the
people's were (:func:`measure`): chest turn, pelvis turn, forward bend, arm extension.

The fit (:func:`fit`) moves one weight per group of ``human_posture.json`` (the arms' stays 1) until bins 0 to 7 match
people (:func:`loss`): CMA-ES, each generation's weight sets settled in one batched solve (:func:`tables`). The cut is bin 7's posture cost (1.3 to 1.5 arm lengths, the farthest reach people make short of
a full stretch). A fit writes its weights into the robot's ``human_posture.json`` (which the IK reads and the step
set's fingerprint hashes); every run writes its record, the cut, the misfit and the table, into
``human_posture_fit.json`` beside it, with the sha1 of the weights it was measured on
(:func:`~cutamp.robots.model.posture_sha1`, of the parsed weights, not the file's bytes;
:func:`~cutamp.robots.model.read_posture_cut` refuses a record of other weights). ``--keep-weights`` measures the
file's own weights and leaves the weights file alone, so re-measuring a robot never makes its step set stale. Both
modes run where the record is missing or stale (:func:`load`).

Ported from ``docs/research_notes/human-reach-bones-seed/t2_reach_whatif.py`` (its ``Robot``: the arm length, the
links, ``measure``, the targets and the loss; its Nelder-Mead fit, one weight set a solve, is replaced by the batched
CMA-ES), on the planner's own IK with nothing patched, for both robots.

usage (GPU, under the lock): python -B cutamp/scripts/fit_posture_weights.py --robot t1|t2 [--keep-weights]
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

from cutamp.robots import load_container, load_model
from cutamp.robots.model import RobotModel, posture_fit_path, posture_sha1, trunk_pose_from_q

CURVE_PATH = Path(__file__).parents[1] / "robots" / "assets" / "human_reach_curve.json"
ARM = "right"  # the arm that reaches; the people's reaches are one-handed, mirrored to it (targets)
#: Bins 0 to 7 are fitted; bin 8 (1.5 arm lengths and beyond, a reach with a full stretch and a deep bend) is reported,
#: not fitted: the what-if's choice (t2_reach_whatif.py, FIT_BINS).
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


def reach_world(model: RobotModel):
    """blocks_t1 with its table lowered to 0.2 m (``run_cutamp --surface_height 0.2``), out of the reaches' way, on
    ``model``, at its home, with no grasps."""
    from curobo.types import DeviceCfg

    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.problem.utils import load_env, raise_surface_height, resolve_env_path

    env = raise_surface_height(load_env(resolve_env_path("blocks_t1")), 0.2)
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
    target = hand_poses(world, q0, ARM)
    target[:, :3, 3] = torch.as_tensor(goal, dtype=target.dtype, device=target.device)
    return settled_posture(world, q0, target, ARM, stances, position_only=True, weights=weights), stances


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
    rows = _measured(model, curve, q.cpu().numpy(), goal, posture_cost(q, stances, model).cpu().numpy())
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
    cost = (posture_offset(q, standing_posture(model, stances), model) ** 2 * w).sum(-1).cpu().numpy()
    q = q.cpu().numpy()
    out = []
    for k in range(len(weight_sets)):
        rows = _measured(model, curve, q[k * n:(k + 1) * n], goal, cost[k * n:(k + 1) * n])
        out.append((rows, loss(rows, curve)))
    return out


def cma_es(evaluate, x0, sigma: float, popsize: int, max_evals: int, xtol: float, seed: int = 0):
    """``(best, value, evals)``: the least point ``evaluate`` was given, by CMA-ES, the (mu/mu_w, lambda) evolution
    strategy with its default parameters (Hansen, "The CMA Evolution Strategy: A Tutorial", arXiv:1604.00772, its
    equations 38 to 47 and table 1). ``evaluate`` values a whole population ``[popsize, n]`` in one call and returns
    ``[popsize]``. The search starts at ``x0`` with step ``sigma`` and ends when the population's longest axis is
    shorter than ``xtol`` or another generation would pass ``max_evals``."""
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
    while evals + popsize <= max_evals:
        d2, b = np.linalg.eigh(cov)
        d = np.sqrt(np.maximum(d2, 1e-20))
        if sigma * d.max() < xtol:
            break
        y = (rng.standard_normal((popsize, n)) * d) @ b.T                # each row B D z, z ~ N(0, I)
        x = mean + sigma * y
        f = np.asarray(evaluate(x), dtype=np.float64)
        evals, generation = evals + popsize, generation + 1
        order = np.argsort(f)                                           # a nan sorts last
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


def fit(world, model: RobotModel, max_evals: int = MAX_EVALS, popsize: int = POPULATION) -> dict:
    """``{group: weight}`` of ``human_posture.json``'s groups that best fit people (:func:`loss`): CMA-ES
    (:func:`cma_es`) in log-weight from 0 (every weight 1) with step 1.5, each generation's ``popsize`` weight sets
    valued in one batched solve (:func:`tables`), until the population is within 0.05 in log-weight or ``max_evals``
    sets are spent. The start, the step and the 0.05 are the earlier Nelder-Mead fit's (the what-if's settings, not
    derived)."""
    names = list(json.loads(posture_file(model).read_text())["groups"])
    generations = []

    def trial(x):
        t0 = time.perf_counter()
        values = np.array([misfit for _, misfit in tables(world, model, [dict(zip(names, np.exp(v))) for v in x])])
        generations.append(float(np.nanmin(values)))
        print(f"generation {len(generations):3d}: best {generations[-1]:8.3f}, so far {min(generations):8.3f}, median "
              f"{float(np.nanmedian(values)):8.3f} ({time.perf_counter() - t0:.1f} s for {len(x)} weight sets)",
              flush=True)
        return values

    best, value, evals = cma_es(trial, np.zeros(len(names)), sigma=1.5, popsize=popsize, max_evals=max_evals, xtol=0.05)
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
    """``(model, world)``: the robot's model and :func:`reach_world` on it, which :func:`main` measures. Neither reads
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
    path = posture_file(model)
    raw = path.read_bytes()
    _geometry(model)  # the arm length's 4000 configurations, once, outside the timed table
    if not args.keep_weights:
        model = with_weights(model, json.loads(raw)["groups"], fit(world, model))
    t0 = time.perf_counter()
    rows, misfit = table(world, model)
    seconds = time.perf_counter() - t0
    curve = json.loads(CURVE_PATH.read_text())
    print_table(rows, curve, misfit, f"{args.robot}, {'its file' if args.keep_weights else 'fitted'} weights")
    print(f"one table: {seconds:.1f} s; arm length {_geometry(model)[0]:.6f} m; cut (bin {CUT_BIN}'s cost)"
          f" {rows[CUT_BIN]['cost']:.4f}")

    date = datetime.datetime.now().astimezone().date().isoformat()
    command = " ".join(["python -B cutamp/scripts/fit_posture_weights.py", *sys.argv[1:]])
    if not args.keep_weights:  # the weights file changes only with the weights (it is hashed into the step set's)
        data = json.loads(raw)
        named = dict(zip(model.joint_names, model.posture_weights))
        for spec in data["groups"].values():
            spec["weight"] = named[spec["joints"][0]]
        data["source"]["weights"] = ("fitted by cutamp/scripts/fit_posture_weights.py to bins 0 to 7 of "
                                     "human_reach_curve.json; the fit's record is human_posture_fit.json")
        data.update({"date": date, "command": command})
        raw = (json.dumps(data, indent=1) + "\n").encode()
        path.write_bytes(raw)
        print(f"wrote {path}")
    record = {
        "robot": args.robot,
        "cut": rows[CUT_BIN]["cost"],
        "misfit": misfit,
        "arm_length_m": _geometry(model)[0],
        "table": [{k: v for k, v in r.items() if k != "q"} for r in rows],
        "curve_sha1": hashlib.sha1(CURVE_PATH.read_bytes()).hexdigest(),
        "posture_sha1": posture_sha1(json.loads(raw)),  # the weights it was measured on (read_posture_cut)
        "date": date,
        "command": command,
    }
    posture_fit_path(path).write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {posture_fit_path(path)}")


if __name__ == "__main__":
    main()
