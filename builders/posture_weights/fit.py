"""Fit the T2's human posture weights to people's postures at their reaches and measure its cut, writing the weights
into ``human_posture.json`` (``--keep-weights``: measure the file's own) and the record into ``human_posture_fit.json``,
with ``python -B -m builders.posture_weights.fit [--keep-weights]`` from the repository root on the GPU."""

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
from scipy.spatial.transform import Rotation

from cutamp.robots import curobo_cfg, load_t2
from cutamp.robots.curobo import source_urdf
from cutamp.robots.model import RobotModel, posture_fit_path, posture_sha1, trunk_pose_from_q
from cutamp.stepping.chart import ROOM
from cutamp.task_planning.reachability import in_frame, stance_frame

HERE = Path(__file__).resolve().parent
#: How people share a standing reach between the arm and the trunk by distance, measured on BONES-SEED.
CURVE_PATH = HERE / "human_reach_curve.json"
ARM = "right"  # the arm that reaches, onto which people's one-handed reaches are mirrored
#: The number of reach-distance bins fitted, counted from the nearest.
FIT_BINS = 8
CUT_BIN = 7  # the bin whose posture cost is recorded as the cut, the farthest reach short of a full stretch
#: The links whose positions measure a posture: the shoulders and hips (left, right), the neck and the trunk.
LINKS = {"shoulders": ("left_shoulder_pitch_link", "right_shoulder_pitch_link"),
         "hips": ("left_hip_pitch_link", "right_hip_pitch_link"), "neck": "head_yaw_link", "trunk": "trunk"}
#: The loss's scales for an angle (deg), the arm's extension (arm lengths) and the hand's miss (m).
ANGLE_SCALE, ARM_SCALE, MISS_SCALE = 10.0, 0.05, 0.01


def reach_postures() -> dict:
    """Return people's postures at their reaches on the T2, from ``t2_human_reach_postures.json``."""
    return json.loads((HERE / "t2_human_reach_postures.json").read_text())


@lru_cache(maxsize=4)
def _load_urdf(path: str) -> yourdfpy.URDF:
    return yourdfpy.URDF.load(path, load_meshes=False)


def planner_urdf(model: RobotModel) -> yourdfpy.URDF:
    """Return the robot's planner URDF, loaded once a process."""
    return _load_urdf(str(source_urdf(model)))


def links(urdf, model: RobotModel, q, trunk=None) -> dict:
    """Return the world positions of the measured links and the tool at conf ``q``."""
    q = [float(v) for v in q]
    cfg = dict(zip(model.joint_names, q))
    urdf.update_cfg({j: cfg.get(j, 0.0) for j in urdf.actuated_joint_names})
    if trunk is None:
        trunk = trunk_pose_from_q(model, torch.tensor(q, dtype=torch.float64)[None])[0].numpy()

    def at(link):
        return (trunk @ urdf.get_transform(link, LINKS["trunk"]))[:3, 3]

    (ls, rs), (lh, rh) = LINKS["shoulders"], LINKS["hips"]
    return {"ls": at(ls), "rs": at(rs), "lh": at(lh), "rh": at(rh), "neck": at(LINKS["neck"]),
            "shoulder": at(rs), "tool": at(model.tool_frames[ARM])}  # the reaching (right) arm's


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


def _yaw_deg(left_minus_right) -> float:
    """Return a left-to-right line's heading in degrees, zero when the left point lies straight left of the right."""
    return math.degrees(math.atan2(-left_minus_right[0], left_minus_right[1]))


def measure(urdf, model: RobotModel, q, ref: dict) -> dict:
    """Return posture ``q``'s turns, bend, arm extension and hand position, measured as people's were."""
    at = links(urdf, model, q)
    spine = at["neck"] - (at["lh"] + at["rh"]) / 2
    return {"chest": _yaw_deg(at["ls"] - at["rs"]) - ref["chest"],
            "pelvis": _yaw_deg(at["lh"] - at["rh"]) - ref["pelvis"],
            "bend": math.degrees(math.atan2(spine[0], spine[2])) - ref["bend"],
            "arm": float(np.linalg.norm(at["tool"] - at["shoulder"])) / ref["arm_length"], "hand": at["tool"]}


def targets(curve: dict, shoulder0, L: float) -> np.ndarray:
    """Return each bin's world hand target: people's reach vector, scaled by ``L``, from ``shoulder0``."""
    vec = np.array([b["target_vec_arm_lengths"] for b in curve["bins"]], dtype=np.float64)
    return np.asarray(shoulder0, dtype=np.float64) + L * np.stack([vec[:, 0], -vec[:, 1], vec[:, 2]], -1)


def loss(rows, curve: dict) -> float:
    """Return the fitted bins' summed squared scaled differences from people's measures, plus the hand's miss."""
    total = 0.0
    for row, b in list(zip(rows, curve["bins"]))[:FIT_BINS]:
        total += ((row["chest"] - b["chest_turn_deg"]) / ANGLE_SCALE) ** 2 \
            + ((row["pelvis"] - b["pelvis_turn_deg"]) / ANGLE_SCALE) ** 2 \
            + ((row["bend"] - b["bend_fwd_deg"]) / ANGLE_SCALE) ** 2 \
            + ((row["arm"] - b["arm_extension"]) / ARM_SCALE) ** 2 + (row["miss"] / MISS_SCALE) ** 2
    return total


def reach_world(model: RobotModel, height: float = 0.2):
    """Return the blocks scene on ``model`` at home, with no grasps and its table lowered to ``height``."""
    from cutamp.problem.tamp_world import home_world
    from cutamp.problem.utils import load_env, raise_surface_height, resolve_env_path

    return home_world(model, raise_surface_height(load_env(resolve_env_path("blocks")), height))


def with_model(world, model: RobotModel):
    """Return ``world``, or a shallow copy of it on ``model``."""
    if model is world.model:
        return world
    trial = copy.copy(world)
    trial.robot_container = dataclasses.replace(world.robot_container, model=model)
    return trial


def with_weights(model: RobotModel, groups: dict, weights: dict) -> RobotModel:
    """Return ``model`` with each group's weight on the joints of ``groups``, every other joint keeping its own."""
    of = {n: g for g, spec in groups.items() for n in spec["joints"]}
    w = tuple(float(weights[of[n]]) if n in of else x for n, x in zip(model.joint_names, model.posture_weights))
    return dataclasses.replace(model, posture_weights=w)


#: Each robot's arm length, standing right shoulder and home measures, keyed by its cuRobo YAML.
_GEOMETRY = {}


def _geometry(model: RobotModel):
    if model.cfg_path not in _GEOMETRY:
        urdf = planner_urdf(model)
        L = arm_length(urdf, model)
        zero = {"chest": 0.0, "pelvis": 0.0, "bend": 0.0, "arm_length": L}
        ref = {**measure(urdf, model, model.home, zero), "arm_length": L}
        _GEOMETRY[model.cfg_path] = L, links(urdf, model, model.home)["shoulder"], ref
    return _GEOMETRY[model.cfg_path]


def _settle(world, goal):
    """Return the postures the IK settles for hand positions ``goal`` from home on the home stance, and the stances."""
    from cutamp.optimization.ik.projection import settled_posture
    from cutamp.optimization.objective.balance import hand_poses
    from cutamp.stepping.stance import planar

    n = len(goal)
    q0 = world.q_init[None].repeat(n, 1)
    stances = planar(world.stance_soles)[None].repeat(n, 1, 1)
    target = hand_poses(world, q0, ARM, heading=ROOM)
    target[:, :3, 3] = torch.as_tensor(goal, dtype=target.dtype, device=target.device)
    return settled_posture(world, q0, target, ARM, stances, position_only=True, heading=ROOM), stances


def _measured(model: RobotModel, curve: dict, q, goal, cost) -> list:
    """Return one table's rows, each bin's settled posture measured, with its miss, posture and cost."""
    urdf, ref = planner_urdf(model), _geometry(model)[2]
    rows = []
    for b, qi, gi, ci in zip(curve["bins"], q, goal, cost):
        m = measure(urdf, model, qi, ref)
        rows.append({"target_arm_lengths": b["target_arm_lengths"],
                     **{k: m[k] for k in ("chest", "pelvis", "bend", "arm")},
                     "miss": float(np.linalg.norm(m["hand"] - gi)), "cost": float(ci), "q": qi})
    return rows


def table(world, model: RobotModel):
    """Return the measured rows and the loss of the postures the IK settles on ``model`` for each bin's target."""
    from cutamp.optimization.objective.posture_cost import posture_cost

    world = with_model(world, model)
    curve = json.loads(CURVE_PATH.read_text())
    L, shoulder0, _ = _geometry(model)
    goal = targets(curve, shoulder0, L)
    q, stances = _settle(world, goal)
    rows = _measured(model, curve, q.cpu().numpy(), goal, posture_cost(q, stances, model, heading=ROOM).cpu().numpy())
    return rows, loss(rows, curve)


#: The hand position (m) and rotation (rad) errors within which a reach counts as reached.
REACHED_M, REACHED_RAD = 0.005, 0.05


#: The scene the joint-data fit settles people's reaches in, ``reach_world(model, 0.0)``.
GROUND_SCENE = "blocks"


def _scene(env) -> tuple:
    """Return ``env``'s name and its objects' kinds, names and poses, which tell one scene from another."""
    return env.name, sorted((type(o).__name__, o.name, tuple(o.pose)) for o in [*env.statics, *env.movables])


def settle_reaches(world, model: RobotModel, weight_sets, people: dict) -> tuple:
    """Return the postures the IK settles in one batch per weight set and person's hand pose, with the hand's misses."""
    from cutamp.optimization.ik.projection import settled_posture
    from cutamp.optimization.objective.balance import hand_poses
    from cutamp.problem.utils import load_env, resolve_env_path
    from cutamp.stepping.stance import planar
    from cutamp.utils.common import curobo_pose_error

    if _scene(world.env) != _scene(load_env(resolve_env_path(GROUND_SCENE))):
        raise ValueError(f"people's reaches are settled in the ground scene ({GROUND_SCENE} as it is, "
                         f"reach_world(model, 0.0)), not in {world.env.name} with "
                         f"{', '.join(o.name for o in world.env.statics)}")

    groups = json.loads(model.posture_path.read_text())["groups"]
    qh = torch.tensor([r["q"] for r in people["reaches"]], dtype=torch.float32, device=world.device)
    w = torch.tensor([with_weights(model, groups, ws).posture_weights for ws in weight_sets], dtype=torch.float64,
                     device=world.device).repeat_interleave(len(qh), 0)                     # [sets * M, dof]
    q0 = world.q_init[None].repeat(len(w), 1)
    target = hand_poses(world, qh, ARM, heading=ROOM).detach().repeat(len(weight_sets), 1, 1).to(q0)
    q = settled_posture(world, q0, target, ARM, planar(world.stance_soles)[None].repeat(len(w), 1, 1), weights=w,
                        heading=ROOM)
    return (q, *curobo_pose_error(hand_poses(world, q, ARM, heading=ROOM), target))


def compared_joints(model: RobotModel) -> list:
    """Return the indices of the joints the joint-data misfit compares, every joint but the arms'."""
    joints = range(len(model.joint_names))
    arms = set(joints[model.left_arm]) | set(joints[model.right_arm])
    return [i for i in joints if i not in arms]


def joint_misfits(q, pos, people: dict, model: RobotModel) -> np.ndarray:
    """Return each weight set's mean misfit to people's postures in the compared joints and the hand's miss."""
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
    """Return people's deepest bow on ``model``'s body in radians, the largest per-band median forward lean."""
    from cutamp.optimization.objective.plan_costs import forward_lean

    q = torch.tensor([r["q"] for r in people["reaches"]], dtype=torch.float64)
    lean = forward_lean(q, torch.zeros(len(q), 2, 3, dtype=torch.float64), model, heading=ROOM).numpy()
    band = np.array([r["band"] for r in people["reaches"]])
    return float(max(np.median(lean[band == k]) for k in np.unique(band)))


def band_table(model: RobotModel, people: dict, q, pos, rot) -> list:
    """Return people's and the robot's median posture measures and the reaches reached, per hand-height band."""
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


def cma_es(evaluate, x0, sigma: float, popsize: int, max_evals: int, xtol: float, ftol: float):
    """Return the best point, its value and the evaluations spent by CMA-ES minimising ``evaluate`` from ``x0``."""
    rng = np.random.default_rng(0)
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
    history, span = [], 10 + math.ceil(30 * n / popsize)                # history holds each generation's best value
    while evals + popsize <= max_evals:
        d2, b = np.linalg.eigh(cov)
        d = np.sqrt(np.maximum(d2, 1e-20))
        # a history holding an inf never meets ftol
        if sigma * d.max() < xtol or (len(history) >= span and np.ptp(history[-span:]) < ftol):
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


#: The weight sets in each generation of the fit.
POPULATION = 64
#: The fit's budget of weight sets.
MAX_EVALS = 128 * POPULATION
#: The factor on the mean squared log-weight that the fit adds to its misfit to keep weights from extremes.
WEIGHT_PENALTY = 0.1


def weight_penalty(x) -> np.ndarray:
    """Return :data:`WEIGHT_PENALTY` times the mean squared log-weight of each row of ``x``."""
    return WEIGHT_PENALTY * (np.asarray(x) ** 2).mean(1)


def fit(world, model: RobotModel) -> dict:
    """Return the group weights that best fit people's postures at their reaches, found by CMA-ES in log-weight."""
    names = list(json.loads(model.posture_path.read_text())["groups"])
    people = reach_postures()
    generations = []

    def trial(x):
        t0 = time.perf_counter()
        sets = [dict(zip(names, np.exp(v))) for v in x]
        values = joint_misfits(*settle_reaches(world, model, sets, people)[:2], people, model) + weight_penalty(x)
        generations.append(float(np.nanmin(values)))
        print(f"generation {len(generations):3d}: best {generations[-1]:8.3f}, so far {min(generations):8.3f}, median "
              f"{float(np.nanmedian(values)):8.3f} ({time.perf_counter() - t0:.1f} s for {len(x)} weight sets)",
              flush=True)
        return values

    best, value, evals = cma_es(trial, np.zeros(len(names)), sigma=1.5, popsize=POPULATION, max_evals=MAX_EVALS,
                                xtol=0.05, ftol=0.05)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--keep-weights", action="store_true", help="measure the file's own weights; do not fit")
    args = parser.parse_args()

    model = load_t2()
    world = reach_world(model)
    people = reach_postures()
    ground = reach_world(model, 0.0)  # the joint-data misfit's scene
    path = model.posture_path
    raw = path.read_bytes()
    groups = json.loads(raw)["groups"]
    _geometry(model)  # computes the geometry once, outside the timed table
    if not args.keep_weights:
        model = with_weights(model, groups, fit(ground, model))
    t0 = time.perf_counter()
    rows, misfit = table(world, model)
    seconds = time.perf_counter() - t0
    curve = json.loads(CURVE_PATH.read_text())
    print_table(rows, curve, misfit, f"t2, {'its file' if args.keep_weights else 'fitted'} weights")
    print(f"one table: {seconds:.1f} s; arm length {_geometry(model)[0]:.6f} m; cut (bin {CUT_BIN}'s cost)"
          f" {rows[CUT_BIN]['cost']:.4f}")
    named = dict(zip(model.joint_names, model.posture_weights))
    weights = {g: named[spec["joints"][0]] for g, spec in groups.items()}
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
    if not args.keep_weights:
        data = json.loads(raw)
        for g, spec in data["groups"].items():
            spec["weight"] = weights[g]
        data["source"]["weights"] = ("fitted by builders/posture_weights/fit.py to people's postures at their reaches, "
                                     "t2_human_reach_postures.json; the fit's record is human_posture_fit.json")
        data.update({"date": date, "command": command})
        raw = (json.dumps(data, indent=1) + "\n").encode()
        path.write_bytes(raw)
        print(f"wrote {path}")
    record = {
        "robot": "t2",
        "cut": rows[CUT_BIN]["cost"],
        "misfit": misfit,
        "arm_length_m": _geometry(model)[0],
        "shoulders_m": standing_shoulders(model),  # the comfort region's shoulders
        "ankle_x_m": standing_ankle_x(model),  # the comfort region's low part is measured from the ankles
        "table": [{k: v for k, v in r.items() if k != "q"} for r in rows],
        "curve_sha1": hashlib.sha1(CURVE_PATH.read_bytes()).hexdigest(),
        "posture_sha1": posture_sha1(json.loads(raw)),  # the hash of the weights the record was measured on
        **extra,  # the misfit to people's postures, the per-band table and the deepest bow
        "date": date,
        "command": command,
    }
    posture_fit_path(path).write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {posture_fit_path(path)}")


if __name__ == "__main__":
    main()
