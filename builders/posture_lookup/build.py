"""Build the posture lookup's asset, ``human_reaches.npz``, from people's recorded reaches on the T2, check the lookup and
the IK on held-out people, or measure the grasp cut, with
``python -B -m builders.posture_lookup.build asset|lookup-check|ik-check|cut`` from the repository root.

``asset`` needs the GPU (it places the recorded reaches through cuRobo). ``lookup-check`` needs only the built asset and
runs on the CPU: it looks each recorded right-hand reach up in a table of the other folds' people and prints how far the
looked-up body is from the person's own, in the 9 body points the design's check compares. ``ik-check`` (GPU) solves the
planner's IK on each held-out right-hand reach's own stance and hand pose, aimed at its reference from the other folds,
and prints how many solves are valid and how far their bodies are from the person's. ``cut`` (GPU) makes every recorded
reach's own posture valid for the robot, writes the 95th percentile of their likeness costs against their references
from the other folds into ``human_reaches_cut.json`` with each person's own costs (``own_costs``, from which the planner
reads people's level), and prints the share of ``ik-check``'s postures under it and people's level. The few
rows whose solve does not end valid stay in the percentile (``cut`` prints the valid share for each hand and kind), and
``ik-check``'s invalid solves stay in the share under the cut that ``cut`` prints. These checks give one reference to
every stage of the IK's staged start, while the planner's own path looks a reference up per stage
(``gn_project_staged``, ``settled_posture``).
"""

import datetime
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yourdfpy

from cutamp.optimization.objective.balance import (
    fk_state, functional_region_planes, hand_poses, margin_from_support_planes)
from cutamp.optimization.objective.plan_costs import side_lean
from cutamp.optimization.objective.posture_cost import standing_posture
from cutamp.optimization.objective.posture_lookup import (
    PostureReference, ReachTable, likeness_cost, look_up, mass_centre_place, posture_reference, reach_key, to_stance)
from cutamp.robots import load_t2
from cutamp.robots.curobo import source_urdf
from cutamp.robots.model import RobotModel, hip_height_percent, people_level, trunk_pose_from_q
from cutamp.stepping.chart import ROOM, chart_heading, rechart
from cutamp.stepping.stance import planar, stance_joint_limits, wrap
from cutamp.utils.common import curobo_pose_error, sole_matrices

HERE = Path(__file__).resolve().parent
DATA = HERE / "t2_human_reaches.npz"
FOLDS = 6
#: The 14 body links whose world positions compare two postures.
KEYS = ("head_yaw_link", "trunk", "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_elbow_pitch_link",
        "right_elbow_pitch_link", "left_wrist_pitch_link", "right_wrist_pitch_link", "left_hip_pitch_link",
        "right_hip_pitch_link", "left_knee_pitch_link", "right_knee_pitch_link", "left_ankle_pitch_link",
        "right_ankle_pitch_link")
#: The 9 compared points: not the ankles, not the reaching (right) wrist, not the idle (left) elbow and wrist.
COMPARED = [i for i, n in enumerate(KEYS) if "ankle" not in n and n not in ("right_wrist_pitch_link", "left_elbow_pitch_link",
                                                                           "left_wrist_pitch_link")]
#: The hand's and each sole's position (m) and rotation (rad) errors within which a solved posture is valid.
VALID_M, VALID_RAD = 0.005, 0.05
#: The cut is the likeness cost under which this percentage of people's own postures, made valid, fall.
PERCENT = 95


def reach_world(model: RobotModel, height: float = 0.0):
    """Return the blocks scene on ``model`` at home, with no grasps and its table lowered to ``height``."""
    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.problem.utils import load_env, raise_surface_height, resolve_env_path

    return TAMPWorld(raise_surface_height(load_env(resolve_env_path("blocks")), height), model)


@lru_cache(maxsize=4)
def _load_urdf(path: str) -> yourdfpy.URDF:
    return yourdfpy.URDF.load(path, load_meshes=False)


def planner_urdf(model: RobotModel) -> yourdfpy.URDF:
    """Return the robot's planner URDF, loaded once a process."""
    return _load_urdf(str(source_urdf(model)))


def body_points(model: RobotModel, q) -> np.ndarray:
    """``[14, 3]``: the world positions of the ``KEYS`` links at posture ``q``."""
    urdf = planner_urdf(model)
    cfg = dict(zip(model.joint_names, [float(v) for v in q]))
    urdf.update_cfg({j: cfg.get(j, 0.0) for j in urdf.actuated_joint_names})
    trunk = trunk_pose_from_q(model, torch.tensor(np.asarray(q), dtype=torch.float64)[None])[0].numpy()
    return np.stack([(trunk @ urdf.get_transform(k, "trunk"))[:3, 3] for k in KEYS])


def folds(actor: np.ndarray) -> np.ndarray:
    """The fold of each row of ``actor``: the sorted actor ids shuffled once, then dealt round robin to 6 folds."""
    ids = np.array(sorted(set(actor.tolist())))
    np.random.default_rng(0).shuffle(ids)
    of = {a: j % FOLDS for j, a in enumerate(ids.tolist())}
    return np.array([of[a] for a in actor.tolist()])


def fingers_in_tool(model: RobotModel, side: str) -> np.ndarray:
    """The unit direction from ``side``'s hand base to its middle fingertip in the tool frame at home."""
    urdf = planner_urdf(model)
    urdf.update_cfg({j: dict(zip(model.joint_names, model.home)).get(j, 0.0) for j in urdf.actuated_joint_names})
    tool = urdf.get_transform(model.tool_frames[side], "trunk")
    v = urdf.get_transform(f"{side}_middle_distal_link", "trunk")[:3, 3] - urdf.get_transform(f"{side}_base_link", "trunk")[:3, 3]
    v = tool[:3, :3].T @ v
    return v / np.linalg.norm(v)


def _stances(world, q: torch.Tensor) -> torch.Tensor:
    s = sole_matrices(fk_state(world, q, heading=ROOM).tool_poses, world.model.sole_frames, len(q))
    return planar(s), s[..., 2, 3]


@torch.no_grad()
def place(world, q: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q [N, dof] float64, stances [N, 2, 3] float64)``: postures ``q`` with the base lowered so the lower sole stands
    at home's sole height, and the stances their soles are on."""
    model = world.model
    q = torch.tensor(q, dtype=torch.float64, device=world.device)
    _, sz = _stances(world, q.float())
    _, home_z = _stances(world, world.q_init[None])
    q[:, model.base_index("z")] -= sz.amin(1).double() - home_z.mean().double()
    stances, _ = _stances(world, q.float())
    return q, stances.double()


@torch.no_grad()
def side_table(world, q: np.ndarray, side: str, fingers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The lookup keys and stance-relative postures of ``side``'s reaches ``q``."""
    q, stances = place(world, q)
    hand = hand_poses(world, q.float(), side, heading=ROOM)
    key = reach_key(hand, side, stances, torch.tensor(fingers, device=hand.device))
    return key.cpu().numpy(), to_stance(q, stances, heading=ROOM).cpu().numpy()


def standing_spread(world, reach: np.ndarray, stand: np.ndarray) -> np.ndarray:
    """``[dof]``: per joint the root mean square of a reach's stance-relative posture minus the stand's on its own
    stance, with each left/right joint pair's squares averaged."""
    model = world.model
    rel = [to_stance(*place(world, q), heading=ROOM) for q in (reach, stand)]
    d = rel[0] - rel[1]
    i = model.base_index("yaw")
    d[:, i] = wrap(d[:, i])
    sq = (d ** 2).mean(0).cpu().numpy()
    names = list(model.joint_names)
    both = sq.copy()
    for j, n in enumerate(names):
        if n.startswith(("left_", "right_")):
            other = names.index(("right_" if n.startswith("left_") else "left_") + n.split("_", 1)[1])
            both[j] = (sq[j] + sq[other]) / 2
    return np.sqrt(both)


def build_asset() -> Path:
    model = load_t2()
    z = np.load(DATA, allow_pickle=True)
    assert list(z["joint_names"]) == list(model.joint_names)
    world = reach_world(model)
    planted = z["kind"] == "planted"
    out = {"joint_names": z["joint_names"]}
    for side in ("right", "left"):
        rows = np.ones(len(z["kind"]), bool) if side == "right" else z["has_left"]
        fingers = fingers_in_tool(model, side)
        key, posture = side_table(world, z[side][rows], side, fingers)
        out.update({f"key_{side}": key, f"posture_{side}": posture, f"actor_{side}": z["actor"][rows],
                    f"kind_{side}": z["kind"][rows], f"overall_var_{side}": posture.var(0, ddof=1),
                    f"fingers_in_tool_{side}": fingers})
    out["standing_spread"] = standing_spread(world, z["right"][planted], z["stand"])
    path = model.reaches
    np.savez_compressed(path, **{k: np.asarray(v, dtype=np.float64) if np.asarray(v).dtype.kind == "f" else v
                                 for k, v in out.items()})
    return path


def lookup_check() -> None:
    model = load_t2()
    z = np.load(model.reaches, allow_pickle=True)
    key, posture, kind = z["key_right"], z["posture_right"], z["kind_right"]
    fold = folds(z["actor_right"])
    found = np.zeros_like(posture)
    for f in range(FOLDS):
        te, tr = fold == f, fold != f
        table = ReachTable(*(torch.tensor(a, dtype=torch.float64) for a in
                             (key[tr], posture[tr], posture[tr].var(0, ddof=1), z["fingers_in_tool_right"])))
        found[te] = look_up(table, torch.tensor(key[te], dtype=torch.float64))[0].numpy()
    # Both postures are stance-relative, so the same rigid floor move would carry them to the world: compare them as they are.
    truth = np.stack([body_points(model, row) for row in posture])
    guess = np.stack([body_points(model, row) for row in found])
    err = np.linalg.norm(guess[:, COMPARED] - truth[:, COMPARED], axis=-1).mean(1) * 100
    for name in ("planted", "mid_walk"):
        print(f"{name:9s} {int((kind == name).sum()):5d} reaches: mean distance of the 9 body points {err[kind == name].mean():.1f} cm")


@torch.no_grad()
def held_out(world, z, side: str):
    """Yield, for each fold in turn, its held-out reaches of ``side`` in the asset ``z``, each the problem its asset row
    was made from: the rows held out, the person's posture charted at its stance's heading (float64), the stances, those
    headings, the hand pose by FK and the reference looked up in the other folds' tables with the idle arm at home."""
    model = world.model
    data = np.load(DATA, allow_pickle=True)
    rows = np.ones(len(data["kind"]), bool) if side == "right" else data["has_left"]
    assert (data["actor"][rows] == z[f"actor_{side}"]).all()
    of = dict(zip(z["actor_right"].tolist(), folds(z["actor_right"]).tolist()))  # every actor has a right-hand reach
    fold = {s: np.array([of[a] for a in z[f"actor_{s}"].tolist()]) for s in ("right", "left")}
    q, stances = place(world, data[side][rows])
    stances = stances.float()
    chart = chart_heading(stances)
    q = rechart(q, ROOM, chart)
    hand = hand_poses(world, q.float(), side, heading=chart)
    for f in range(FOLDS):
        tables = {s: ReachTable(*(torch.tensor(a, dtype=torch.float64, device=world.device) for a in
                                  (z[f"key_{s}"][fold[s] != f], z[f"posture_{s}"][fold[s] != f],
                                   z[f"posture_{s}"][fold[s] != f].var(0, ddof=1), z[f"fingers_in_tool_{s}"])))
                  for s in ("right", "left")}
        te = fold[side] == f
        i = torch.tensor(te, device=world.device)
        idle = standing_posture(model, stances[i], heading=chart[i])
        ref = posture_reference(world, idle, hand[i], side, stances[i], heading=chart[i], tables=tables)
        yield te, q[i], stances[i], chart[i], hand[i], ref


def valid(world, q, hand, arm: str, stances, chart) -> torch.Tensor:
    """Whether each posture ``q`` charted at ``chart`` holds ``arm``'s hand on ``hand`` and both soles on ``stances``,
    each within ``VALID_M`` and ``VALID_RAD``, with its mass centre inside the functional region."""
    from cutamp.optimization.ik.projection import stance_sole_errors

    model = world.model
    pos, rot = curobo_pose_error(hand_poses(world, q, arm, heading=chart), hand)
    state = fk_state(world, q, heading=chart)
    sole_pos, sole_rot = stance_sole_errors(sole_matrices(state.tool_poses, model.sole_frames, len(q)), stances)
    com = state.robot_com[..., :2].reshape(len(q), 2)
    planes = functional_region_planes(stances, model.sole_box, hip_height_percent(model, q))
    return ((pos < VALID_M) & (rot < VALID_RAD) & (sole_pos.amax(-1) < VALID_M) & (sole_rot.amax(-1) < VALID_RAD)
            & (margin_from_support_planes(com, *planes) >= 0))


def body_distance(model: RobotModel, q, person, stances, chart) -> np.ndarray:
    """``[B]`` cm: the mean distance of the 9 compared body points between postures ``q`` and ``person`` charted at
    ``chart``, both moved into the frame of ``stances``."""
    points = [np.stack([body_points(model, row) for row in to_stance(x, stances, heading=chart).cpu().numpy()])
              for x in (q, person)]
    return np.linalg.norm(points[0][:, COMPARED] - points[1][:, COMPARED], axis=-1).mean(1) * 100


@torch.no_grad()
def lookup_ik(world, z) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per right-hand reach of the asset ``z``: whether the IK aimed at its reference from the other folds ends valid,
    the 9-point body distance of that posture from the person's in cm, and its likeness cost."""
    from cutamp.optimization.ik.projection import settled_posture

    n = len(z["kind_right"])
    ok, distance, cost = np.zeros(n, bool), np.zeros(n), np.zeros(n)
    for te, q, stances, chart, hand, ref in held_out(world, z, "right"):
        out = settled_posture(world, ref.posture.float(), hand, "right", stances, heading=chart, reference=ref)
        ok[te] = valid(world, out, hand, "right", stances, chart).cpu().numpy()
        distance[te] = body_distance(world.model, out, q, stances, chart)
        cost[te] = likeness_cost(out, ref, world.model, "right").cpu().numpy()
    return ok, distance, cost


def _kinds(z, side: str) -> list:
    """``(name, rows, label)`` of each kind of ``side``'s reaches, the label counting its reaches and people."""
    kind, actor = z[f"kind_{side}"], z[f"actor_{side}"]
    return [(name, kind == name, f"{name} ({int((kind == name).sum())} reaches, {len(set(actor[kind == name]))} people)")
            for name in ("planted", "mid_walk")]


def ik_check() -> None:
    model = load_t2()
    z = np.load(model.reaches, allow_pickle=True)
    ok, distance, _ = lookup_ik(reach_world(model), z)
    print(f"the IK on {len(ok)} held-out right-hand reaches: valid {ok.mean():.1%}")
    for _, m, label in _kinds(z, "right"):
        print(f"  {label}: valid {ok[m].mean():.1%}, mean distance of the 9 body points {distance[m].mean():.1f} cm")


@torch.no_grad()
def measure_cut() -> Path:
    from cutamp.optimization.ik.projection import settled_posture

    model = load_t2()
    world = reach_world(model)
    z = np.load(model.reaches, allow_pickle=True)
    own_ok, own_cost = {}, {}
    for side in ("right", "left"):
        own_ok[side], own_cost[side] = np.zeros(len(z[f"kind_{side}"]), bool), np.zeros(len(z[f"kind_{side}"]))
        for te, q, stances, chart, hand, ref in held_out(world, z, side):
            # The person's own posture made valid (rows whose solve ends invalid still count in the percentile): the IK
            # from it, aimed at it within the joint limits, at its own side lean and at its own mass centre drawn inside
            # the region as posture_reference draws a looked-up one's.
            lower, upper = stance_joint_limits(stances, *world.joint_limits.to(stances), model=model, heading=chart)
            own = q.clamp(lower.to(q), upper.to(q))
            aim = PostureReference(own, torch.ones_like(own), side_lean(own, stances, model, heading=chart),
                                   mass_centre_place(world, own, stances, heading=chart))
            made = settled_posture(world, own.float(), hand, side, stances, heading=chart, reference=aim)
            own_ok[side][te] = valid(world, made, hand, side, stances, chart).cpu().numpy()
            own_cost[side][te] = likeness_cost(made, ref, model, side).cpu().numpy()
    costs = np.concatenate([own_cost["right"], own_cost["left"]])
    assert np.isfinite(costs).all(), "a recorded reach's own posture has no finite likeness cost"
    actors = np.concatenate([z["actor_right"], z["actor_left"]])
    own_costs = {str(actor): costs[actors == actor].tolist() for actor in np.unique(actors)}
    cut = float(np.percentile(costs, PERCENT))
    print(f"people's own postures made valid, {len(costs)} reaches of both hands: likeness cost percentiles 50 75 90 95 "
          f"99 max " + " ".join(f"{np.percentile(costs, p):.1f}" for p in (50, 75, 90, 95, 99, 100)))
    for side in ("right", "left"):
        print(f"  {side}: " + ", ".join(f"{label}: valid {own_ok[side][m].mean():.1%}, under the cut "
                                       f"{(own_cost[side][m] <= cut).mean():.1%}" for _, m, label in _kinds(z, side)))
    ok, _, ik_cost = lookup_ik(world, z)
    print(f"cut = {cut:.3f}: under it fall {(ik_cost <= cut).mean():.1%} of the IK's postures on the {len(ik_cost)} "
          f"held-out right-hand reaches (valid {ok.mean():.1%})")
    for _, m, label in _kinds(z, "right"):
        print(f"  {label}: {(ik_cost[m] <= cut).mean():.1%}")
    print(f"people's level for a plan of 1, 2, 3, 4 reaches (the {len(own_costs)} people counted once each): "
          + " ".join(f"{people_level(own_costs.values(), count):.1f}" for count in (1, 2, 3, 4)))
    record = {"cut": cut, "percent": PERCENT, "reaches_sha256": hashlib.sha256(model.reaches.read_bytes()).hexdigest(),
              "command": "python -B -m builders.posture_lookup.build cut", "date": datetime.date.today().isoformat(),
              "own_costs": own_costs}
    path = model.reaches.with_name("human_reaches_cut.json")
    path.write_text(json.dumps(record, indent=1) + "\n")
    return path


if __name__ == "__main__":
    commands = {"asset": build_asset, "lookup-check": lookup_check, "ik-check": ik_check, "cut": measure_cut}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("usage: python -B -m builders.posture_lookup.build asset|lookup-check|ik-check|cut")
    written = commands[sys.argv[1]]()
    if written is not None:
        print(written)
