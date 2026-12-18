"""Build the posture lookup's asset, ``human_reaches.npz``, from people's recorded reaches on the T2, or check the lookup
on held-out people, with ``python -B -m builders.posture_lookup.build asset|lookup-check`` from the repository root.

``asset`` runs on the GPU. ``lookup-check`` looks each recorded right-hand reach up in a table of the other folds' people
and prints how far the looked-up body is from the person's own, in the 9 body points the design's check compares.
"""

import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yourdfpy
from scipy.spatial.transform import Rotation

from cutamp.optimization.objective.balance import fk_state, hand_poses
from cutamp.optimization.objective.posture_lookup import ReachTable, from_stance, look_up, reach_key, to_stance
from cutamp.robots import load_t2
from cutamp.robots.curobo import source_urdf
from cutamp.robots.model import RobotModel, trunk_pose_from_q
from cutamp.stepping.chart import ROOM
from cutamp.stepping.stance import planar, wrap
from cutamp.utils.common import sole_matrices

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
    data = np.load(DATA, allow_pickle=True)
    world = reach_world(model)
    q, stances = place(world, data["right"])
    key, posture, kind = z["key_right"], z["posture_right"], z["kind_right"]
    fold = folds(z["actor_right"])
    truth = np.stack([body_points(model, row) for row in q.cpu().numpy()])
    found = np.zeros_like(posture)
    for f in range(FOLDS):
        te, tr = fold == f, fold != f
        table = ReachTable(*(torch.tensor(a, dtype=torch.float64) for a in
                             (key[tr], posture[tr], posture[tr].var(0, ddof=1), z["fingers_in_tool_right"])))
        found[te] = look_up(table, torch.tensor(key[te], dtype=torch.float64))[0].numpy()
    rel = torch.tensor(found, dtype=torch.float64, device=stances.device)
    pred = from_stance(rel, stances, heading=ROOM).cpu().numpy()
    guess = np.stack([body_points(model, row) for row in pred])
    err = np.linalg.norm(guess[:, COMPARED] - truth[:, COMPARED], axis=-1).mean(1) * 100
    for name in ("planted", "mid_walk"):
        print(f"{name:9s} {int((kind == name).sum()):5d} reaches: mean distance of the 9 body points {err[kind == name].mean():.1f} cm")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("asset", "lookup-check"):
        sys.exit("usage: python -B -m builders.posture_lookup.build asset|lookup-check")
    print(build_asset() if sys.argv[1] == "asset" else lookup_check())
