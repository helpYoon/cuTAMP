"""Build the T2's people's postures at their reaches, ``t2_31dof/human_reach_postures.json``, which
``fit_posture_weights.py`` fits the T2's posture weights to.

From bfm_wm's BONES-SEED library retargeted to the T2 (``data/t2_manip_all/lib_all.npz``: per clip the trunk's
position ``p``, its turn ``q`` (wxyz) and the 31 joints ``j`` in ``T2_JOINT_NAMES`` order, 50 Hz; the trunk is the
planner's base) and the reach table (``reach_events.tsv``): every reach with its feet planted and a stand
(``feet_planted`` and ``stand_ok`` 1) whose clip is in the library, at its frame (``t_s`` at 50 Hz); of those the
right hand's (``hand`` R) at a front target (``|azimuth_ipsi_deg| <= 90``). Each posture is put on the planner's home
stance (its soles' centre and heading shifted and turned onto home's, its height moved by its soles' mean height above
home's) and clamped to that stance's joint limits. The hand's height above home's soles is cut into six equal bands
from 0 to the highest, and eight reaches are drawn from each (``numpy.random.default_rng(0)``, band by band).

Ported from the what-if ``docs/superpowers/specs/assets/2026-11-30-human-posture-cost/t2_fold/`` (``retarget_seeds.py``
step 1, the reach table; ``joint_fit2.py``, the selection and the placing), whose fit these 48 reaches gave.

usage (GPU, under the lock): python -B cutamp/scripts/build_reach_postures.py LIB_ALL_NPZ REACH_EVENTS_TSV
"""

import argparse
import csv
import datetime
import hashlib
import json
import sys

import numpy as np
import roma
import torch

from cutamp.robots import load_model
from cutamp.scripts.fit_posture_weights import reach_world

T2_JOINT_NAMES = [  # bfm_wm robot/t2.py's T2_JOINT_NAMES, the library's ``j`` order
    "aa_head_yaw_joint", "head_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_pitch_joint", "left_elbow_yaw_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_pitch_joint", "right_elbow_yaw_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint", "right_wrist_roll_joint",
    "waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_pitch_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_pitch_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
]  # fmt: skip
HZ = 50  # the library's frame rate
#: Front targets, six hand-height bands, eight reaches a band, drawn with seed 0: the what-if's choices
#: (joint_fit.py), not derived.
MAX_AZIMUTH_DEG, BANDS, PER_BAND, SEED = 90.0, 6, 8, 0
CHUNK = 1024  # rows an FK call, the what-if's


def _sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def reaches(lib_path: str, events_path: str, names) -> tuple:
    """``(rows, q)``: the right hand's front reaches with planted feet and a stand (the TSV's rows, in its order) and
    each one's posture ``[n, dof]`` float64 in ``names``' order: the base from the trunk's pose (``R = Ry(pitch)
    Rx(roll) Rz(yaw)``, as ``trunk_pose_from_q``), the joints by name; the planner has no head joints."""
    lib = np.load(lib_path)
    at = {str(n): i for i, n in enumerate(lib["names"])}
    with open(events_path) as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t")
                if r["feet_planted"] == "1" and r["stand_ok"] == "1" and r["member"] in at
                and r["hand"] == "R" and abs(float(r["azimuth_ipsi_deg"])) <= MAX_AZIMUTH_DEG]
    clip = np.array([at[r["member"]] for r in rows])
    frame = lib["starts"][clip] + np.minimum(np.round(np.array([float(r["t_s"]) for r in rows]) * HZ).astype(int),
                                             lib["lengths"][clip] - 1)
    turn = roma.unitquat_to_rotmat(torch.as_tensor(lib["q"][frame][:, [1, 2, 3, 0]]))  # wxyz -> roma's xyzw
    q = torch.zeros(len(rows), len(names), dtype=torch.float64)
    q[:, :3] = torch.as_tensor(lib["p"][frame])
    q[:, 3:6] = roma.rotmat_to_euler("YXZ", turn)                                     # (pitch, roll, yaw)
    assert list(names[:6]) == [f"base_j_{a}" for a in ("x", "y", "z", "pitch", "roll", "yaw")]
    j = torch.as_tensor(lib["j"][frame]).double()
    for c, n in enumerate(names[6:], 6):
        q[:, c] = j[:, T2_JOINT_NAMES.index(n)]
    return rows, q


def placed(world, q):
    """``q`` ``[n, dof]`` float64 put on ``world``'s home stance and clamped to its joint limits (float32, on the
    world's device)."""
    from cutamp.optimization.objective.balance import _fk_state
    from cutamp.stepping.stance import planar, stance_heading, stance_joint_limits
    from cutamp.utils.common import sole_matrices

    model, dev = world.model, world.device
    soles = torch.cat([sole_matrices(_fk_state(world, q[b:b + CHUNK].to(dev).float()).tool_poses, model.sole_frames,
                                     len(q[b:b + CHUNK])).double().cpu() for b in range(0, len(q), CHUNK)])
    own = planar(soles)
    centre, heading = own[..., :2].mean(1), stance_heading(own[..., 2])
    home = planar(world.stance_soles).double().cpu()
    to = home[:, :2].mean(0)
    out = q.clone()
    d = out[:, :2] - centre
    out[:, 0] = to[0] + heading.cos() * d[:, 0] + heading.sin() * d[:, 1]
    out[:, 1] = to[1] - heading.sin() * d[:, 0] + heading.cos() * d[:, 1]
    out[:, 2] -= soles[..., 2, 3].mean(-1) - float(world.stance_soles[0, 2, 3])
    turn = roma.euler_to_rotmat("Z", -heading[:, None]) @ roma.euler_to_rotmat("YXZ", out[:, 3:6])
    out[:, 3:6] = roma.rotmat_to_euler("YXZ", turn)
    stances = home.float().to(dev).expand(len(out), 2, 3).contiguous()
    lo, hi = stance_joint_limits(stances, *world.joint_limits.to(stances), model=model)
    return torch.maximum(torch.minimum(out.to(dev).float(), hi), lo)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("lib", help="bfm_wm's data/t2_manip_all/lib_all.npz")
    parser.add_argument("events", help="BONES-SEED's reach_addition/reach_events.tsv")
    args = parser.parse_args()
    from cutamp.optimization.objective.balance import hand_poses

    model = load_model("t2")
    world = reach_world(model, 0.0)
    rows, q = reaches(args.lib, args.events, model.joint_names)
    q = placed(world, q)
    hand_z = torch.cat([hand_poses(world, q[b:b + CHUNK], "right")[:, 2, 3].double().cpu()
                        for b in range(0, len(q), CHUNK)]).numpy() - float(world.stance_soles[0, 2, 3])
    edges = np.linspace(0.0, float(hand_z.max()), BANDS + 1)
    rng = np.random.default_rng(SEED)
    chosen = []
    for k in range(BANDS):
        inside = np.nonzero((hand_z >= edges[k]) & (hand_z <= edges[k + 1]))[0]
        chosen += [(k, int(i)) for i in rng.choice(inside, size=PER_BAND, replace=False)]
    q = q.cpu()
    data = {
        "joint_names": list(model.joint_names),
        "reaches": [{"band": k, "clip": rows[i]["member"], "time_s": float(rows[i]["t_s"]),
                     "hand_z_m": float(hand_z[i]), "q": [float(v) for v in q[i]]} for k, i in chosen],
        "band_edges_m": edges.tolist(),
        "candidates": len(rows),
        "selection": __doc__.split("\n\n")[1].replace("\n", " "),
        "sources": {"library": {"path": args.lib, "sha1": _sha1(args.lib)},
                    "reach_table": {"path": args.events, "sha1": _sha1(args.events)}},
        "date": datetime.datetime.now().astimezone().date().isoformat(),
        "command": " ".join(["python -B cutamp/scripts/build_reach_postures.py", *sys.argv[1:]]),
    }
    out = model.cfg_path.parent / "human_reach_postures.json"
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{len(rows)} candidates; bands {np.round(edges, 3).tolist()} m; wrote {out}")


if __name__ == "__main__":
    main()
