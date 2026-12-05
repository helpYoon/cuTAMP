"""Write mujoco_fixture.npz: MuJoCo's FK, masses, inertias and soft limits on bfm_wm's T2.

It runs once in bfm_wm's venv, on bfm_wm's own MuJoCo, and the tests compare the planner model with the fixture. It
reads bfm_wm's ``mjcf/t2.xml`` (its sha1 must be ``builders/robot_model/t2/PROVENANCE.yml``'s, and the fixture is
stamped with it), bfm_wm's ``robot/t2.py`` (parsed, never imported: it imports mjlab) and the T2's ``t2_31dof.yml``
(for the home pose), and writes ``cutamp/robots/assets/t2_31dof/mujoco_fixture.npz``; it writes nothing into bfm_wm.
Run it from cuTAMP:

    env -C <cuTAMP> PYTHONDONTWRITEBYTECODE=1 /home/yoonwoo/bfm_wm/.venv/bin/python \\
        builders/mujoco_fixture/t2.py [--bfm_wm DIR]

Keys: ``t2_xml_sha1``; ``body_names`` [54] and ``joint_names`` [31] (T2_JOINT_NAMES order); ``confs`` [22, 31] (home,
all-zero, 20 random draws inside the soft limits; the head at 0 in each); ``body_pos`` [22, 54, 3] and ``body_quat``
[22, 54, 4] (wxyz) in the trunk frame; ``com`` [22, 3]; ``body_mass`` [54]; ``body_ipos`` [54, 3], each body's mass
centre in its frame, and ``body_inertia`` [54, 3, 3] about it in that frame; ``soft_lower`` and ``soft_upper`` [31].
bfm_wm's t2.xml welds each fixed link of Booster's URDF into its parent body (the palm, the fingertip touch pads, the
logo), so a body can hold several URDF links.
"""

import argparse
import ast
import hashlib
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / "cutamp" / "robots" / "assets" / "t2_31dof"
PROVENANCE = REPO / "builders" / "robot_model" / "t2" / "PROVENANCE.yml"
OUT = ASSETS / "mujoco_fixture.npz"
XML = Path("assets/t2/t2_description/mjcf/t2.xml")  # in bfm_wm
HEAD = ("aa_head_yaw_joint", "head_pitch_joint")
NUM_RANDOM = 20


def _from_t2_file(path: Path) -> tuple[list, float]:
    """T2_JOINT_NAMES and the robot config's soft_joint_pos_limit_factor, parsed from bfm_wm's robot/t2.py."""
    tree = ast.parse(path.read_text())
    (names,) = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "T2_JOINT_NAMES"]
    (factor,) = [ast.literal_eval(node.value) for node in ast.walk(tree)
                 if isinstance(node, ast.keyword) and node.arg == "soft_joint_pos_limit_factor"]
    return names, float(factor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bfm_wm", type=Path, default=Path("/home/yoonwoo/bfm_wm"), help="bfm_wm's checkout")
    args = parser.parse_args()

    xml_sha1 = hashlib.sha1((args.bfm_wm / XML).read_bytes()).hexdigest()
    pinned = yaml.safe_load(PROVENANCE.read_text())["sources"]["t2_xml"]["sha1"]
    assert xml_sha1 == pinned, f"bfm_wm's t2.xml is {xml_sha1}, PROVENANCE.yml pins {pinned}"
    t2_joint_names, factor = _from_t2_file(args.bfm_wm / "robot" / "t2.py")
    print(f"soft_joint_pos_limit_factor = {factor!r}, parsed from robot/t2.py")

    m = mujoco.MjModel.from_xml_path(str(args.bfm_wm / XML))
    d = mujoco.MjData(m)
    joint_names = [m.joint(j).name for j in range(1, m.njnt)]
    assert joint_names == t2_joint_names, joint_names
    assert m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE and (m.jnt_type[1:] == mujoco.mjtJoint.mjJNT_HINGE).all()
    assert m.nq == 7 + len(joint_names) and (m.jnt_qposadr[1:] == np.arange(7, m.nq)).all()
    body_names = [m.body(b).name for b in range(1, m.nbody)]
    assert body_names[0] == "trunk" and m.body_jntadr[1] == 0, body_names

    # bfm_wm's soft limits: the MJCF range's midpoint plus and minus factor times its half-width
    lo, hi = m.jnt_range[1:].T
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * factor
    soft_lower, soft_upper = mid - half, mid + half

    block = yaml.safe_load((ASSETS / "t2_31dof.yml").read_text())["cutamp"]
    home = dict(zip(block["joint_order"], block["home"]))
    rng = np.random.default_rng(0)
    confs = np.concatenate([np.array([[home.get(j, 0.0) for j in joint_names]]), np.zeros((1, len(joint_names))),
                            rng.uniform(soft_lower, soft_upper, size=(NUM_RANDOM, len(joint_names)))])
    confs[:, [joint_names.index(h) for h in HEAD]] = 0.0

    body_pos = np.zeros((len(confs), len(body_names), 3))
    body_quat = np.zeros((len(confs), len(body_names), 4))
    com = np.zeros((len(confs), 3))
    for k, q in enumerate(confs):
        d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]  # the free joint at the identity: the world frame is the trunk frame
        d.qpos[7:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        body_pos[k], body_quat[k], com[k] = d.xpos[1:], d.xquat[1:], d.subtree_com[1]
    assert not body_pos[:, 0].any() and (body_quat[:, 0] == [1, 0, 0, 0]).all()

    body_inertia = np.zeros((len(body_names), 3, 3))
    for b in range(1, m.nbody):  # MuJoCo keeps principal moments in a frame turned by body_iquat
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.body_iquat[b])
        rot = rot.reshape(3, 3)
        body_inertia[b - 1] = rot @ np.diag(m.body_inertia[b]) @ rot.T

    np.savez_compressed(
        OUT, t2_xml_sha1=np.array(xml_sha1), body_names=np.array(body_names), joint_names=np.array(joint_names),
        confs=confs, body_pos=body_pos, body_quat=body_quat, com=com, body_mass=m.body_mass[1:].copy(),
        body_ipos=m.body_ipos[1:].copy(), body_inertia=body_inertia, soft_lower=soft_lower, soft_upper=soft_upper)
    print(f"wrote {OUT.name}: {len(confs)} confs, {len(body_names)} bodies, {m.body_mass[1:].sum()!r} kg, "
          f"MuJoCo {mujoco.__version__}")


if __name__ == "__main__":
    main()
