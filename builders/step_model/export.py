"""Export one robot's frozen step controller and world model as one differentiable CUDA tick for cuTAMP, with
bfm_wm's Python.

Example from the cuTAMP checkout:
  <bfm_wm>/.venv/bin/python -B builders/step_model/export.py --robot t2 --bfm-root <bfm_wm>

The archive contains the frozen networks, sole FK, the deployed clock, the controller's facts the planner reads
(joints, history, the dynamics context's layout and evaluation values, the clock's range, the standing start, the
sole) and provenance. cuTAMP loads it without importing the training repository or a simulator. It is written only
after its checks pass: the sole FK against MuJoCo's (a robot whose FK is read from its MuJoCo model), the standing
start's soles level and down, the traced tick against the eager one on a second batch shape, and the clock of a
0.30 m forward step against the robot's clock rule, and that the same step commanded on a fresh state is taken exactly
when the checkpoint was trained for it. Its debug records (source line maps, which hold local paths)
are left out.
"""

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from landing_model import Model, sha

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("src/networks.py", "src/dr.py", "src/mdp.py", "src/landing.py", "src/motion.py", "src/sensing.py",
           "utils/rotations.py", "utils/export_landing.py", "utils/velocity_rig.py", "robot/spec.py")


@dataclass(frozen=True)
class Robot:
    spec: str  # bfm_wm's robot spec module
    checkpoint: str  # under bfm_wm
    sha256: str  # the checkpoint's
    sources: tuple[str, ...]  # files under bfm_wm whose hashes the archive records, beside SOURCES
    output: str  # under the cuTAMP checkout


ROBOTS = {
    # The checkpoint was trained in a copy of bfm_wm (models/t2_landing/README.md); put it at this path to re-export.
    "t2": Robot("robot.t2_measured", "logs/land_now_s1/ckpt_004000.pt",
                "ee51f3db7565181717357f37295d0e920f187724d9f2351e746aacf77d59c596",
                ("robot/t2.py", "robot/t2_measured.py", "robot/t1.py", "assets/t2/t2_description/mjcf/t2.xml"),
                "models/t2_landing/landing-land-now-s1.pt"),
}


class LandingTick(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.policy = model.policy
        self.wm = model.wm
        self.register_buffer("home_joints", model.q0)
        self.model = model

    def forward(self, state, command, context):
        return self.model.tick(state, command, context)

    def feet(self, physical):
        values = self.model.landing.soles(*self.model.kin.forward(*physical))
        return values["pose"], values["h"], values["tilt"]


def nominal_raw(model):
    """bfm_wm's evaluation context in raw units (src/dr.py DomainRandomizer.startup in eval_mode): floor friction 1.0,
    every delay the spec's eval_delay, every factor (joint friction, kp, kd) 1, encoder and CoM offsets and the added
    trunk mass 0."""
    raw = [0.0] * model.layout.dim
    values = {"friction": 1.0, "delay": float(model.spec.eval_delay), "joint_friction": 1.0, "kp": 1.0, "kd": 1.0}
    for name, span in model.layout.slices.items():
        raw[span] = [values.get(name, 0.0)] * (span.stop - span.start)
    return raw


def check_feet_against_mujoco(model, count=8, seed=0):
    """The FK against MuJoCo's mj_forward: both foot bodies' positions and rotations at ``count`` random root poses
    and joint vectors inside the joints' ranges. Returns the largest position and rotation-entry differences."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(model.spec.mjcf_path)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    joints = [m.joint(n).id for n in model.spec.joint_names]
    assert all(m.jnt_limited[j] for j in joints)
    lo, hi = m.jnt_range[joints].T
    feet = [m.body(f).id for f in model.spec.feet]
    q = rng.uniform(lo, hi, (count, len(joints)))
    p = rng.uniform(-1.0, 1.0, (count, 3))
    quat = rng.normal(size=(count, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    R = np.zeros((count, 9))
    want_p, want_R = np.zeros((count, 2, 3)), np.zeros((count, 2, 3, 3))
    for k in range(count):
        mujoco.mju_quat2Mat(R[k], quat[k])
        d.qpos[:] = m.qpos0
        d.qpos[:7] = (*p[k], *quat[k])
        d.qpos[m.jnt_qposadr[joints]] = q[k]
        mujoco.mj_forward(m, d)
        want_p[k], want_R[k] = d.xpos[feet], d.xmat[feet].reshape(2, 3, 3)
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=model.device)
    zero = t(np.zeros((count, 3)))
    got_p, got_R, _, _ = model.kin.forward(t(p), t(R.reshape(count, 3, 3)), zero, zero, t(q), torch.zeros_like(t(q)))
    return (float(np.abs(got_p.double().cpu().numpy() - want_p).max()),
            float(np.abs(got_R.double().cpu().numpy() - want_R).max()))


def strip_debug_records(source, target):
    """Copy the TorchScript archive ``source`` to ``target`` without its ``*.debug_pkl`` records, through torch's own
    archive writer (records stay 64-byte aligned; the archive's folder is named after ``target``)."""
    reader = torch._C.PyTorchFileReader(str(source))
    writer = torch._C.PyTorchFileWriter(str(target))
    for name in reader.get_all_records():
        if name.endswith(".debug_pkl") or name == ".data/serialization_id":  # the writer writes its own id
            continue
        data = reader.get_record(name)
        writer.write_record(name, data, len(data))
    writer.write_end_of_file()


def export(robot_name, bfm_root, output):
    if torch.cuda.current_device() != 0:
        raise ValueError("Export on logical CUDA device 0; the traced FK uses device-specific constants")
    robot = ROBOTS[robot_name]
    checkpoint = bfm_root / robot.checkpoint
    if sha(checkpoint) != robot.sha256:
        raise ValueError(f"Unexpected {robot_name} landing checkpoint: {checkpoint}")
    model = Model(bfm_root, robot.spec, checkpoint, "cuda")
    module = LandingTick(model).eval().requires_grad_(False)
    J, dim, cfg = len(model.q0), model.layout.dim, model.cfg
    print(f"{robot_name}: {model.spec.name}, {J} joints, a {dim}-number context, clock "
          f"{cfg.clock_base:g} + {cfg.clock_per_m:g} per metre in {cfg.clock_range}, sole {model.spec.sole}")

    dp, dR = check_feet_against_mujoco(model)
    print(f"sole FK against MuJoCo's mj_forward (8 random poses): position {dp:.2e} m, rotation {dR:.2e}")
    # float32 rounding over a nine-joint chain about 1 m long: a few 1e-7
    assert dp < 1e-5 and dR < 1e-5, "the sole FK is not MuJoCo's"

    # The standing start: both soles level and down, within the planner's own lines (cutamp.stepping.landing_predictor:
    # landing_errors' 1 deg, LandingProfile.deadline_height's 2 cm)
    _, h, tilt = module.feet(model.reset(1)[:6])
    print(f"standing start (z {model.standing['height']}, pitch {model.standing['pitch']:.6f}): lowest sole corner "
          f"{h.tolist()} m above the floor, tilt {torch.rad2deg(tilt).tolist()} deg")
    assert (tilt < math.radians(1)).all() and (h >= 0).all() and (h < 0.02).all(), "the start's soles are not level and down"

    state = model.reset(2)
    cmd = torch.zeros(2, 5, device="cuda")
    ctx = torch.zeros(2, dim, device="cuda")
    traced = torch.jit.trace_module(module, {"forward": (state, cmd, ctx), "feet": (state[:6],)}, check_trace=False)
    # Verify that a different batch shape really advances both deployed foot clocks.
    state = model.reset(3)
    cmd = cmd[:1].repeat(3, 1)
    ctx = ctx[:1].repeat(3, 1)
    for _ in range(50):
        state = model.tick(state, cmd, ctx)
    _, h, tilt = module.feet(state[:6])
    print(f"after 50 hold ticks: lowest sole corner {h[0].tolist()} m, tilt {torch.rad2deg(tilt[0]).tolist()} deg")
    held = state
    cmd[:, 0] = 1.0
    cmd[1, 1] = 1.0
    cmd[:, 2:] = cmd.new_tensor([[0.12, 0.21, 0.0], [0.12, -0.21, 0.0], [0.24, 0.21, 0.0]])
    expected = model.tick(state, cmd, ctx)
    actual = traced(state, cmd, ctx)
    largest = max(float((value - ref).abs().max()) for value, ref in zip(actual, expected))
    for value, ref in zip(actual, expected):
        torch.testing.assert_close(value, ref, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(traced.feet(actual[:6])[0], model.pose(expected[:6]), rtol=2e-5, atol=2e-6)
    print(f"traced tick against eager on a batch of 3 issuing three steps: largest difference {largest:.2e}")

    # The clock of a 0.30 m forward step of the left sole from where it stands: the robot's rule (robot.landing over
    # LandingCfg; the T2's 43 + 26 per metre)
    pose = traced.feet(held[:6])[0][:1]
    cur = model.landing.relative(pose[:, 0], pose[:, 1])
    issue = torch.cat((cmd.new_tensor([[1.0, 0.0]]), cur + cur.new_tensor([0.30, 0.0, 0.0])), -1)
    clock = int(traced(tuple(x[:1] for x in held), issue, ctx[:1])[-1][0, 2]) + 1
    rule = round(cfg.clock_base + cfg.clock_per_m * 0.30)
    print(f"a 0.30 m forward step is given {clock} ticks; the rule gives {rule}")
    assert clock == rule, "the deployed clock is not the robot's"

    # A checkpoint trained with held-reach starts takes the same step on a fresh state (zero clock, never ticked),
    # with no SETTLE; any other leaves it: its first tick is a reset's
    fresh = model.reset(1)
    pose = traced.feet(fresh[:6])[0]
    cur = model.landing.relative(pose[:, 0], pose[:, 1])
    issue = torch.cat((cmd.new_tensor([[1.0, 0.0]]), cur + cur.new_tensor([0.30, 0.0, 0.0])), -1)
    first = traced(fresh, issue, ctx[:1])[-1][0]
    taken = bool(first[2] > 0) and bool(first[3] == 0)
    print(f"a 0.30 m forward step commanded on a fresh state: {'taken' if taken else 'not taken'} "
          f"(steps_left {int(first[2])}, settle_left {int(first[3])})")
    assert taken == (cfg.reach_prob > 0), "the first tick does not follow the checkpoint's training"

    metadata = {
        "format": 3,
        "robot": robot_name,
        "cuda_index": 0,
        "checkpoint_sha256": robot.sha256,
        "joint_names": list(model.spec.joint_names),
        # rad per action unit, in joint_names' order: a hold's previous actions are (q - home) / action_scale
        "action_scale": model.spec.action_scale_list(),
        "history_ticks": model.hist,
        "control_dt": model.wm.dt,
        "context": {"center": model.layout.center.tolist(), "scale": model.layout.scale.tolist(),
                    "slices": {name: [s.start, s.stop] for name, s in model.layout.slices.items()}},
        "nominal_raw": nominal_raw(model),
        "clock_range": list(cfg.clock_range),
        # trained with held-reach starts (bfm_wm --land_reach): a command on a fresh state is taken on that tick
        "first_tick_command": cfg.reach_prob > 0,
        "standing": model.standing,
        "sole": list(model.spec.sole),
        "export_torch": str(torch.__version__),
        "bfm_revision": subprocess.check_output(["git", "-C", str(bfm_root), "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {name: sha(bfm_root / name) for name in (*SOURCES, *robot.sources)},
        "adapter_sha256": sha(Path(__file__).with_name("landing_model.py")),
        "exporter_sha256": sha(Path(__file__)),
    }
    fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    metadata["deployment_sha256"] = fingerprint
    output.parent.mkdir(parents=True, exist_ok=True)
    traced_path, written = output.with_suffix(".traced"), output.with_suffix(".tmp")
    try:
        torch.jit.save(traced, str(traced_path), _extra_files={"landing.json": json.dumps(metadata)})
        strip_debug_records(traced_path, written)
        # The written archive reproduces the eager tick as the trace did, and holds no local path
        frozen = torch.jit.load(str(written), map_location="cuda")
        written_difference = 0.0
        for value, ref in zip(frozen(state, cmd, ctx), expected):
            torch.testing.assert_close(value, ref, rtol=2e-5, atol=2e-6)
            written_difference = max(written_difference, float((value - ref).abs().max()))
        print(f"the written archive against eager: largest difference {written_difference:.2e}")
        data = written.read_bytes()
        assert b"/home/" not in data and str(Path.home()).encode() not in data, "the archive holds a local path"
        written.replace(output)
    finally:
        traced_path.unlink(missing_ok=True)
        written.unlink(missing_ok=True)
    print(f"Exported {output} ({output.stat().st_size:,} bytes, sha256 {sha(output)}), deployment {fingerprint}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=sorted(ROBOTS), required=True)
    parser.add_argument("--bfm-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="the archive (default: the robot's path in this checkout)")
    args = parser.parse_args()
    export(args.robot, args.bfm_root.resolve(), args.output or ROOT / ROBOTS[args.robot].output)
