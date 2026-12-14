"""Compare the T2's frozen step model with bfm_wm's simulator recording of the same one-step commands."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch

from cutamp.robots import load_t2
from cutamp.stepping.landing_predictor import LandingPredictor, nominal_landing_dynamics
from cutamp.stepping.stance import UNIT_M, UNIT_RAD
from cutamp.stepping.stance import wrap as stance_wrap
from cutamp.stepping.step_validation import CONTROL_DT


def wrap(a):
    """Apply :func:`cutamp.stepping.stance.wrap` to a numpy array."""
    return stance_wrap(torch.as_tensor(a)).numpy()


def compose(P, c):
    """Return the world pose of ``c``, an (x, y, yaw) pose given in frame ``P``."""
    cs, sn = np.cos(P[..., 2]), np.sin(P[..., 2])
    return np.stack((P[..., 0] + cs * c[..., 0] - sn * c[..., 1], P[..., 1] + sn * c[..., 0] + cs * c[..., 1],
                     wrap(P[..., 2] + c[..., 2])), -1)


def rel(X, P):
    """Return the pose ``X`` in frame ``P``."""
    cs, sn = np.cos(P[..., 2]), np.sin(P[..., 2])
    dx, dy = X[..., 0] - P[..., 0], X[..., 1] - P[..., 1]
    return np.stack((cs * dx + sn * dy, -sn * dx + cs * dy, wrap(X[..., 2] - P[..., 2])), -1)


def rollout(p, swing, command, lag, hold):
    """Return the model's soles, clock and per-check passes for one step per command from its standing start."""
    n = len(command)
    out = {key: np.zeros((n, 2, 3)) for key in ("issue", "deadline", "planner_hold")}
    out["clock"] = np.zeros(n, dtype=int)
    for key in ("deadline_ok", "support_ok", "hold_ok", "contact_ok", "landed_ok"):
        out[key] = np.zeros(n, dtype=bool)
    out["hold_xy_m"], out["hold_yaw_rad"], out["below_floor_m"] = np.zeros(n), np.zeros(n), np.zeros(n)
    for side in (0, 1):
        idx = np.nonzero(swing == side)[0]
        if not len(idx):
            continue
        context = nominal_landing_dynamics(p, len(idx), lag)
        with torch.no_grad():
            start = p.standing_start(context)
            u = torch.tensor(command[idx], dtype=torch.float32, device=p.device)[:, None]
            step = p.rollout(start, "LR"[side], u, final_hold_ticks=hold).steps[0]
        clock = step.clock.cpu().numpy()
        trace, j = step.sole_trace.cpu().double().numpy(), np.arange(len(idx))
        out["issue"][idx] = p.model.feet(start.tensors[:6])[0].cpu().double().numpy()
        out["deadline"][idx] = trace[j, clock - 1]
        if hold >= p.hold_ticks:
            out["planner_hold"][idx] = trace[j, clock - 1 + p.hold_ticks]
        out["clock"][idx] = clock
        ph = step.phases
        for key in ("deadline_ok", "support_ok", "hold_ok"):
            out[key][idx] = getattr(ph, key).cpu().numpy()
        out["hold_xy_m"][idx] = ph.hold_xy.amax(-1).cpu().numpy()
        out["hold_yaw_rad"][idx] = ph.hold_yaw.amax(-1).cpu().numpy()
        height, tilt, valid = step.sole_height, step.sole_tilt, step.valid_ticks
        # The floor checks of step_validation.validate_step_geometry.
        out["contact_ok"][idx] = ((height >= -UNIT_M) | ~valid[:, :, None]).all((1, 2)).cpu().numpy()
        out["below_floor_m"][idx] = (-height).masked_fill(~valid[:, :, None], 0).amax((1, 2)).clamp_min(0).cpu().numpy()
        out["landed_ok"][idx] = ((height[:, -1].abs() <= UNIT_M).all(-1)
                                 & (tilt[:, -1] <= UNIT_RAD).all(-1)).cpu().numpy()
    out["all_ok"] = out["deadline_ok"] & out["support_ok"] & out["hold_ok"] & out["contact_ok"] & out["landed_ok"]
    return out


def main():
    """Print both comparison tables and optionally save their arrays."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bfm_wm", type=Path, help="bfm_wm's checkout (read only)")
    ap.add_argument("recording", type=Path, help="hold_check.py's .npz, under bfm_wm or absolute")
    ap.add_argument("--long_hold", type=int, default=500, help="the long hold, in control ticks")
    ap.add_argument("--out", type=Path, help="save the per-command arrays here (.npz)")
    a = ap.parse_args()

    recording = a.recording if a.recording.is_absolute() else a.bfm_wm / a.recording
    revision = subprocess.run(("git", "-C", str(a.bfm_wm), "rev-parse", "--short", "HEAD"), capture_output=True,
                              text=True, check=False).stdout.strip() or "unknown"
    d = np.load(recording)
    rows, pose, dl = d["rows"].astype(float), d["pose"].astype(float), d["dl"].astype(int)
    held, kind, lost_s = d["held"].astype(bool), d["kind"].astype(str), d["lost_s"].astype(float)
    n = len(rows)
    swing, command, recorded_clock = rows[:, 0].astype(int), rows[:, 1:4], rows[:, 4].astype(int)
    issue, k = dl - recorded_clock, np.arange(n)

    model = load_t2()
    p = LandingPredictor(model.step.bundle)
    planner_hold = p.hold_ticks  # the planner's final hold
    delays = np.asarray(p.nominal_raw)[p.context_slices["delay"]]
    if len(set(delays.tolist())) != 1:
        raise ValueError(f"the bundle's evaluation delays differ: {delays.tolist()}")
    recorded_delay, lag = int(delays[0]), model.step.lag
    sim_ticks = pose.shape[0] - 1 - dl  # ticks recorded after each deadline

    print(f"{model.step.bundle.name} against {recording.name} (bfm_wm {revision}): {n} one-step commands, "
          f"issued at tick {np.unique(issue).tolist()}; the simulator held {held.sum()} for "
          f"{sim_ticks.min()}-{sim_ticks.max()} ticks after the deadline")

    # ---- 1. The model against the recording, at the recording's delay.
    m = rollout(p, swing, command, recorded_delay, planner_hold)
    sim = {"issue": pose[issue, k], "deadline": pose[dl, k], "planner_hold": pose[dl + planner_hold, k]}
    arrays = {"recorded_delay": recorded_delay, "lag": lag, "held": held, "kind": kind, "lost_s": lost_s,
              "model_clock": m["clock"], "recorded_clock": recorded_clock}
    print(f"\n1. The model against the simulator, delay {recorded_delay} (as recorded). Clock: the model's differs from "
          f"the recorded one by at most {np.abs(m['clock'] - recorded_clock).max()} tick(s) "
          f"({(m['clock'] != recorded_clock).sum()} of {n} differ).")
    print("   Each sole's move from its pose at issue (planted sole's issue frame), model minus simulator:")
    print(f"   {'when':18s} {'sole':8s} {'cm median':>9s} {'cm p95':>7s} {'deg median':>10s} {'deg p95':>8s}")
    for when, label in (("deadline", "deadline"), ("planner_hold", f"deadline + {planner_hold}")):
        for s, name in ((swing, "swing"), (1 - swing, "planted")):
            x = rel(m[when][k, s], m["issue"][k, 1 - swing])
            y = rel(sim[when][k, s], sim["issue"][k, 1 - swing])
            cm, deg = np.hypot(*(x - y)[:, :2].T) * 100, np.degrees(np.abs(wrap((x - y)[:, 2])))
            arrays[f"model_vs_sim_{when}_{name}_cm"], arrays[f"model_vs_sim_{when}_{name}_deg"] = cm, deg
            print(f"   {label:18s} {name:8s} {np.median(cm):9.2f} {np.percentile(cm, 95):7.2f} "
                  f"{np.median(deg):10.2f} {np.percentile(deg, 95):8.2f}")
    print("   Both soles within 2 cm and 1 deg of the commanded stance (the rule the planner dropped on 2026-11-23):")
    for when, label in (("deadline", "deadline"), ("planner_hold", f"deadline + {planner_hold}")):
        for source, poses in (("simulator", sim), ("model", m)):
            ref = poses["issue"].copy()
            ref[k, swing] = compose(poses["issue"][k, 1 - swing], command)
            e = poses[when] - ref
            ok = ((np.hypot(e[..., 0], e[..., 1]) < 0.02) & (np.abs(wrap(e[..., 2])) < np.radians(1))).all(1)
            arrays[f"{source}_{when}_within_2cm_1deg"] = ok
            print(f"     {label:18s} {source:9s} {ok.sum():3d} of {n}")

    # ---- 2. The planner's step checks at the planner's lag, against the simulator's verdict.
    left = np.round(lost_s / CONTROL_DT)  # ticks after the deadline at which the simulator left the stance, or inf
    groups = {
        "held (simulator)": held,
        "not held (simulator)": ~held,
        f"  left within {planner_hold} ticks": ~held & (left <= planner_hold),
        f"  left after {planner_hold} ticks": ~held & (left > planner_hold),
        "  of which missed the landing": ~held & (kind == "m"),
    }
    checks = (("hold_ok", "hold"), ("deadline_ok", "deadline"), ("support_ok", "support"),
              ("contact_ok", "contact"), ("landed_ok", "landed"), ("all_ok", "all"))
    print(f"\n2. The planner's step checks on the model's step, lag {lag} (the planner's). Rejected by each check, "
          "per group of the simulator's verdict:")
    for hold in (planner_hold, a.long_hold):
        r = rollout(p, swing, command, lag, hold)
        for key, _ in checks:
            arrays[f"lag_hold{hold}_{key}"] = r[key]
        arrays[f"lag_hold{hold}_hold_xy_m"], arrays[f"lag_hold{hold}_hold_yaw_rad"] = r["hold_xy_m"], r["hold_yaw_rad"]
        print(f"   final hold {hold} ticks ({hold * CONTROL_DT:g} s):")
        print(f"   {'group':32s} {'n':>4s} " + " ".join(f"{label:>8s}" for _, label in checks)
              + f" {'hold drift median, cm / deg':>28s}")
        for name, mask in groups.items():
            drift = (f"{100 * np.median(r['hold_xy_m'][mask]):.2f} / {np.degrees(np.median(r['hold_yaw_rad'][mask])):.2f}"
                     if mask.any() else "-")
            print(f"   {name:32s} {mask.sum():4d} " + " ".join(f"{(~r[key] & mask).sum():8d}" for key, _ in checks)
                  + f" {drift:>28s}")
        print(f"   {'all':32s} {n:4d} " + " ".join(f"{(~r[key]).sum():8d}" for key, _ in checks))
        arrays[f"lag_hold{hold}_below_floor_m"] = r["below_floor_m"]
        deep = r["below_floor_m"][~r["contact_ok"]]
        phases_landed = r["deadline_ok"] & r["support_ok"] & r["hold_ok"] & r["landed_ok"]
        print(f"   passed: all {r['all_ok'].sum()} of {n}; without the contact line {phases_landed.sum()} of {n}. "
              f"Contact rejections, deepest sole below the floor during the step: "
              + (f"median {1000 * np.median(deep):.1f} mm, max {1000 * deep.max():.1f} mm" if len(deep) else "none"))
    if a.out:
        np.savez(a.out, **arrays)
        print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
