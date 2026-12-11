# T2 step model

The learned step model of the Booster T2's controller. cuTAMP loads it with
`cutamp.stepping.landing_predictor.LandingPredictor` from a robot model's `step.bundle`.

| File | What it is |
| --- | --- |
| `landing-land-now-s1.pt` | TorchScript archive: the frozen bfm_wm T2 step policy and world model, sole forward kinematics (from the T2's MJCF, with the fixed rotations of its hip bodies) and the deployed 50 Hz clock (10 history ticks; a step is given 43 + 26 ticks per metre of travel, inside 40 to 70). Its `extra/landing.json` (format 3) also holds the controller's facts the planner reads: the 134-number dynamics context with its centre, scale and slices, the evaluation context in raw units (a 4-tick delay), the clock range, the standing start (height 0.984 m, pitch -0.05 rad) and the sole box. It runs on logical CUDA device 0 and needs no bfm_wm import or simulator. |
| `bfm-wm-notices.md` | bfm_wm's third-party notices at the exported revision: the MIT licenses of the BlinkMimic 2-derived code (bfm_wm's `src/`) compiled into the archive, and the terms of the motion data the controller was trained on. |

## Provenance

The model file comes from bfm_wm, the repository that trains the controller and its world
model. **bfm_wm is not public yet**, so it cannot be rebuilt from this repository. It is a
frozen export:

- checkpoint sha256 `ee51f3db7565181717357f37295d0e920f187724d9f2351e746aacf77d59c596`
  (run `land_now_s1`, `ckpt_004000.pt`: the landing encoder and the world model at step 4000 of the
  step stage, on policy seed 1 of robot `t2_measured`). **This checkpoint was not trained by a
  released bfm_wm revision.** It was trained on 2026-12-10 on bfm_wm's local branch `tracked-stand`
  (revision `126df32e`), which is `main` (`d139515`) plus held-reach starts: with `--land_reach 0.5`
  half of the step stage's free robots start on a held frame of a tracking-only clip (one of 27,905
  reaches recorded from this planner on 2026-12-03) and are commanded on their first tick, with no
  settling and no stand before the step. Otherwise as the file before it: the base policy
  `all_s1_rf` step 13000, the full library with its tracking-only list, `--wm_window 32
  --land_frac 0.5`. So this model **takes a command on a fresh state** (`first_tick_command` in
  `extra/landing.json`): the planner starts a step that follows an arm motion at the planned
  posture;
- exported with PyTorch 2.9.0+cu128 by this repository's `builders/step_model/export.py` from that
  branch; the archive's `extra/landing.json` records the checkpoint, the revision, the hashes of
  bfm_wm's sources and of the two export scripts, and a hash of that record itself
  (`deployment_sha256` `bfc61a86dd05ca561515435bda35e940ba45a37bffc706077718e29ad9b13985`);
- the exporter removes the archive's debug records (source line maps holding local paths)
  and writes the file only after these checks pass: its sole kinematics against MuJoCo's
  (1.1e-7 m, 2.9e-7 rad), the standing start on the floor and level (9.35 mm, 5.7e-5 deg),
  the traced tick against the eager one on a second batch shape and the written archive
  against the eager one (both 0), a 0.30 m forward step given the clock rule's 51 ticks, and the
  same step commanded on a fresh state taken on that tick;
- the planner checks only the archive's format number, not which checkpoint it was
  exported from; `sha256sum` below is the check that the file is the shipped one.

The landing test of this checkpoint, in simulation: 238 commands from the default stance with 0
falls, all arrived, a median error at the deadline of 1.04 cm and 0.42 deg, and still within 3 s on
93.3% (the test's line is 95%, so the default-stance part does not pass); 9,277 commands from
library stances with 0 falls, the stance kept on 98.2%, 94.9% arrived, median error 1.29 cm. The
10 s hold test of commanded stances was not run on it.

A step commanded on the first tick, 2,048 robots started on held reach frames, by the start's
largest joint distance from the default pose: nearest third (5 to 72 deg) no fall, median error
4.0 cm; middle third (72 to 106 deg) 9 falls, 14.4 cm; farthest third (106 to 171 deg) 36 falls,
15.4 cm (bfm_wm `tracked-stand` after its review fix: no start on a clip's last frame, which had
counted 31 of the 2,048 robots as landed with no error). From 48 retract postures of this planner (one scene): no fall, 2.7 to 4.8 cm, and the
world model's predicted landing 2.6 to 3.0 cm from the simulator's. The file before this one
(`landing-all-s1-landC.pt`, checkpoint `b7b216d9...`, in this repository's history; it settled for
25 ticks before any command) measured 1.13 cm and 0.44 deg from the default stance, and when given
the same first-tick commands in the simulator 2.1 to 3.6 cm from those retracts and 6.5 / 13.0 /
14.3 cm from held reaches (512 robots, scored before that fix): the retraining gained only near the
default pose.

To export again, put the checkpoint at `<bfm_wm>/logs/land_now_s1/ckpt_004000.pt`, with
`<bfm_wm>` on the branch that trained it.
The export runs with bfm_wm's Python from this repository's root, on CUDA device 0 (the
traced kinematics hold device constants):

```bash
CUDA_VISIBLE_DEVICES=0 <bfm_wm>/.venv/bin/python -B builders/step_model/export.py --robot t2 --bfm-root <bfm_wm>
```

```bash
sha256sum -c <<'EOF'
ab4c614358c41a1f339da0df8adbc9b33f6641594fcc30dedf3f0c1b64e2fe57  models/t2_landing/landing-land-now-s1.pt
EOF
grep -c -a /home/ models/t2_landing/landing-land-now-s1.pt   # 0: no local path; the archive's records are stored uncompressed
```
