# T2 step model

The learned step model of the Booster T2's controller. cuTAMP loads it with
`cutamp.stepping.landing_predictor.LandingPredictor` from a robot model's `step.bundle`.

| File | What it is |
| --- | --- |
| `landing-all-s1-landC.pt` | TorchScript archive: the frozen bfm_wm T2 step policy and world model, sole forward kinematics (from the T2's MJCF, with the fixed rotations of its hip bodies) and the deployed 50 Hz clock (10 history ticks; a step is given 43 + 26 ticks per metre of travel, inside 40 to 70). Its `extra/landing.json` (format 3) also holds the controller's facts the planner reads: the 134-number dynamics context with its centre, scale and slices, the evaluation context in raw units (a 4-tick delay), the clock range, the standing start (height 0.984 m, pitch -0.05 rad) and the sole box. It runs on logical CUDA device 0 and needs no bfm_wm import or simulator. |
| `bfm-wm-notices.md` | bfm_wm's third-party notices at the exported revision: the MIT licenses of the BlinkMimic 2-derived code (bfm_wm's `src/`) compiled into the archive, and the terms of the motion data the controller was trained on. |

## Provenance

The model file comes from bfm_wm, the repository that trains the controller and its world
model. **bfm_wm is not public yet**, so it cannot be rebuilt from this repository. It is a
frozen export:

- checkpoint sha256 `b7b216d946fb10dc4eb36b565a5439fe0acbd718410397c0aec424ed05d55ecb`
  (run `all_s1_landC`, `ckpt_004000.pt`: the landing encoder and the world model at step 4000 of the
  step stage, on policy seed 1 of robot `t2_measured`). **This checkpoint was not trained by a bfm_wm
  revision.** It was trained on 2026-12-03 in a copy of bfm_wm with three differences, none of them in
  bfm_wm yet: (1) the library also holds 27,905 reaches recorded from this planner, as tracking-only
  clips, in every stage; (2) no step starts inside a tracking-only clip (four lines in `src/motion.py`,
  two in `utils/landing_rig.py`); (3) the step stage ran with `--wm_window 32 --land_frac 0.5` (the
  world model trained on 32-tick windows, and 37.5% of the robots tracked clips instead of 12.5%).
  The archive's `bfm_revision` (`e5b476a4`) and source hashes name the bfm_wm code that loaded the
  checkpoint for the export, not the code that trained it;
- exported with PyTorch 2.9.0+cu128 by this repository's `experiments/export_landing.py`, as it was
  before this checkpoint's path and hash were pinned in it (the export named the checkpoint by hand);
  the archive's `extra/landing.json` records the checkpoint, the revision, the hashes of
  bfm_wm's sources and of the two export scripts, and a hash of that record itself
  (`deployment_sha256` `e81872596482db64c12d80916074cdfa3bad649e6f4a6b8c7f94642c083d330e`);
- the exporter removes the archive's debug records (source line maps holding local paths)
  and writes the file only after these checks pass: its sole kinematics against MuJoCo's
  (1.1e-7 m, 2.9e-7 rad), the standing start on the floor and level (9.35 mm, 5.7e-5 deg),
  the traced tick against the eager one on a second batch shape and the written archive
  against the eager one (both 0), and a 0.30 m forward step given the clock rule's 51 ticks;
- the planner checks only the archive's format number, not which checkpoint it was
  exported from; `sha256sum` below is the check that the file is the shipped one.

The landing test of this checkpoint, in simulation: 238 commands from the default stance with 0
falls, all arrived, a median error at the deadline of 1.13 cm and 0.44 deg, and still within 3 s on
93.7% (the test's line is 95%, so the default-stance part does not pass); 9,257 commands from
library stances with 0 falls, the stance kept on 98.8%, 92.9% arrived, median error 1.27 cm. The
10 s hold test of commanded stances was not run on it. The file before this one
(`landing-t2hk-h4.pt`, checkpoint `6166fe3e...`, in this repository's history) passed 0.93 cm and
0.34 deg on the same default-stance commands.

To export again, put the checkpoint at `<bfm_wm>/logs/all_s1_landC/ckpt_004000.pt`.
The export runs with bfm_wm's Python from this repository's root, on CUDA device 0 (the
traced kinematics hold device constants):

```bash
CUDA_VISIBLE_DEVICES=0 <bfm_wm>/.venv/bin/python -B experiments/export_landing.py --robot t2 --bfm-root <bfm_wm>
```

```bash
sha256sum -c <<'EOF'
437168506e165fe92952a31b113f3c408b1184d85acb0a3438fbec20ecc80b37  models/t2_landing/landing-all-s1-landC.pt
EOF
grep -c -a /home/ models/t2_landing/landing-all-s1-landC.pt   # 0: no local path; the archive's records are stored uncompressed
```
