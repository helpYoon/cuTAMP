# T2 step model

The learned step model of the Booster T2's controller. cuTAMP loads it with
`cutamp.stepping.landing_predictor.LandingPredictor` from a robot model's `step.bundle`.

| File | What it is |
| --- | --- |
| `landing-t2hk-h4.pt` | TorchScript archive: the frozen bfm_wm T2 step policy and world model, sole forward kinematics (from the T2's MJCF, with the fixed rotations of its hip bodies) and the deployed 50 Hz clock (10 history ticks; a step is given 43 + 26 ticks per metre of travel, inside 40 to 70). Its `extra/landing.json` (format 3) also holds the controller's facts the planner reads: the 134-number dynamics context with its centre, scale and slices, the evaluation context in raw units (a 4-tick delay), the clock range, the standing start (height 0.984 m, pitch -0.05 rad) and the sole box. It runs on logical CUDA device 0 and needs no bfm_wm import or simulator. |
| `bfm-wm-notices.md` | bfm_wm's third-party notices at the exported revision: the MIT licenses of the BlinkMimic 2-derived code (bfm_wm's `src/`) compiled into the archive, and the terms of the motion data the controller was trained on. |

## Provenance

The model file comes from bfm_wm, the repository that trains the controller and its world
model. **bfm_wm is not public yet**, so it cannot be rebuilt from this repository. It is a
frozen export:

- checkpoint sha256 `6166fe3e6a429c85bd46fa06c664f1e5a970576de8eca76a4ef1e72e960cb74a`
  (`logs/t2hk_land_h4/ckpt_004000.pt`: the landing encoder trained on policy seed 1 of
  robot `t2_measured`, step 4000), bfm_wm revision `e5b476a4`, clean tree;
- exported with PyTorch 2.9.0+cu128 by this repository's `experiments/export_landing.py --robot t2`;
  the archive's `extra/landing.json` records the checkpoint, the revision, the hashes of
  bfm_wm's sources and of the two export scripts, and a hash of that record itself
  (`deployment_sha256` `c9c3b860a1739f1063e75239192d7376aa5147f010c339599ef625ebb2be5fef`);
- the exporter removes the archive's debug records (source line maps holding local paths)
  and writes the file only after these checks pass: its sole kinematics against MuJoCo's
  (1.1e-7 m, 2.9e-7 rad), the standing start on the floor and level (9.35 mm, 5.7e-5 deg),
  the traced tick against the eager one on a second batch shape and the written archive
  against the eager one (both 0), and a 0.30 m forward step given the clock rule's 51 ticks;
- the planner checks only the archive's format number, not which checkpoint it was
  exported from; `sha256sum` below is the check that the file is the shipped one.

bfm_wm's own tests of this checkpoint, in simulation (its `logs/t2hk_land_h4`): the landing
test sent 238 commands from the default stance with 0 falls and a median error at the deadline
of 0.93 cm and 0.34 deg (`landing_test.log`), and 171 of 210 commanded stances were held for
10 s (`hold/hold_box.log`).

The export runs with bfm_wm's Python from this repository's root, on CUDA device 0 (the
traced kinematics hold device constants):

```bash
CUDA_VISIBLE_DEVICES=0 <bfm_wm>/.venv/bin/python -B experiments/export_landing.py --robot t2 --bfm-root <bfm_wm>
```

```bash
sha256sum -c <<'EOF'
08d485ba1e84efcb0e50b2ee98d6b536401a2b71cd01a188e1361bf8bd5104b1  models/t2_landing/landing-t2hk-h4.pt
EOF
grep -c -a /home/ models/t2_landing/landing-t2hk-h4.pt   # 0: no local path; the archive's records are stored uncompressed
```
