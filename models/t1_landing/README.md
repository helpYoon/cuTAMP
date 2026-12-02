# T1 step model

The learned step model the planner uses.
cuTAMP loads it with `cutamp.stepping.landing_predictor.LandingPredictor` from the T1 model's
`step.bundle` (`cutamp/robots/t1.py`). The file is format 2, which holds no controller facts:
the loader keeps the T1's (`FORMAT_2`).

| File | What it is |
| --- | --- |
| `landing-seed3.pt` | TorchScript archive: the frozen bfm_wm step policy and world model, sole forward kinematics and the deployed 50 Hz clock (10 history ticks). The planner runs it every `reik_interval` Adam steps on the particles' commands; its landings and their slope enter the costs, and nothing is run after the loop. It runs on logical CUDA device 0 and needs no bfm_wm import or simulator. |
| `bfm-wm-notices.md` | bfm_wm's third-party notices: the MIT licenses of the BlinkMimic 2-derived code (bfm_wm's `src/`) compiled into the archive, and the terms of the motion data the controller was trained on. |

## Provenance

The model file comes from bfm_wm, the repository that trains the T1
controller and its world model. **bfm_wm is not public yet**, so it
cannot be rebuilt from this repository. It is a frozen export:

- checkpoint sha256 `766d602d8cabf1ccacfad7b59d7d09baac53ad17b59b9f6ead57e09739435f8b`
  (seed 3, step 4000), bfm_wm revision `76aba69c` plus the uncommitted step-command code;
- `landing-seed3.pt` was exported with PyTorch 2.9.0+cu128; the archive's
  `extra/landing.json` records the checkpoint,
  revision and source hashes;
- the archive's debug records (source line maps holding local paths) were removed
  after export; its code, weights and metadata are unchanged;
- the planner checks only the archive's format number, not which checkpoint it
  was exported from; `sha256sum` below is the check that the file is the shipped one.

An earlier version of the exporter, then `experiments/export_t1_landing.py` and now
`experiments/export_landing.py --robot t1`, made `landing-seed3.pt` (the hashes the file
records are of that version); the script runs with bfm_wm's Python and, for the T1, writes
under `data/`, which is not tracked. It imports the controller and world model from
`experiments/landing_model.py` (then `experiments/t1_landing_model.py`, once the
landing-accuracy scorer `score_t1_landing_accuracy.py`; git history keeps it); the planner
no longer reads its table.

```bash
sha256sum -c <<'EOF'
2f8002e1dcf16957a7f64d37aacb89ca10e3a579cfc1c1756d154381b90f6c47  models/t1_landing/landing-seed3.pt
EOF
```
