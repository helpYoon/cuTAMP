"""Builds a robot's step region, the step commands its step model accepts from standing, and writes it as the asset
``load_step_region`` reads. Rebuild it after a new step model or any change the step set's fingerprint covers.

python -B -m cutamp.scripts.build_step_region [--robot {t1,t2}] [--out PATH]
"""

import argparse
import time

from cutamp.config import ROBOTS
from cutamp.robots import load_model
from cutamp.stepping.step_region import build_step_region

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robot", choices=ROBOTS, default="t1")
    ap.add_argument("--out", default=None, help="Where to write it; default: the robot's (model.step.step_region).")
    args = ap.parse_args()
    model = load_model(args.robot)
    out = args.out or model.step.step_region
    t0 = time.time()
    build_step_region(model, out)
    print(f"wrote {out} in {time.time() - t0:.0f} s")
