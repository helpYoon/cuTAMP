"""Builds the kinematic set of a step from a robot's planning model and writes it as the asset ``load_step_set`` reads.

python -B -m cutamp.scripts.build_step_set [--robot t1] [--out PATH]
"""

import argparse
import time

from cutamp.config import ROBOTS
from cutamp.robots import load_model
from cutamp.stepping.step_set import build_step_set

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robot", choices=[r for r in ROBOTS if load_model(r).can_step], default="t1")
    ap.add_argument("--out", default=None, help="Where to write it; default: the robot's step set (model.step.step_set).")
    args = ap.parse_args()
    model = load_model(args.robot)
    out = args.out or model.step.step_set
    t0 = time.time()
    build_step_set(model, out)
    print(f"wrote {out} in {time.time() - t0:.0f} s")
