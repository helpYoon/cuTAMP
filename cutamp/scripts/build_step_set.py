"""Builds the kinematic set of a step from a robot's planning model and writes it as the asset ``load_step_set`` reads.

python -B -m cutamp.scripts.build_step_set [--robot {t1,t2}] [--out PATH]
"""

import argparse
import dataclasses
import time

from cutamp.config import ROBOTS
from cutamp.robots import load_model
from cutamp.robots.t2 import T2_STEP
from cutamp.stepping.step_set import build_step_set

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robot", choices=ROBOTS, default="t1")
    ap.add_argument("--out", default=None, help="Where to write it; default: the robot's step set (model.step.step_set).")
    args = ap.parse_args()
    model = load_model(args.robot)
    if args.robot == "t2":  # the T2's stepping facts are not on its model yet
        model = dataclasses.replace(model, step=T2_STEP)
    out = args.out or model.step.step_set
    t0 = time.time()
    build_step_set(model, out)
    print(f"wrote {out} in {time.time() - t0:.0f} s")
