"""Build a robot's step region (:mod:`cutamp.stepping.step_region`), the step commands its step model accepts from
standing, and write it as the asset ``load_step_region`` reads. Rebuild it after a new step model or any change the
step set's fingerprint covers.

From the repository root: ``python -B -m builders.step_set.step_region [--robot {t1,t2}] [--out PATH]``
"""

import argparse
import time

import numpy as np
import torch

from cutamp.config import ROBOTS
from cutamp.robots import load_model
from cutamp.robots.model import RobotModel
from cutamp.stepping.chart import ROOM
from cutamp.stepping.step_region import step_region_fingerprint
from cutamp.stepping.step_set import load_step_set


def build_step_region(model: RobotModel, out_path, log=print) -> None:
    """Computes ``model``'s step region and writes ``out_path`` (``accepted``, ``xs``, ``ys``, ``ps``,
    ``fingerprint``). Every cell of the step set's grid inside the step range that is a reachable step from the
    standing stance (:func:`cutamp.sampling.steps._reachable_step`) is run, for each foot, as a one-step plan from the
    step model's standing start on an empty floor, through the functions a refresh uses. A cell inside the step bound
    that is no step from standing only because it moves the foot too little is accepted without a run."""
    from curobo.scene import Cuboid
    from curobo.types import DeviceCfg

    from cutamp.optimization.loop.plan_optimization import landing_constraint_rows
    from cutamp.problem.tamp_world import TAMPWorld
    from cutamp.problem.utils import TAMPEnvironment
    from cutamp.robots import load_container
    from cutamp.sampling.steps import _MIRROR, _reachable_step
    from cutamp.stepping.landing_predictor import (
        LandingPredictor, LandingState, nominal_landing_dynamics, prediction_precision)
    from cutamp.stepping.stance import planar
    from cutamp.stepping.step_bound import planner_step_bound
    from cutamp.stepping.step_validation import StepStateAdapter, validate_step_geometry

    grid, f = load_step_set(model), model.step
    lo = np.array([-f.x_max, f.y_range[0], f.yaw_range[0]])
    hi = np.array([f.x_max, f.y_range[1], f.yaw_range[1]])
    axes = [a[(a >= l - 1e-9) & (a <= h + 1e-9)] for a, l, h in zip((grid.xs, grid.ys, grid.ps), lo, hi)]
    shape = tuple(len(a) for a in axes)
    # A cell on a face of the step range is judged a hair inside it: float32 rounding would put it outside.
    cells = torch.tensor(np.clip(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3), lo + 1e-6, hi - 1e-6))

    dc = DeviceCfg()
    predictor = LandingPredictor(f.bundle)
    adapter = StepStateAdapter(predictor, model)
    with torch.no_grad(), prediction_precision():
        standing = predictor.standing_start(nominal_landing_dynamics(predictor, 1, f.lag))
        q_init = adapter.planner(standing.tensors[:6], heading=ROOM)[0][0]
    floor = Cuboid(name="floor", dims=[4.0, 4.0, 0.2], pose=[0.0, 0.0, -0.101, 1.0, 0.0, 0.0, 0.0])
    env = TAMPEnvironment("step_region", [], [floor], {"Movable": [], "Surface": []}, frozenset(),
                          robot_start="synthetic_standing")
    world = TAMPWorld(env=env, device_cfg=dc, robot=load_container(model, dc), q_init=q_init, grasps={})
    home = planar(world.stance_soles).detach().to("cpu", torch.float64)[None]

    def judge(foot, commands):
        """[k] bool for the left-swing commands [k, 3]: the one-step plan of ``foot`` passes the step tests."""
        k = len(commands)
        u = (commands * _MIRROR if foot == "R" else commands).to(dc.device, torch.float32)[:, None]
        rep = lambda t: t.repeat(k, *([1] * (t.ndim - 1)))  # noqa: E731
        observed = LandingState(tuple(rep(t) for t in standing.tensors), rep(standing.dynamics), standing.history_source)
        with torch.no_grad(), prediction_precision():
            first = adapter.initialize(rep(q_init[None]), observed.dynamics, adapter.planner(observed.tensors[:6], heading=ROOM)[1],
                                       observed=observed, world=world, heading=ROOM)
            pred = predictor.rollout(first.state, foot, u)
            feet = predictor.model.feet(first.state.tensors[:6])[0]
            rows, hard = landing_constraint_rows(predictor, feet, foot, u, pred, model)
            ok = first.compatible & hard & (torch.cat([v.reshape(k, -1) for v in rows.values()], 1) <= 0).all(1)
            ok &= validate_step_geometry(world, adapter, pred)["valid"]
        return ok.cpu()

    bound = planner_step_bound(model, torch.device("cpu"), torch.float64)
    in_bound = bound.g(cells, torch.ones(len(cells), dtype=torch.bool)) <= 0
    accepted = np.zeros((2, len(cells)), dtype=bool)
    for side, foot in enumerate("LR"):
        reachable, _ = _reachable_step(home.expand(len(cells), -1, -1), side, cells, model)
        idx = reachable.nonzero().squeeze(1)
        short = in_bound & ~reachable  # the travel test alone separates the two; its upper end is past the range
        accepted[side] = short.numpy()
        for part in idx.split(8192):
            accepted[side, part.numpy()] = judge(foot, cells[part]).numpy()
        log(f"{model.robot} {foot}: {len(cells)} cells, {len(idx)} reachable from standing, "
            f"{int(short.sum())} too short a step from standing, {int(accepted[side].sum())} accepted")
    np.savez_compressed(out_path, accepted=accepted.reshape(2, *shape), xs=axes[0], ys=axes[1], ps=axes[2],
                        fingerprint=np.array(step_region_fingerprint(model)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robot", choices=ROBOTS, default="t2")
    ap.add_argument("--out", default=None, help="Where to write it; default: the robot's (model.step.step_region).")
    args = ap.parse_args()
    model = load_model(args.robot)
    out = args.out or model.step.step_region
    t0 = time.time()
    build_step_region(model, out)
    print(f"wrote {out} in {time.time() - t0:.0f} s")
