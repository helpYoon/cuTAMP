"""The step region: the step commands the learned step model accepts from standing.

The plan search and the sampler draw step commands uniformly over the range the controller was trained on; the step
model rejects part of that range. The region is where it accepts, found once per robot and stored on the cells of the
step set's grid (:mod:`cutamp.stepping.step_set`) that lie inside the trained range: for each swinging foot, whether a
one-step plan to that cell, from the standing start on an empty floor, passes the tests a refresh runs (the start's
hold, the step model's phase checks and rows, the step's geometry). A drawn step is legal only inside it
(:func:`cutamp.sampling.steps._legal_step`).

The region is exact for a step from standing. A step from another stance is judged by the same map, an approximation
(measured on the T2: 80 to 82 % of the two-step paths it keeps are accepted, 53 to 56 % without it). It only narrows
where steps are drawn: the step model itself judges every step of a plan in the optimization.
"""

import hashlib
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch

from cutamp.robots.model import RobotModel
from cutamp.stepping.step_set import load_step_set, step_set_fingerprint


class StepRegionMismatch(ValueError):
    """The asset was built from other model files or another step model than the ones in the tree."""


class StepRegion(NamedTuple):
    accepted: np.ndarray  # [2, nx, ny, nyaw] bool: left swing, right swing; commands in the left-swing convention
    xs: np.ndarray  # [nx] m
    ys: np.ndarray  # [ny] m
    ps: np.ndarray  # [nyaw] rad


def step_region_fingerprint(model: RobotModel) -> str:
    """The step set's fingerprint (the model's files), a colon, and the sha256 of the step model's bytes
    (``model.step.bundle``), empty when that file is missing: a robot without its step model takes no step, and the
    plan search must still run to report that."""
    bundle = model.step.bundle
    return f"{step_set_fingerprint(model)}:{hashlib.sha256(bundle.read_bytes()).hexdigest() if bundle.is_file() else ''}"


@lru_cache(maxsize=4)
def load_step_region(model: RobotModel) -> StepRegion:
    """``model``'s step region (``model.step.step_region``); raises :class:`StepRegionMismatch` when it was built from
    other files than the ones in the tree."""
    path = model.step.step_region
    z = np.load(path)
    stored, have = str(z["fingerprint"]), step_region_fingerprint(model)
    if have.endswith(":"):  # no step model in the tree: only the model's files are compared
        stored = stored.split(":")[0] + ":"
    if stored != have:
        raise StepRegionMismatch(
            f"{path}: built from files with fingerprint {stored}, but the files in the tree have {have}; rebuild it "
            f"with cutamp/scripts/build_step_region.py --robot {model.robot}"
        )
    return StepRegion(z["accepted"], z["xs"], z["ys"], z["ps"])


def inside(region: StepRegion, side: int, c: torch.Tensor) -> torch.Tensor:
    """``[N]`` bool: the left-swing commands ``c`` ``[N, 3]`` (float64, CPU) whose eight surrounding grid cells are
    all accepted for a swing of sole ``side`` (0 left, 1 right). A command off the grid is outside.

    All eight, not the nearest: on the T2's sweep scenes the nearest-cell rule kept more two-step paths the step model
    rejects (73 % accepted against 79 %) and four of sixteen plans failed, none of twelve with this rule."""
    a = torch.as_tensor(region.accepted[side])
    cube = a[:-1, :-1, :-1].clone()  # a grid cube is in when its eight corners are
    for dx, dy, dp in ((0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)):
        cube &= a[dx:a.shape[0] - 1 + dx, dy:a.shape[1] - 1 + dy, dp:a.shape[2] - 1 + dp]
    ok, index = torch.ones(len(c), dtype=torch.bool), []
    for k, axis in enumerate((region.xs, region.ys, region.ps)):
        lo, hi, n = float(axis[0]), float(axis[-1]), len(axis)
        ok &= (c[:, k] >= lo) & (c[:, k] <= hi)
        index.append(((c[:, k] - lo) / (hi - lo) * (n - 1)).floor().long().clamp(0, n - 2))
    return ok & cube[index[0], index[1], index[2]]


def build_step_region(model: RobotModel, out_path, log=print) -> None:
    """Computes ``model``'s step region and writes ``out_path`` (``accepted``, ``xs``, ``ys``, ``ps``,
    ``fingerprint``). Every cell of the step set's grid inside the trained range that is a reachable step from the
    standing stance (:func:`cutamp.sampling.steps._reachable_step`) is run, for each foot, as a one-step plan from the
    step model's standing start on an empty floor, through the functions a refresh uses."""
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
    from cutamp.stepping.step_validation import StepStateAdapter, validate_step_geometry

    grid, f = load_step_set(model), model.step
    lo = np.array([-f.x_max, f.y_range[0], f.yaw_range[0]])
    hi = np.array([f.x_max, f.y_range[1], f.yaw_range[1]])
    axes = [a[(a >= l - 1e-9) & (a <= h + 1e-9)] for a, l, h in zip((grid.xs, grid.ys, grid.ps), lo, hi)]
    shape = tuple(len(a) for a in axes)
    # A cell on a face of the trained range is judged a hair inside it: float32 rounding would put it outside.
    cells = torch.tensor(np.clip(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3), lo + 1e-6, hi - 1e-6))

    dc = DeviceCfg()
    predictor = LandingPredictor(f.bundle)
    adapter = StepStateAdapter(predictor, model)
    with torch.no_grad(), prediction_precision():
        standing = predictor.standing_start(nominal_landing_dynamics(predictor, 1, f.lag))
        q_init = adapter.planner(standing.tensors[:6])[0][0]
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
            first = adapter.initialize(rep(q_init[None]), observed.dynamics, adapter.planner(observed.tensors[:6])[1],
                                       observed=observed, world=world)
            pred = predictor.rollout(first.state, foot, u)
            feet = predictor.model.feet(first.state.tensors[:6])[0]
            rows, hard = landing_constraint_rows(predictor, feet, foot, u, pred, model)
            ok = first.compatible & hard & (torch.cat([v.reshape(k, -1) for v in rows.values()], 1) <= 0).all(1)
            ok &= validate_step_geometry(world, adapter, pred)["valid"]
        return ok.cpu()

    accepted = np.zeros((2, len(cells)), dtype=bool)
    for side, foot in enumerate("LR"):
        reachable, _ = _reachable_step(home.expand(len(cells), -1, -1), side, cells, model)
        idx = reachable.nonzero().squeeze(1)
        for part in idx.split(8192):
            accepted[side, part.numpy()] = judge(foot, cells[part]).numpy()
        log(f"{model.robot} {foot}: {len(cells)} cells, {len(idx)} reachable from standing, "
            f"{int(accepted[side].sum())} accepted")
    np.savez_compressed(out_path, accepted=accepted.reshape(2, *shape), xs=axes[0], ys=axes[1], ps=axes[2],
                        fingerprint=np.array(step_region_fingerprint(model)))
