# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import logging
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch.optim import Adam
from tqdm import tqdm

from cutamp import cuda_graphs
from cutamp.optimization.loop.conf_locking import apply_grad_masks, build_grad_masks
from cutamp.config import TAMPConfiguration
from cutamp.optimization.objective.judging import ConstraintChecker
from cutamp.optimization.objective.judging import CostReducer
from cutamp.robots.t1 import GRIPPER_CLOSED, GRIPPER_OPEN
from cutamp.optimization.loop.rollout import get_conf_to_arm
from cutamp.utils.timer import TorchTimer
from cutamp.utils.visualizer import Visualizer

_log = logging.getLogger(__name__)


#: Cost types in the Adam loss: the hard constraints and the soft costs.
ADAM_CONSIDER_TYPES = frozenset(("constraint", "cost"))


def _adam_param_groups(params: List[Tuple[torch.Tensor, bool]], conf_lr: float) -> List[dict]:
    """One Adam group per learning rate, non-Confs at ``lr`` then Confs at ``conf_lr``, empty ones dropped:
    Adam launches its foreach kernels once per group, and each element's update is unchanged."""
    non_confs = [p for p, is_conf in params if not is_conf]
    confs = [p for p, is_conf in params if is_conf]
    return [g for g in ({"params": non_confs}, {"params": confs, "lr": conf_lr}) if g["params"]]


def _finite_step(optimizer: Adam, params: List[torch.Tensor]) -> torch.Tensor:
    """``optimizer.step()`` for a plan: a particle (a row, the first dimension) whose gradient is not
    finite in any parameter keeps its values, so a refresh never receives a command that is not a number. Its gradient
    rows are zeroed, so Adam's moments take no NaN, and its values are put back after the step, which the moments
    still move. A parameter without a gradient is left alone. Returns the held rows, ``[B]`` bool; no host sync."""
    graded = [p for p in params if p.grad is not None]
    held = torch.zeros(params[0].shape[0], dtype=torch.bool, device=params[0].device)
    for p in graded:
        held |= ~p.grad.reshape(p.shape[0], -1).isfinite().all(1)
    with torch.no_grad():
        rows = [held.view((-1,) + (1,) * (p.ndim - 1)) for p in graded]
        saved = [p.detach().clone() for p in graded]
        for p, row in zip(graded, rows):
            p.grad.masked_fill_(row, 0)
        optimizer.step()
        for p, row, value in zip(graded, rows, saved):
            p.copy_(torch.where(row, value, p))
    return held


class _FeasibleArchive:
    """Keep each particle's best complete feasible state across the Adam steps, by ``keys`` compared in order, smaller
    first (:func:`_quality`'s): ``score`` is the first key."""

    def __init__(self, particles, *keys):
        self.keys = [torch.full_like(key, float("inf")) for key in keys]
        self.state = {name: value.detach().clone() for name, value in particles.items()}

    @property
    def score(self):
        return self.keys[0]

    @staticmethod
    def _before(a, b):
        """``[n]`` bool: the keys ``a`` come before ``b``, compared in order."""
        before, tied = torch.zeros_like(a[0], dtype=torch.bool), torch.ones_like(a[0], dtype=torch.bool)
        for x, y in zip(a, b):
            before, tied = before | (tied & (x < y)), tied & (x == y)
        return before

    def best(self) -> list[float]:
        """The keys of the best particle on record, in order; all infinite while no particle has been valid."""
        best, tied = [], torch.ones_like(self.keys[0], dtype=torch.bool)
        for key in self.keys:
            value = key.masked_fill(~tied, float("inf"))
            best.append(value.min())
            tied = tied & (value == best[-1])
        return torch.stack(best).tolist()

    @torch.no_grad()
    def observe(self, particles, feasible, *keys):
        better = feasible & self._before(keys, self.keys)
        for saved, key in zip(self.keys, keys):
            saved.copy_(torch.where(better, key, saved))
        for name, saved in self.state.items():
            mask = better.view((-1,) + (1,) * (saved.ndim - 1))
            saved.copy_(torch.where(mask, particles[name], saved))

    @torch.no_grad()
    def restore(self, particles) -> bool:
        """Put every particle with a valid state on record back on it; whether any had one."""
        recorded = self.score.isfinite()
        if not recorded.any():
            return False
        for name, saved in self.state.items():
            mask = recorded.view((-1,) + (1,) * (saved.ndim - 1))
            value = particles[name]
            value.copy_(torch.where(mask, saved, value))
        return True


def _quality(cost_dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The numbers :class:`_FeasibleArchive` compares valid particles by, in order, smaller first: the score
    (:func:`cutamp.optimization.objective.step_costs.plan_score`), the rank (:func:`cutamp.optimization.objective.step_costs.plan_rank`) and the worst joint effort
    the plan's cost publishes (2026-11-25)."""
    soft = cost_dict["soft"]
    return soft["score"], soft["rank"], soft["effort"]


def _fixed_row_quality(cost_dict, total_cost, soft_cost):
    """Scores of the final rows: the costs, the centring distance, and the score, the rank and the worst joint
    effort, which choose the row."""
    soft = cost_dict["soft"]
    return {"best_cost": total_cost, "best_soft_cost": soft_cost, "max_center_distance_m": soft["max_center_distance_m"],
            "score": soft["score"], "rank": soft["rank"], "joint_effort": soft["effort"]}


def _best_fixed_row(quality, passing):
    """The passing row of the lowest score, then of the lowest rank, then of the lowest joint effort."""
    for key in ("score", "rank"):
        value = quality[key].masked_fill(~passing, float("inf"))
        passing = passing & (value == value.min())
    return int(quality["joint_effort"].masked_fill(~passing, float("inf")).argmin())


@dataclass
class _StepBody:
    """One Adam step's device work, run eagerly or captured as G_step: the put-back, the forward, the per-step
    scalars stacked into ``packed`` (satisfying count, loss, min cost, then the best satisfying soft cost), the backward
    with the grad masks and the gradients' hand-on. The min cost is the smallest ``cost_at_start_weights`` where the
    cost publishes it, since the weights grow. Returns ``(packed, vis)``; ``vis`` is ``None`` unless ``keep_vis``."""
    particles: dict
    #: The plan (:class:`~cutamp.optimization.loop.plan_optimization.PlanOptimization`): its postures are put back
    #: before the forward (``put_back``), the forward runs on its ``rollout_fn`` and its cost (the plan called), and
    #: after the backward their gradients are handed on to the commands and placements (``hand_on``), all in the one
    #: recording.
    plan: object
    cost_reducer: CostReducer
    get_mask: Callable[..., torch.Tensor]
    params: List[torch.Tensor]
    grad_masks: Dict[int, torch.Tensor]
    keep_vis: bool
    archive: _FeasibleArchive
    #: Whether the archive reads this step, a 0-dim bool tensor: a plan's particles are judged only right after a
    #: refresh. The loop sets it before each step, since a recorded step takes the record at every replay
    #: and can only mask it.
    judge: torch.Tensor

    def __call__(self) -> Tuple[torch.Tensor, Optional[tuple]]:
        self.plan.put_back(self.particles)
        rollout = self.plan.rollout_fn(self.particles)
        cost_dict = self.plan(rollout, self.particles)
        costs = self.cost_reducer(cost_dict, consider_types=ADAM_CONSIDER_TYPES)
        satisfying_mask = self.get_mask(cost_dict, verbose=False)
        self.archive.observe(self.particles, satisfying_mask & self.judge, *_quality(cost_dict))
        loss = costs.mean()
        # Every per-step scalar in one tensor, so the loop reads them in one
        # device-to-host copy: each .item() blocks the host until the GPU drains.
        scalars = [satisfying_mask.sum().to(costs.dtype), loss, costs.min()]
        at_start = cost_dict["soft"].get("cost_at_start_weights")
        if at_start is not None:  # the stop rule's loss clock cannot read weights that double
            scalars[2] = at_start.nan_to_num(nan=float("inf")).min()
        else:  # a row whose refresh diverged holds NaN costs: else the min is NaN and the loss clock never resets
            scalars[2] = costs.nan_to_num(nan=float("inf")).min()
        soft_costs = self.cost_reducer.soft_costs(cost_dict)
        scalars.append(soft_costs.masked_fill(~satisfying_mask, float("inf")).min())
        packed = torch.stack(scalars).detach()
        # The backward runs before the loop's bookkeeping, so elapsed[s] and the first-solution times include
        # it. It writes only .grad, which the bookkeeping doesn't read.
        loss.backward()
        apply_grad_masks([{"params": self.params}], self.grad_masks)
        self.plan.hand_on(self.particles)
        return packed, ((rollout, cost_dict, costs, satisfying_mask) if self.keep_vis else None)

    def clear_autograd(self) -> None:
        """Drop every param's ``.grad``: before a capture, so its first warm-up starts from no grads, and after
        G_step's release, when they hold its pool."""
        for p in self.params:
            p.grad = None


class _BestSnapshot:
    """The Adam loop's early-stop bookkeeping.

    Before any particle has been valid, the patience clock resets only when the best particle's loss drops by
    ``MIN_LOSS_DELTA``. Once the archive holds a valid plan, only a valid plan of a lower score resets the clock: the
    returned plan is the one of the lowest score, so neither the count of valid particles nor the loss changes it. Once that plan has rank 0, no unit of side lean
    or off centre left, the loop ends at once: it does not wait for the forward lean, the last preference, to fall
    further (user, 2026-11-25). A plan of rank 0 that is not the best one, such as a centred fold, ends nothing.
    """

    # ponytail: calibrated on one blocks_t1 trace; revisit if varying-heights traces disagree.
    MIN_LOSS_DELTA = 0.05

    def __init__(self):
        self.best_sat = -1
        self.best_step = 0
        self.last_improve_step = 0
        self._best_min_loss = float("inf")
        self._best_score = float("inf")
        self._score_step = None  # the step of the last valid plan of a lower score; None until one exists
        self.centred = False  # the best plan on record has rank 0

    def update(self, step: int, num_satisfying: int, min_loss: float):
        if num_satisfying > self.best_sat:
            self.best_sat = num_satisfying
            self.best_step = step
        if min_loss < self._best_min_loss - self.MIN_LOSS_DELTA:
            self._best_min_loss = min_loss
            self.last_improve_step = step

    def should_stop(self, step: int, patience: int, archive: _FeasibleArchive) -> bool:
        if patience <= 0:
            return False
        score, rank = archive.best()[:2]  # inf while no particle has been valid
        if score < self._best_score:
            self._best_score, self._score_step = score, step
        self.centred = rank == 0
        if self.centred:
            return True
        if self._score_step is not None:
            return step - self._score_step > patience
        return step - self.last_improve_step > patience


def _capture_step(body: _StepBody) -> cuda_graphs.CapturedGraph:
    """Capture ``body`` as G_step. Each warm-up drops every ``.grad``, so the captured AccumulateGrad
    gives each param a graph-owned ``.grad`` that every replay rewrites in place (never zero_grad it).
    The guard covers the particles, those grads and what the plan names (``body.plan.recorded()``): the tensors
    its refresh writes and the kinematics its cost runs."""
    plan = body.plan
    body.clear_autograd()

    def warmup() -> None:
        # A put-back moves the postures and counts capped rows: each warm-up undoes both.
        with torch.no_grad():
            kept = {name: body.particles[name].clone() for name in plan.gap_of}
            capped = plan.capped.clone()
        body()
        for p in body.params:
            p.grad = None
        with torch.no_grad():
            for name, q in kept.items():
                body.particles[name].copy_(q)
            plan.capped.copy_(capped)

    def ptrs() -> tuple:
        tensors, kins = plan.recorded()
        return cuda_graphs.graph_ptrs([*body.particles.values(), *(p.grad for p in body.params), *tensors], kins)

    return cuda_graphs.CapturedGraph("G_step", body, warmup, ptrs=ptrs)


def _visualize_step(visualizer: Visualizer, step: int, vis: tuple, num_satisfying: int, loss_val: float) -> None:
    """Log the best particle's last conf and object poses, the cost dict and the loss, from the step's ``vis``."""
    rollout, cost_dict, costs, satisfying_mask = vis
    # Visualize satisfying particles if we have any: lowest score, then rank, then joint effort.
    # Otherwise, just show the best particle so far.
    if num_satisfying > 0:
        soft = cost_dict["soft"]
        best_idx = _best_fixed_row({"score": soft["score"], "rank": soft["rank"],
                                    "joint_effort": soft["effort"]}, satisfying_mask)
    else:
        best_idx = costs.argmin()

    # Show last state after rolling out the best particle
    visualizer.set_time_sequence("opt_0", step)
    q_last = rollout["confs"][best_idx, -1].tolist()

    # Configs are the model's full cspace; T1RerunRobot maps them onto the URDF.
    visualizer.set_joint_positions(q_last)
    for obj in rollout["obj_to_pose"]:
        mat4x4_last = rollout["obj_to_pose"][obj][best_idx, -1]
        visualizer.log_mat4x4(f"world/{obj}", mat4x4_last)

    visualizer.log_cost_dict(cost_dict)
    visualizer.log_scalar("loss", loss_val)


def _show_rollout(visualizer: Visualizer, world, plan_skeleton, rollout, best_idx: int) -> None:
    """Step the viewer through the row ``best_idx`` of ``rollout``: the robot's posture at each pick, place and
    retract (the model's cspace), each hand's gripper on the rerun robot when one is shown (a pick's hand closed, a
    place's open, the other as it was; both open at the start), the hand's pose, the robot's spheres and every
    movable's pose."""
    conf_to_arm = get_conf_to_arm(plan_skeleton)
    rr_robot = getattr(visualizer, "robot", None)
    grippers = {"left": GRIPPER_OPEN, "right": GRIPPER_OPEN}

    def show(q: torch.Tensor) -> None:
        if hasattr(rr_robot, "set_grippers"):
            rr_robot.set_grippers(**grippers)
        visualizer.set_joint_positions(q.tolist())

    visualizer.set_time_sequence("rollout_0", 0)
    show(world.q_init)
    for obj in world.movables:
        visualizer.log_mat4x4(f"world/{obj.name}", world.get_object_pose(obj).cpu())
    for ts in range(len(rollout["conf_params"])):
        visualizer.set_time_sequence("rollout_0", ts + 1)
        arm = conf_to_arm.get(rollout["conf_params"][ts])
        if arm is not None:
            grippers[arm] = GRIPPER_CLOSED if rollout["gripper_close"][ts] else GRIPPER_OPEN
        show(rollout["confs"][best_idx, ts])
        visualizer.log_mat4x4("rollout/ee_pose", rollout["world_from_ee"][best_idx, ts].cpu())
        visualizer.log_spheres("rollout/robot_spheres", rollout["robot_spheres"][best_idx, ts].cpu())
        pose_ts = rollout["ts_to_pose_ts"][ts]
        for obj in world.movables:
            visualizer.log_mat4x4(f"world/{obj.name}", rollout["obj_to_pose"][obj.name][best_idx, pose_ts].cpu())


def run_adam_loop(plan, config: TAMPConfiguration, cost_reducer: CostReducer, constraint_checker: ConstraintChecker,
                  timer: TorchTimer, visualizer: Visualizer, *, deadline=None) -> Tuple[bool, dict, bool]:
    """Optimize the particles of ``plan`` (:class:`~cutamp.optimization.loop.plan_optimization.PlanOptimization`),
    with or without steps. Returns ``(solution_found, opt_metrics, time_exceeded)``.

    The plan names the particles Adam moves (``plan.variables``): its postures, placements and commands. It
    refreshes every ``reik_interval`` steps, its particles are judged only on the step right after a refresh, and it
    refreshes once more after the loop. Its step body puts the postures back first (``plan.put_back``), then runs on
    ``plan.rollout_fn`` and the plan's cost and hands the gradients on (``plan.hand_on``); with ``cuda_graphs`` the
    body is recorded and replayed, guarded by what ``plan.recorded()`` names. The recording holds
    the whole step but the Adam update and the clamps after it: the put-back, the forward and backward, and the
    gradients' hand-on."""
    particles, world, plan_skeleton = plan.particles, plan.world, plan.arm_skeleton
    get_satisfying_mask = constraint_checker.get_mask
    opt_metrics = {
        "plan_skeleton": [str(op) for op in plan_skeleton],
        "num_particles": config.num_particles,
    }

    timer.start("setup_optimizer")
    for name in plan.landing_confs:  # the posture a step lands in is the world model's, written by a refresh
        if name in particles:
            particles[name].requires_grad = False
    variables = plan.variables(particles)  # (name, is a posture) per particle Adam moves
    for name, _ in variables:
        particles[name].requires_grad = True
    optimizer = Adam(params=_adam_param_groups([(particles[name], posture) for name, posture in variables],
                                               config.conf_lr), lr=config.lr)

    # Per-posture gradient mask: hard-zero the joints that should not move during its action (the arm not in use).
    # See cutamp/optimization/loop/conf_locking.py for the policy.
    grad_masks = build_grad_masks(plan_skeleton, {name: particles[name] for name, posture in variables if posture},
                                  world.model)

    found_solution = False
    timer.stop("setup_optimizer")

    # Setup some more metrics
    opt_metrics["num_satisfying"] = []
    opt_metrics["loss"] = []
    opt_metrics["best_soft_costs"] = []
    opt_metrics["elapsed"] = []

    vis_every = config.opt_viz_interval
    num_steps = config.num_opt_steps
    opt_metrics["num_steps"] = num_steps

    # Adam: find satisfying particles and descend the soft
    # costs. Adam runs even when the starting values already satisfy, since the
    # goal is to actively move the particles for the soft cost; the
    # start's satisfying particles are step 0's count.
    with torch.no_grad():
        init_cost_dict = plan(plan.rollout(particles), particles)
        init_satisfying = get_satisfying_mask(init_cost_dict, verbose=False)
        init_num = init_satisfying.sum().item()
    if init_num > 0:
        # First-solution timing semantics: we already have a solution
        # from the starting values, so stamp 0.0 even though Adam is about to run.
        opt_metrics["opt_start_to_first_sol"] = 0.0
        found_solution = True

    pbar = tqdm(range(num_steps))
    start_time = time.perf_counter()
    time_exceeded = False
    best_snapshot = _BestSnapshot()
    archive = _FeasibleArchive({k: v for k, v in particles.items() if v.requires_grad}, *_quality(init_cost_dict))
    # The body puts the postures back, runs on the arm's rollout and hands the gradients on.
    body = _StepBody(
        particles, plan, cost_reducer, get_satisfying_mask,
        params=[p for g in optimizer.param_groups for p in g["params"]], grad_masks=grad_masks,
        # The no-op Visualizer skips the vis block, and with it the block's syncs.
        keep_vis=type(visualizer) is not Visualizer, archive=archive,
        judge=torch.zeros((), dtype=torch.bool, device=world.device),
    )
    step_graph = None
    use_graphs = config.cuda_graphs
    if use_graphs:
        opt_metrics.update(capture_s=None, capture_step=None)
    try:
        for step in pbar:
            if deadline is not None and time.monotonic() >= deadline:
                time_exceeded = True
                break
            timer.start("optimization_step")  # a capture's cost lands in its step
            # A plan is judged only right after a refresh; the first ran before the loop.
            judged = step % config.reik_interval == 0
            body.judge.fill_(judged)
            if use_graphs and step_graph is None:
                step_graph = _capture_step(body)
                opt_metrics["capture_s"], opt_metrics["capture_step"] = step_graph.capture_s, step
            if step_graph is not None:
                step_graph.replay()  # never zero_grad after the capture: the graph owns .grad
                packed, vis = step_graph.outputs
            else:
                optimizer.zero_grad()
                packed, vis = body()
            num_satisfying, loss_val, min_cost, best_soft = packed.tolist()
            num_satisfying = int(num_satisfying)
            opt_metrics["num_satisfying"].append(num_satisfying)

            if num_satisfying > 0 and not found_solution and judged:
                torch.cuda.synchronize()
                opt_metrics["opt_start_to_first_sol"] = time.perf_counter() - start_time
                found_solution = True

            opt_metrics["loss"].append(loss_val)

            # Soft costs are recorded even if we don't optimize them.
            opt_metrics["best_soft_costs"].append(best_soft if num_satisfying > 0 else None)

            torch.cuda.synchronize()
            opt_metrics["elapsed"].append(time.perf_counter() - start_time)

            # Early-stop bookkeeping, on the judged steps only.
            if judged:
                best_snapshot.update(step, num_satisfying, min_cost)
            if judged and best_snapshot.should_stop(step, config.early_stop_patience, archive):
                ranked = ""
                if best_snapshot._score_step is not None:
                    ranked = f"; best score {best_snapshot._best_score:.0f} at step {best_snapshot._score_step}"
                why = f"no meaningful progress for {config.early_stop_patience} steps"
                if best_snapshot.centred:
                    why = "the best plan has no unit of side lean or off centre left"
                _log.info(
                    f"Early stop at step {step}: {why} (best "
                    f"{best_snapshot.best_sat} satisfying at step {best_snapshot.best_step}{ranked})"
                )
                opt_metrics["early_stopped_at"] = step
                # Close it: the next skeleton reuses this timer.
                timer.stop("optimization_step")
                break

            # Visualize the optimization progress. We do this before stepping the optimizer to see current state.
            if vis is not None and (step % vis_every == 0 or step == num_steps - 1):
                with timer.time("visualize_opt_rollout"):
                    _visualize_step(visualizer, step, vis, num_satisfying, loss_val)

            # The body already ran the backward and the grad masks.
            plan.step(optimizer, body.params, particles)
            # Counts from 1 so the first refresh lands at step K-1 (after
            # the first batch of updates), not step 0.
            if (step + 1) % config.reik_interval == 0:
                plan.refresh(particles)  # the world model at the current commands
            timer.stop("optimization_step")
            pbar.set_description(
                f"Loss: {loss_val:.3f}, Min: {min_cost:.3f}, "
                f"{num_satisfying}/{config.num_particles} satisfying"
            )
            vis = None  # drop this step's rollout (and in eager mode its autograd graph) before the next step
    finally:  # also on early stop and on errors: no graph outlives the loop
        if step_graph is not None:
            step_graph.release()
            body.clear_autograd()

    # The current state was last judged on a stand-in, so every archived state goes back.
    restored = archive.restore(particles)
    # The last refresh: the final check below reads the world model's values. No command moves after it, so
    # it measures no slope: the particles' own rows only, without their nudged copies (2026-11-24).
    plan.refresh(particles, slopes=False)
    opt_metrics["best_num_satisfying"] = best_snapshot.best_sat
    # What Adam added over step 0, which measures the untouched start (None if no step ran:
    # best_sat stays -1), and whether the reported particles are a restored record.
    opt_metrics["adam_gain"] = (
        best_snapshot.best_sat - opt_metrics["num_satisfying"][0] if best_snapshot.best_sat >= 0 else None
    )
    opt_metrics["restored"] = restored

    # Now we've finished the optimization loop. Check the satisfying particles and compute their costs.
    with torch.no_grad():
        rollout = plan.rollout(particles)
        cost_dict = plan(rollout, particles)
        costs = cost_reducer(cost_dict, consider_types=ADAM_CONSIDER_TYPES)
        soft_costs = cost_reducer.soft_costs(cost_dict)
        satisfying_mask = get_satisfying_mask(cost_dict, verbose=True)
    num_satisfying = satisfying_mask.sum().item()
    _log.info(f"{num_satisfying}/{config.num_particles} satisfying after optimization")
    opt_metrics["num_satisfying_final"] = num_satisfying

    quality = _fixed_row_quality(cost_dict, costs, soft_costs)
    best_idx = _best_fixed_row(quality, satisfying_mask) if num_satisfying else int(costs.argmin())
    opt_metrics.update({k: float(v[best_idx]) if num_satisfying else None for k, v in quality.items()})
    opt_metrics["steps"] = plan.stats

    timer.start("visualize_rollout")
    if body.keep_vis:
        _show_rollout(visualizer, world, plan_skeleton, rollout, best_idx)
    timer.stop("visualize_rollout")
    return num_satisfying > 0, opt_metrics, time_exceeded
