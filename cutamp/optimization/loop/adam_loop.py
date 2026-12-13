# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#
# Modifications copyright (c) 2026 Yoonwoo Kim.

import logging
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch.optim import Adam
from tqdm import tqdm

from cutamp.optimization.loop import cuda_graphs
from cutamp.config import TAMPConfiguration
from cutamp.optimization.objective.judging import ConstraintChecker
from cutamp.optimization.objective.judging import CostReducer
from cutamp.optimization.loop.rollout import get_conf_to_arm
from cutamp.stepping.chart import chart_key, to_room
from cutamp.utils.timer import TorchTimer
from cutamp.utils.visualizer import Visualizer

_log = logging.getLogger(__name__)


def idle_arm_masks(plan_skeleton, confs: Dict[str, torch.Tensor], model) -> Dict[int, torch.Tensor]:
    """``{id(posture): mask}`` over ``confs`` (name -> posture): 0.0 on the joints of the arm the posture's action
    leaves idle, 1.0 elsewhere, for a posture whose first operator in ``plan_skeleton`` is an arm's. Adam's first step
    moves every joint with a nonzero gradient by about ``lr``, however small the gradient, so the idle arm is held by
    a zero gradient (``grad.mul_(mask)`` after the backward), not by a cost."""
    masks = {}
    for name, posture in confs.items():
        arm = next((op.operator.metadata.arm for op in plan_skeleton if name in op.values), None)
        if arm in ("left", "right"):
            masks[id(posture)] = torch.ones(posture.shape[-1], device=posture.device, dtype=posture.dtype)
            masks[id(posture)][model.right_arm if arm == "left" else model.left_arm] = 0.0
    return masks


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


def archived(particles: dict) -> dict:
    """The entries of ``particles`` a :class:`_FeasibleArchive` keeps: Adam's variables and, with each posture among
    them, its chart heading (``chart_key``), which a later refresh may change under it."""
    moved = [name for name, value in particles.items() if value.requires_grad]
    return {name: particles[name] for name in (*moved, *(chart_key(m) for m in moved if chart_key(m) in particles))}


class _FeasibleArchive:
    """Keep each particle's best complete feasible state across the Adam steps, by ``keys`` compared in order, smaller
    first (:func:`_quality`'s): the human posture cost is the first key, as in the order the motion stage tries a
    plan's valid rows in (``PlanRow.order``). Beside it ``reached``, the smallest ``keys[1:]`` (score, rank, effort)
    any valid state of each particle has had, which the early stop reads (:meth:`best`): the state they belong to
    need not be the one on record."""

    def __init__(self, particles, *keys):
        self.keys = [torch.full_like(key, float("inf")) for key in keys]
        self.reached = [key.clone() for key in self.keys[1:]]
        self.state = {name: value.detach().clone() for name, value in particles.items()}

    @staticmethod
    def _before(a, b):
        """``[n]`` bool: the keys ``a`` come before ``b``, compared in order."""
        before, tied = torch.zeros_like(a[0], dtype=torch.bool), torch.ones_like(a[0], dtype=torch.bool)
        for x, y in zip(a, b):
            before, tied = before | (tied & (x < y)), tied & (x == y)
        return before

    def best(self) -> list[float]:
        """The score, rank and effort of the best valid state any particle has had (``reached``), in order; all
        infinite while no particle has been valid."""
        best, tied = [], torch.ones_like(self.keys[0], dtype=torch.bool)
        for key in self.reached:
            value = key.masked_fill(~tied, float("inf"))
            best.append(value.min())
            tied = tied & (value == best[-1])
        return torch.stack(best).tolist()

    @torch.no_grad()
    def observe(self, particles, feasible, *keys):
        lower = feasible & self._before(keys[1:], self.reached)
        for saved, key in zip(self.reached, keys[1:]):
            saved.copy_(torch.where(lower, key, saved))
        better = feasible & self._before(keys, self.keys)
        for saved, key in zip(self.keys, keys):
            saved.copy_(torch.where(better, key, saved))
        for name, saved in self.state.items():
            mask = better.view((-1,) + (1,) * (saved.ndim - 1))
            saved.copy_(torch.where(mask, particles[name], saved))

    @torch.no_grad()
    def restore(self, particles) -> bool:
        """Put every particle with a valid state on record back on it; whether any had one."""
        recorded = self.keys[0].isfinite()
        if not recorded.any():
            return False
        for name, saved in self.state.items():
            mask = recorded.view((-1,) + (1,) * (saved.ndim - 1))
            value = particles[name]
            value.copy_(torch.where(mask, saved, value))
        return True


def _quality(cost_dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The numbers :class:`_FeasibleArchive` compares valid particles by, in order, smaller first: the human posture
    cost of the worst pick or place posture, the score (:func:`cutamp.optimization.objective.plan_costs.plan_score`),
    the rank (:func:`cutamp.optimization.objective.plan_costs.plan_rank`) and the worst joint effort the plan's cost
    publishes: the order the motion stage tries a plan's valid rows in (``PlanRow.order``)."""
    soft = cost_dict["soft"]
    return soft["human"], soft["score"], soft["rank"], soft["effort"]


def _best_fixed_row(quality, passing):
    """The passing row of the lowest score, then of the lowest rank, then of the lowest joint effort."""
    for key in ("score", "rank"):
        value = quality[key].masked_fill(~passing, float("inf"))
        passing = passing & (value == value.min())
    return int(quality["joint_effort"].masked_fill(~passing, float("inf")).argmin())


@dataclass
class _StepBody:
    """One Adam step's device work, run eagerly or captured as G_step: the constraint projection, the forward, the
    per-step scalars stacked into ``packed`` (satisfying count, loss, min cost), the backward with the grad masks and
    the gradient transfer. The min cost is the smallest ``cost_at_start_weights`` where the
    cost publishes it, since the weights grow. Returns ``(packed, vis)``; ``vis`` is ``None`` unless ``keep_vis``."""
    particles: dict
    #: The plan (:class:`~cutamp.optimization.loop.plan_optimization.PlanOptimization`): its postures are projected
    #: onto their constraints before the forward (``project_constraints``), the forward runs on its ``rollout_fn`` and
    #: its cost (the plan called), and after the backward their gradients are transferred to the commands and
    #: placements (``transfer_gradients``), all in the one recording.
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
        self.plan.project_constraints(self.particles)
        rollout = self.plan.rollout_fn(self.particles)
        cost_dict = self.plan(rollout, self.particles)
        costs = self.cost_reducer(cost_dict)
        satisfying_mask = self.get_mask(cost_dict)
        self.archive.observe(self.particles, satisfying_mask & self.judge, *_quality(cost_dict))
        loss = costs.mean()
        # Every per-step scalar in one tensor, so the loop reads them in one
        # device-to-host copy: each .item() blocks the host until the GPU drains.
        # The stop rule's loss clock cannot read weights that double; a row whose refresh diverged holds NaN costs,
        # else the min is NaN and the loss clock never resets.
        at_start = cost_dict["soft"].get("cost_at_start_weights")
        min_cost = (costs if at_start is None else at_start).nan_to_num(nan=float("inf")).min()
        packed = torch.stack([satisfying_mask.sum().to(costs.dtype), loss, min_cost]).detach()
        # The backward runs before the loop's bookkeeping, so the first-solution times include it. It writes only
        # .grad, which the bookkeeping doesn't read.
        loss.backward()
        for p in self.params:
            if id(p) in self.grad_masks and p.grad is not None:
                p.grad.mul_(self.grad_masks[id(p)])
        self.plan.transfer_gradients(self.particles)
        return packed, ((rollout, cost_dict, costs, satisfying_mask) if self.keep_vis else None)

    def clear_autograd(self) -> None:
        """Drop every param's ``.grad``: before a capture, so its first warm-up starts from no grads, and after
        G_step's release, when they hold its pool."""
        for p in self.params:
            p.grad = None


class _EarlyStop:
    """The Adam loop's early-stop bookkeeping.

    Before any particle has been valid, the patience clock resets only when the best particle's loss drops by
    ``MIN_LOSS_DELTA``. Once the archive holds a valid plan, only a valid plan of a lower score resets the clock:
    neither the count of valid particles nor the loss says a better plan was found. Once the plan of the lowest score
    has rank 0, no unit of side lean or off centre left, the loop ends at once: it does not wait for the forward lean,
    the last preference, to fall further. A plan of rank 0 that is not the best one, such as a centred fold, ends
    nothing. The clock and the end read the scores valid plans have reached (``_FeasibleArchive.reached``); which
    state of a particle the archive keeps is decided by the human posture cost first, as the motion stage's order of
    a plan's valid rows is (``PlanRow.order``), so a reached plan's particle may be on record in another state.
    """

    # ponytail: calibrated on one blocks trace; revisit if varying-heights traces disagree.
    MIN_LOSS_DELTA = 0.05

    def __init__(self):
        self.last_improve_step = 0
        self._best_min_loss = float("inf")
        self._best_score = float("inf")
        self._score_step = None  # the step of the last valid plan of a lower score; None until one exists
        self.centred = False  # the best plan on record has rank 0

    def update(self, step: int, min_loss: float):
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
        # A constraint projection moves the postures: each warm-up undoes it.
        with torch.no_grad():
            kept = {name: body.particles[name].clone() for name in plan.block_of}
        body()
        for p in body.params:
            p.grad = None
        with torch.no_grad():
            for name, q in kept.items():
                body.particles[name].copy_(q)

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
    q_last = to_room(rollout["confs"][best_idx, -1], rollout["conf_headings"][best_idx, -1]).tolist()

    # Configs are the model's full cspace; RerunRobot maps them onto the URDF.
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
    hand_open, hand_closed = world.model.fingers_open, world.model.fingers_closed
    grippers = {"left": hand_open, "right": hand_open}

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
            grippers[arm] = hand_closed if rollout["gripper_close"][ts] else hand_open
        show(to_room(rollout["confs"][best_idx, ts], rollout["conf_headings"][best_idx, ts]))
        visualizer.log_mat4x4("rollout/ee_pose", rollout["world_from_ee"][best_idx, ts].cpu())
        visualizer.log_spheres("rollout/robot_spheres", rollout["robot_spheres"][best_idx, ts].cpu())
        pose_ts = rollout["ts_to_pose_ts"][ts]
        for obj in world.movables:
            visualizer.log_mat4x4(f"world/{obj.name}", rollout["obj_to_pose"][obj.name][best_idx, pose_ts].cpu())


def run_adam_loop(plan, config: TAMPConfiguration, cost_reducer: CostReducer, constraint_checker: ConstraintChecker,
                  timer: TorchTimer, visualizer: Visualizer, *, deadline=None) -> Tuple[dict, bool]:
    """The particle update and rollout refresh (paper §III-D c): optimize the particles of ``plan``
    (:class:`~cutamp.optimization.loop.plan_optimization.PlanOptimization`), with or without steps. Returns
    ``(opt_metrics, time_exceeded)``: ``opt_metrics`` holds each step's satisfying count, loss and time, the capture's
    time and step under ``cuda_graphs``, and the step the loop stopped early at.

    The plan names the particles Adam moves (``plan.variables``): its postures, placements and commands. It
    refreshes every ``refresh_interval`` steps, its particles are judged only on the step right after a refresh, and it
    refreshes once more after the loop. Its step body projects the postures onto their constraints first
    (``plan.project_constraints``), then runs on ``plan.rollout_fn`` and the plan's cost and transfers the gradients
    (``plan.transfer_gradients``); with ``cuda_graphs`` the body is recorded and replayed, guarded by what
    ``plan.recorded()`` names. The recording holds the whole step but the Adam update and the clamps after it: the
    constraint projection, the forward and backward, and the gradient transfer."""
    particles, world, plan_skeleton = plan.particles, plan.world, plan.arm_skeleton
    get_satisfying_mask = constraint_checker.get_mask

    timer.start("setup_optimizer")
    variables = plan.variables(particles)  # (name, is a posture) per particle Adam moves
    for name, _ in variables:
        particles[name].requires_grad = True
    optimizer = Adam(params=_adam_param_groups([(particles[name], posture) for name, posture in variables],
                                               config.conf_lr), lr=config.lr)

    # Per-posture gradient mask: the arm its action leaves idle does not move.
    grad_masks = idle_arm_masks(plan_skeleton, {name: particles[name] for name, posture in variables if posture},
                                  world.model)

    timer.stop("setup_optimizer")
    opt_metrics = {"num_satisfying": []}

    vis_every = 10  # Adam steps between drawings: drawing takes non-trivial time
    num_steps = config.num_opt_steps

    # Adam: find satisfying particles and descend the soft costs. Step 0 judges the starting values before any update:
    # if the best of them is already a valid plan of rank 0 (and early_stop_patience > 0), the loop stops there with no
    # Adam update (_EarlyStop); otherwise the start's satisfying particles are step 0's count.
    with torch.no_grad():
        init_cost_dict = plan(plan.rollout(particles), particles)

    pbar = tqdm(range(num_steps))
    time_exceeded = False
    early_stop = _EarlyStop()
    archive = _FeasibleArchive(archived(particles), *_quality(init_cost_dict))
    # The body projects the postures, runs on the arm's rollout and transfers the gradients.
    body = _StepBody(
        particles, plan, cost_reducer, get_satisfying_mask,
        params=[p for g in optimizer.param_groups for p in g["params"]], grad_masks=grad_masks,
        # The no-op Visualizer skips the vis block, and with it the block's syncs.
        keep_vis=type(visualizer) is not Visualizer, archive=archive,
        judge=torch.zeros((), dtype=torch.bool, device=world.device),
    )
    step_graph = None
    use_graphs = config.cuda_graphs
    try:
        for step in pbar:
            if deadline is not None and time.monotonic() >= deadline:
                time_exceeded = True
                break
            timer.start("optimization_step")  # a capture's cost lands in its step
            # A plan is judged only right after a refresh; the first ran before the loop.
            judged = step % config.refresh_interval == 0
            body.judge.fill_(judged)
            if use_graphs and step_graph is None:
                step_graph = _capture_step(body)
            if step_graph is not None:
                step_graph.replay()  # never zero_grad after the capture: the graph owns .grad
                packed, vis = step_graph.outputs
            else:
                optimizer.zero_grad()
                packed, vis = body()
            num_satisfying, loss_val, min_cost = packed.tolist()
            num_satisfying = int(num_satisfying)
            opt_metrics["num_satisfying"].append(num_satisfying)

            # Early-stop bookkeeping, on the judged steps only.
            if judged:
                early_stop.update(step, min_cost)
            if judged and early_stop.should_stop(step, config.early_stop_patience, archive):
                ranked = ""
                if early_stop._score_step is not None:
                    ranked = f"; best score {early_stop._best_score:.0f} at step {early_stop._score_step}"
                why = f"no meaningful progress for {config.early_stop_patience} steps"
                if early_stop.centred:
                    why = "the best plan has no unit of side lean or off centre left"
                _log.info(f"Early stop at step {step}: {why}{ranked}")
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
            if (step + 1) % config.refresh_interval == 0:
                plan.refresh(particles)  # the learned dynamics model at the current commands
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

    # The current state was last judged on a local landing model, so every archived state goes back.
    archive.restore(particles)
    # The last refresh: final_rows reads the learned dynamics model's values. No command moves after it, so
    # it measures no slope: the particles' own rows only, without their perturbed copies.
    plan.refresh(particles, slopes=False)
    with torch.no_grad():
        # A constraint projection on the refreshed values: the postures final_rows judges, which its own projection
        # moves again.
        plan.project_constraints(particles)
        if body.keep_vis:
            with timer.time("visualize_rollout"):
                rollout = plan.rollout_fn(particles)
                cost_dict = plan(rollout, particles)
                satisfying_mask = get_satisfying_mask(cost_dict)
                soft = cost_dict["soft"]
                best_idx = (_best_fixed_row({"score": soft["score"], "rank": soft["rank"],
                                             "joint_effort": soft["effort"]}, satisfying_mask)
                            if satisfying_mask.any() else int(cost_reducer(cost_dict).argmin()))
                _show_rollout(visualizer, world, plan_skeleton, rollout, best_idx)
    return opt_metrics, time_exceeded
