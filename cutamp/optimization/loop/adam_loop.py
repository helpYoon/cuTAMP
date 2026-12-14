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
    """Per arm posture in ``confs``, a gradient mask keyed by ``id`` that is 0 on the idle arm and 1 elsewhere."""
    masks = {}
    for name, posture in confs.items():
        arm = next((op.operator.metadata.arm for op in plan_skeleton if name in op.values), None)
        if arm in ("left", "right"):
            masks[id(posture)] = torch.ones(posture.shape[-1], device=posture.device, dtype=posture.dtype)
            masks[id(posture)][model.other_arm(arm)] = 0.0
    return masks


def _adam_param_groups(params: List[Tuple[torch.Tensor, bool]], conf_lr: float) -> List[dict]:
    """One Adam parameter group per learning rate, postures at ``conf_lr``, empty groups dropped."""
    non_confs = [p for p, is_conf in params if not is_conf]
    confs = [p for p, is_conf in params if is_conf]
    return [g for g in ({"params": non_confs}, {"params": confs, "lr": conf_lr}) if g["params"]]


def _finite_step(optimizer: Adam, params: List[torch.Tensor]) -> torch.Tensor:
    """Run ``optimizer.step()`` keeping every particle row whose gradient is not finite, and return those rows."""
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
    """The entries of ``particles`` the feasible archive keeps: Adam's variables and their postures' chart headings."""
    moved = [name for name, value in particles.items() if value.requires_grad]
    return {name: particles[name] for name in (*moved, *(chart_key(m) for m in moved if chart_key(m) in particles))}


class _FeasibleArchive:
    """Each particle's best valid state over the Adam steps by its quality keys, and the least score, rank and effort
    any of its valid states reached."""

    def __init__(self, particles, *keys):
        self.keys = [torch.full_like(key, float("inf")) for key in keys]
        self.reached = [key.clone() for key in self.keys[1:]]
        self.state = {name: value.detach().clone() for name, value in particles.items()}

    @staticmethod
    def _before(a, b):
        """``[n]`` bool: whether the keys ``a`` come before ``b``, compared in order."""
        before, tied = torch.zeros_like(a[0], dtype=torch.bool), torch.ones_like(a[0], dtype=torch.bool)
        for x, y in zip(a, b):
            before, tied = before | (tied & (x < y)), tied & (x == y)
        return before

    def best(self) -> list[float]:
        """The score, rank and effort of the best valid state any particle has reached, infinite before any."""
        return torch.stack(_least(self.reached, torch.ones_like(self.keys[0], dtype=torch.bool))[0]).tolist()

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
        """Put every particle with a valid state on record back on it, returning whether any had one."""
        recorded = self.keys[0].isfinite()
        if not recorded.any():
            return False
        for name, saved in self.state.items():
            mask = recorded.view((-1,) + (1,) * (saved.ndim - 1))
            value = particles[name]
            value.copy_(torch.where(mask, saved, value))
        return True


def _quality(cost_dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The keys valid particles are compared by, smaller first: worst human posture cost, score, rank and effort."""
    soft = cost_dict["soft"]
    return soft["human"], soft["score"], soft["rank"], soft["effort"]


def _least(keys, rows):
    """``(values, rows)``: the smallest of ``keys`` over ``rows``, compared in order, and the rows that reach it."""
    values = []
    for key in keys:
        value = key.masked_fill(~rows, float("inf"))
        values.append(value.min())
        rows = rows & (value == values[-1])
    return values, rows


def _best_fixed_row(soft, passing):
    """The index of the passing row with the lowest score, then rank, then joint effort."""
    passing = _least((soft["score"], soft["rank"]), passing)[1]
    return int(soft["effort"].masked_fill(~passing, float("inf")).argmin())


@dataclass
class _StepBody:
    """One Adam step's projection, forward, backward and gradient transfer, run eagerly or captured as a CUDA graph."""
    particles: dict
    #: The PlanOptimization whose projection, rollout, cost and gradient transfer the step runs.
    plan: object
    cost_reducer: CostReducer
    get_mask: Callable[..., torch.Tensor]
    params: List[torch.Tensor]
    grad_masks: Dict[int, torch.Tensor]
    keep_vis: bool
    archive: _FeasibleArchive
    #: Whether the archive judges this step, a 0-dim bool tensor the loop sets before each step.
    judge: torch.Tensor

    def __call__(self) -> Tuple[torch.Tensor, Optional[tuple]]:
        self.plan.project_constraints(self.particles)
        rollout = self.plan.rollout_fn(self.particles)
        cost_dict = self.plan(rollout, self.particles)
        costs = self.cost_reducer(cost_dict)
        satisfying_mask = self.get_mask(cost_dict)
        self.archive.observe(self.particles, satisfying_mask & self.judge, *_quality(cost_dict))
        loss = costs.mean()
        # The lowest cost at the starting weights, a NaN row counted as infinite.
        min_cost = cost_dict["soft"]["cost_at_start_weights"].nan_to_num(nan=float("inf")).min()
        # The satisfying count, loss and min cost in one tensor, for one device-to-host copy.
        packed = torch.stack([satisfying_mask.sum().to(costs.dtype), loss, min_cost]).detach()
        loss.backward()
        for p in self.params:
            if id(p) in self.grad_masks and p.grad is not None:
                p.grad.mul_(self.grad_masks[id(p)])
        self.plan.transfer_gradients(self.particles)
        return packed, ((rollout, cost_dict, costs, satisfying_mask) if self.keep_vis else None)

    def clear_autograd(self) -> None:
        """Drop every param's ``.grad``, before a capture and after the graph's release."""
        for p in self.params:
            p.grad = None


class _EarlyStop:
    """The Adam loop's early stop: at once when the best valid plan has rank 0, else after ``patience`` steps with no
    lower valid score, or no lower loss before any valid plan."""

    # ponytail: calibrated on one trace, revisit if others disagree.
    MIN_LOSS_DELTA = 0.05  # the loss drop that resets the patience clock before any valid plan

    def __init__(self):
        self.last_improve_step = 0
        self._best_min_loss = float("inf")
        self._best_score = float("inf")
        self._score_step = None  # the step the best valid score was last lowered at, None until one exists
        self.centred = False  # whether the best valid plan has rank 0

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
    """Capture ``body`` as a CUDA graph guarded by the particles, their gradients and what the plan records."""
    plan = body.plan
    body.clear_autograd()

    def warmup() -> None:
        # Each warm-up puts back the postures the constraint projection moved.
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
    # The best satisfying particle if any, else the lowest-cost one.
    if num_satisfying > 0:
        best_idx = _best_fixed_row(cost_dict["soft"], satisfying_mask)
    else:
        best_idx = costs.argmin()

    visualizer.set_time_sequence("opt_0", step)
    q_last = to_room(rollout["confs"][best_idx, -1], rollout["conf_headings"][best_idx, -1]).tolist()

    # RerunRobot maps the model's full cspace onto the URDF.
    visualizer.set_joint_positions(q_last)
    for obj in rollout["obj_to_pose"]:
        mat4x4_last = rollout["obj_to_pose"][obj][best_idx, -1]
        visualizer.log_mat4x4(f"world/{obj}", mat4x4_last)

    visualizer.log_cost_dict(cost_dict)
    visualizer.log_scalar("loss", loss_val)


def _show_rollout(visualizer: Visualizer, world, plan_skeleton, rollout, best_idx: int) -> None:
    """Step the viewer through row ``best_idx`` of ``rollout``: postures, grippers, hand poses, spheres and objects."""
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
    """Optimize ``plan``'s particles with Adam and periodic refreshes, returning ``(opt_metrics, time_exceeded)``."""
    particles, world, plan_skeleton = plan.particles, plan.world, plan.arm_skeleton
    get_satisfying_mask = constraint_checker.get_mask

    timer.start("setup_optimizer")
    variables = plan.variables(particles)  # (name, is a posture) per particle Adam moves
    for name, _ in variables:
        particles[name].requires_grad = True
    optimizer = Adam(params=_adam_param_groups([(particles[name], posture) for name, posture in variables],
                                               config.conf_lr), lr=config.lr)

    # Per-posture gradient masks that hold the idle arm still.
    grad_masks = idle_arm_masks(plan_skeleton, {name: particles[name] for name, posture in variables if posture},
                                  world.model)

    timer.stop("setup_optimizer")
    opt_metrics = {"num_satisfying": []}

    vis_every = 10  # Adam steps between drawings
    num_steps = config.num_opt_steps

    # The cost at the starting values.
    with torch.no_grad():
        init_cost_dict = plan(plan.rollout(particles), particles)

    pbar = tqdm(range(num_steps))
    time_exceeded = False
    early_stop = _EarlyStop()
    archive = _FeasibleArchive(archived(particles), *_quality(init_cost_dict))
    body = _StepBody(
        particles, plan, cost_reducer, get_satisfying_mask,
        params=[p for g in optimizer.param_groups for p in g["params"]], grad_masks=grad_masks,
        # The base Visualizer is a no-op, so only a subclass keeps the step's rollout.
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
            timer.start("optimization_step")  # a capture's time counts in its step
            # A step is judged only right after a refresh, the first of which ran before the loop.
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
                # The next skeleton reuses this timer, so close it.
                timer.stop("optimization_step")
                break

            # Drawn before the Adam update, to show the state this step judged.
            if vis is not None and (step % vis_every == 0 or step == num_steps - 1):
                with timer.time("visualize_opt_rollout"):
                    _visualize_step(visualizer, step, vis, num_satisfying, loss_val)

            plan.step(optimizer, body.params, particles)
            # Counts from 1 so the first refresh follows the first batch of updates.
            if (step + 1) % config.refresh_interval == 0:
                plan.refresh(particles)  # runs the learned dynamics model at the current commands
            timer.stop("optimization_step")
            pbar.set_description(
                f"Loss: {loss_val:.3f}, Min: {min_cost:.3f}, "
                f"{num_satisfying}/{config.num_particles} satisfying"
            )
            vis = None  # drops this step's rollout and its autograd graph before the next step
    finally:  # no graph outlives the loop
        if step_graph is not None:
            step_graph.release()
            body.clear_autograd()

    # Put every particle back on its best valid state.
    archive.restore(particles)
    # The last refresh, on the particles' own rows only, since no command moves after it.
    plan.refresh(particles, slopes=False)
    with torch.no_grad():
        plan.project_constraints(particles)
        if body.keep_vis:
            with timer.time("visualize_rollout"):
                rollout = plan.rollout_fn(particles)
                cost_dict = plan(rollout, particles)
                satisfying_mask = get_satisfying_mask(cost_dict)
                best_idx = (_best_fixed_row(cost_dict["soft"], satisfying_mask)
                            if satisfying_mask.any() else int(cost_reducer(cost_dict).argmin()))
                _show_rollout(visualizer, world, plan_skeleton, rollout, best_idx)
    return opt_metrics, time_exceeded
