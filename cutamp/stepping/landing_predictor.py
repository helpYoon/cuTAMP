"""Differentiable prediction of where the step controller lands both feet, rolled out in its learned dynamics model."""

import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from cutamp.stepping.stance import abs_pose, atan2_wrap


def controller_facts(metadata):
    """The controller facts a bundle's ``metadata`` records, as :class:`LandingPredictor` attributes."""
    context = metadata["context"]
    center, scale, raw = tuple(context["center"]), tuple(context["scale"]), tuple(metadata["nominal_raw"])
    if not len(center) == len(scale) == len(raw):
        raise ValueError(f"A context of {len(center)} centers, {len(scale)} scales and {len(raw)} nominal values")
    action_scale = tuple(float(s) for s in metadata["action_scale"])
    if len(action_scale) != len(metadata["joint_names"]):
        raise ValueError(f"An action scale of {len(action_scale)} numbers for {len(metadata['joint_names'])} joints")
    if not all(math.isfinite(s) and s > 0 for s in action_scale):
        raise ValueError(f"An action scale that is not finite and positive: {list(action_scale)}")
    return {
        "action_scale": action_scale,
        "context_dim": len(center),
        "context_center": center,
        "context_scale": scale,
        "context_slices": {name: slice(*span) for name, span in context["slices"].items()},
        "nominal_raw": raw,
        "clock_range": tuple(metadata["clock_range"]),
        "standing": (metadata["standing"]["height"], metadata["standing"]["pitch"]),
    }


def nominal_landing_dynamics(predictor, batch_size, lag):
    """``batch_size`` rows of the controller's normalized evaluation context with every delay set to ``lag``."""
    raw = torch.tensor(predictor.nominal_raw, dtype=torch.float64)
    raw[predictor.context_slices["delay"]] = lag
    center = torch.tensor(predictor.context_center, dtype=torch.float64)
    scale = torch.tensor(predictor.context_scale, dtype=torch.float64)
    return ((raw - center) / scale).to(torch.float32).to(predictor.device).repeat(batch_size, 1)


@contextmanager
def prediction_precision():
    """Run the enclosed call with FP32 matmuls, restoring the planner's precision afterwards."""
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        # TorchScript's fuser runs only for calls with gradients off.
        with torch.jit.optimized_execution(not torch.is_grad_enabled()):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _check_context(predictor, dynamics):
    """Raise unless ``dynamics`` is ``[batch, predictor.context_dim]``."""
    if dynamics.ndim != 2 or dynamics.shape[1] != predictor.context_dim:
        raise ValueError(f"The controller's dynamics context has {predictor.context_dim} numbers, not "
                         f"{dynamics.shape[-1] if dynamics.ndim else 0} (dynamics of shape {list(dynamics.shape)})")


def _wrap(angle):
    # Only angles past pi are wrapped, so in-range angles stay exact.
    return torch.where(angle.abs() <= math.pi, angle, atan2_wrap(angle))


def landing_errors(achieved, reference):
    """Each foot's xy distance and yaw error from ``reference``, and whether a row's feet are all within tolerance."""
    d = achieved - reference
    xy = torch.linalg.vector_norm(d[..., :2], dim=-1)
    yaw = _wrap(d[..., 2]).abs()
    return xy, yaw, ((xy < 0.020) & (yaw < math.radians(1))).all(dim=-1)


def _sole_trajectory(model, physical):
    """The world sole poses, heights and tilts of every particle's ticks, in one FK call."""
    batch, ticks = physical[0].shape[:2]
    outputs = model.feet(tuple(value.flatten(0, 1) for value in physical))
    return tuple(value.reshape(batch, ticks, *value.shape[1:]) for value in outputs)


class _HoldTickGraph:
    """A CUDA graph of one deployed hold tick that advances each particle until its own deadline."""

    def __init__(self, model, state, dynamics, capacity):
        self.state = tuple(x.clone(memory_format=torch.contiguous_format) for x in state)
        self.dynamics = dynamics.clone(memory_format=torch.contiguous_format)
        self.index = torch.zeros(1, device=dynamics.device, dtype=torch.long)
        self.end = self.index.new_full((len(dynamics),), capacity)
        self.hold = dynamics.new_zeros(len(dynamics), 5)  # the hold command, at the address the captured kernels read
        physical_and_action = (*state[:6], state[6][:, :state[4].shape[1]])
        self.trace = tuple(x.new_empty((capacity, *x.shape)) for x in physical_and_action)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=dynamics.device)
        caller = torch.cuda.current_stream(dynamics.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            for _ in range(3):  # warm-up calls that initialize the kernels, the BLAS workspace and the fuser
                model(self.state, self.hold, self.dynamics)
            self.graph.capture_begin(capture_error_mode="thread_local")
            try:
                advanced = model(self.state, self.hold, self.dynamics)
                active = self.index < self.end
                for src, dst in zip(advanced, self.state):
                    dst.copy_(torch.where(active.view(-1, *([1] * (dst.ndim - 1))), src, dst))
                for dst, src in zip(self.trace, (*self.state[:6], self.state[6][:, :state[4].shape[1]])):
                    dst.index_copy_(0, self.index, src.unsqueeze(0))
                self.index.add_(1)
            finally:
                self.graph.capture_end()
        caller.wait_stream(stream)

    def reset(self, state, dynamics, counts):
        for dst, src in zip(self.state, state):
            dst.copy_(src)
        self.dynamics.copy_(dynamics)
        self.end.copy_(counts)
        self.index.zero_()

    def run(self, state, dynamics, counts, ticks):
        self.reset(state, dynamics, counts)
        for _ in range(ticks):
            self.graph.replay()
        # Clones, so each result outlives the next replay.
        terminal = tuple(x.clone() for x in self.state)
        trace = tuple(x[:ticks].transpose(0, 1).clone(memory_format=torch.contiguous_format) for x in self.trace)
        return terminal, trace[:6], trace[6]


def _hold_trace(predictor, state, dynamics, counts, ticks):
    """The final state, post-tick physical states and actions of holding ``state``, each row frozen after ``counts``."""
    cache = getattr(predictor, "_hold_graphs", None)
    if cache is not None and not torch.is_autocast_enabled() and all(
        x.dtype == torch.float32 and x.device == predictor.device and not x.requires_grad
        and torch.autograd.forward_ad.unpack_dual(x).tangent is None for x in (*state, dynamics)
    ):
        capacity = max(ticks, predictor.clock_range[1] + predictor.hold_ticks)
        shapes = tuple(x.shape for x in (*state, dynamics))
        key = (torch.cuda.current_stream(dynamics.device).cuda_stream, torch.is_inference_mode_enabled(),
               torch._C._get_graph_executor_optimize(), shapes, capacity)  # a fused tick rounds differently
        if key not in cache:
            if len(cache) >= 8:
                cache.pop(next(iter(cache)))
            cache[key] = _HoldTickGraph(predictor.model, state, dynamics, capacity)
        return cache[key].run(state, dynamics, counts, ticks)
    hold = dynamics.new_zeros(len(dynamics), 5)
    frames, actions = [], []
    for i in range(ticks):
        advanced = predictor.model(state, hold, dynamics)
        active = i < counts
        state = tuple(torch.where(active.view(-1, *([1] * (v.ndim - 1))), v, old) for v, old in zip(advanced, state))
        frames.append(state[:6])
        actions.append(state[6][:, :state[4].shape[1]])
    return state, tuple(torch.stack(series, dim=1) for series in zip(*frames)), torch.stack(actions, dim=1)


@dataclass(frozen=True)
class LandingProfile:
    """Phase tolerances, in meters and radians, of the predicted foot trace."""

    deadline_height: float = 0.02
    support_xy: float = 0.01
    support_yaw: float = 0.05
    hold_xy: float = 0.02
    hold_yaw: float = 0.10


@dataclass
class PhaseChecks:
    deadline_height: Tensor
    support_xy: Tensor
    support_yaw: Tensor
    hold_xy: Tensor  # peak drift for each sole from its own deadline pose
    hold_yaw: Tensor
    deadline_ok: Tensor
    support_ok: Tensor
    hold_ok: Tensor


def phase_checks(trace, heights, reference, side, clock, valid, profile):
    """The phase checks of a predicted sole ``trace``: swing height at the deadline, support slip and landed drift."""
    rows = torch.arange(len(clock), device=clock.device)
    deadline = trace[rows, clock - 1]
    height = heights[rows, clock - 1, side]

    ticks = torch.arange(1, trace.shape[1] + 1, device=clock.device)
    during_step = ticks[None] <= clock[:, None]
    during_hold = valid & ~during_step
    planted = 1 - side
    slip = trace[:, :, planted] - reference[:, None, planted]
    support_xy = slip[..., :2].norm(dim=-1).masked_fill(~during_step, 0).amax(1)
    support_yaw = _wrap(slip[..., 2]).abs().masked_fill(~during_step, 0).amax(1)
    drift = trace - deadline[:, None]
    hold_xy = drift[..., :2].norm(dim=-1).masked_fill(~during_hold[:, :, None], 0).amax(1)
    hold_yaw = _wrap(drift[..., 2]).abs().masked_fill(~during_hold[:, :, None], 0).amax(1)
    return PhaseChecks(
        height,
        support_xy,
        support_yaw,
        hold_xy,
        hold_yaw,
        height < profile.deadline_height,
        (support_xy <= profile.support_xy) & (support_yaw <= profile.support_yaw),
        ((hold_xy <= profile.hold_xy) & (hold_yaw <= profile.hold_yaw)).all(-1),
    )


def intended_pair(soles, side, command):
    support = soles[:, 1 - side]
    swing = abs_pose(support, command)
    swing = torch.cat((swing[:, :2], _wrap(swing[:, 2:])), dim=-1)
    return torch.stack((swing, support) if side == 0 else (support, swing), dim=1)


@dataclass
class LandingState:
    """The controller's root, joints, two previous actions, observation history and clock, with its dynamics context."""

    tensors: tuple[Tensor, ...]
    dynamics: Tensor  # normalized bfm_wm context
    history_source: str


@dataclass
class StepPrediction:
    side: str
    reference: Tensor
    achieved: Tensor
    clock: Tensor
    xy_error: Tensor
    yaw_error: Tensor
    terminal: LandingState
    trajectory: tuple[Tensor, ...]  # [B, T, ...] root p, R, v, w and joints q, qd, padded with each row's end state
    sole_trace: Tensor
    sole_height: Tensor
    sole_tilt: Tensor
    actions: Tensor
    valid_ticks: Tensor
    phases: PhaseChecks


@dataclass
class LandingPrediction:
    steps: tuple[StepPrediction, ...]
    terminal: LandingState
    final_xy_error: Tensor
    final_yaw_error: Tensor


class LandingPredictor:
    """The frozen step model of a format-3 bundle and the controller facts it records."""

    def __init__(self, bundle: Path, *, use_cuda_graph=False):
        if torch.cuda.current_device() != 0:
            raise ValueError("A landing bundle requires logical CUDA device 0 (its FK uses traced device constants)")
        metadata = {"landing.json": ""}
        self.model = torch.jit.load(str(bundle), map_location=torch.device("cuda"), _extra_files=metadata).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.metadata = json.loads(metadata["landing.json"])
        if self.metadata["format"] != 3:
            raise ValueError(f"Incompatible landing bundle (format {self.metadata['format']}): {bundle}")
        self.__dict__.update(controller_facts(self.metadata))
        self.device = self.model.home_joints.device
        self.hold_ticks = 75
        self.profile = LandingProfile()
        self._hold_graphs = {} if use_cuda_graph else None

    def standing_pose(self, batch):
        """``batch`` robots' physical state at rest in the home joints at the standing start's height and pitch."""
        height, pitch = self.standing
        q = self.model.home_joints.expand(batch, -1)
        p = q.new_zeros(batch, 3)
        p[:, 2] = height
        c, s = math.cos(pitch), math.sin(pitch)
        R = q.new_tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        v = torch.zeros_like(p)
        return p, R.expand(batch, -1, -1).contiguous(), v, v, q, torch.zeros_like(q)

    @torch.no_grad()
    @prediction_precision()
    def standing_start(self, dynamics: Tensor) -> LandingState:
        """The state after holding :meth:`standing_pose` for 50 ticks."""
        _check_context(self, dynamics)
        dynamics = dynamics.to(device=self.device, dtype=torch.float32)
        tensors, _, _ = self.hold(self.hold_start(self.standing_pose(len(dynamics))), dynamics)
        return LandingState(tensors, dynamics, "synthetic_home_50_hold")

    def hold(self, start, dynamics):
        """:func:`_hold_trace` of ``start`` held for 50 ticks."""
        counts = torch.full((len(dynamics),), 50, dtype=torch.long, device=dynamics.device)
        return _hold_trace(self, start, dynamics, counts, 50)

    def observation(self, R, w, joints, rates, previous):
        """The controller's raw observation of joints, joint rates, body angular velocity, down axis and last action."""
        body_w = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
        latest = previous[:, : joints.shape[-1]]
        return torch.cat((joints - self.model.home_joints, rates, body_w, -R[:, 2, :], latest), -1)

    def hold_start(self, physical):
        """A hold-ready state at ``physical`` whose history repeats its observation and whose actions hold its pose."""
        _, R, _, w, joints, rates = physical
        previous = ((joints - self.model.home_joints) / joints.new_tensor(self.action_scale)).repeat(1, 2)
        history = self.observation(R, w, joints, rates, previous)[:, None].repeat(1, self.metadata["history_ticks"], 1)
        return (*physical, previous, history, joints.new_zeros(len(joints), 8))

    def _step(self, initial, side, command, hold_ticks):
        physical = initial.tensors
        before = self.model.feet(physical[:6])[0]
        if not (physical[-1][:, 2:4] == 0).all():
            raise ValueError("A landing must be issued from an initialized HOLD or a fresh state")
        reference = intended_pair(before, side, command)
        issue = torch.cat((torch.ones_like(command[:, :1]), torch.full_like(command[:, :1], side), command), dim=-1)
        state = self.model(physical, issue, initial.dynamics)
        clock = state[-1][:, 2].detach().to(torch.long) + 1
        if not ((clock >= self.clock_range[0]) & (clock <= self.clock_range[1])).all():
            raise ValueError("The deployed clock did not accept the command")
        end = clock + hold_ticks
        times = torch.arange(1, int(end.max()) + 1, device=end.device)
        valid = times[None, :] <= end[:, None]
        issued = state
        state, following, actions = _hold_trace(self, issued, initial.dynamics, end - 1, len(times) - 1)
        trajectory = tuple(torch.cat((start[:, None], tail), dim=1) for start, tail in zip(issued, following))
        actions = torch.cat((issued[6][:, None, :issued[4].shape[1]], actions), dim=1)
        # World-frame sole readouts, which feed nothing back into the policy.
        sole_trace, sole_height, sole_tilt = _sole_trajectory(self.model, trajectory)
        achieved = sole_trace[:, -1]
        xy, yaw, _ = landing_errors(achieved, reference)
        terminal = LandingState(state, initial.dynamics, initial.history_source)
        return StepPrediction(
            "LR"[side],
            reference,
            achieved,
            clock,
            xy,
            yaw,
            terminal,
            trajectory,
            sole_trace,
            sole_height,
            sole_tilt,
            actions,
            valid,
            phase_checks(sole_trace, sole_height, reference, side, clock, valid, self.profile),
        )

    @prediction_precision()
    def rollout(
        self, initial: LandingState, order: str, commands: Tensor, *, final_hold_ticks: int | None = None
    ) -> LandingPrediction:
        """Issue ``commands`` for the alternating feet ``order`` at their deadlines, then hold ``final_hold_ticks``."""
        if set(order) - set("LR") or any(a == b for a, b in zip(order, order[1:])):
            raise ValueError(f"Unsupported step order {order!r}")
        if final_hold_ticks is None:
            final_hold_ticks = self.hold_ticks
        if type(final_hold_ticks) is not int or final_hold_ticks < 0:
            raise ValueError("Expected a nonnegative integer final HOLD duration in ticks")
        if commands.shape != (len(initial.dynamics), len(order), 3) or not len(commands):
            raise ValueError("Expected nonempty [batch,steps,3] foot commands")
        if commands.dtype != torch.float32 or commands.device != self.device or not torch.isfinite(commands).all():
            raise ValueError("Expected finite float32 commands on the model device")
        _check_context(self, initial.dynamics)
        if len(initial.dynamics) != len(commands) or len(initial.tensors) != 9:
            raise ValueError("Expected the complete state, history, clock and dynamics of every command row")
        state = initial
        intended = achieved = self.model.feet(initial.tensors[:6])[0]
        steps = []
        for j, foot in enumerate(order):
            side = "LR".index(foot)
            intended = intended_pair(intended, side, commands[:, j])
            hold_ticks = final_hold_ticks if j == len(order) - 1 else 0
            step = self._step(state, side, commands[:, j], hold_ticks)
            steps.append(step)
            state = step.terminal
            achieved = step.achieved
        xy, yaw, _ = landing_errors(achieved, intended)
        return LandingPrediction(tuple(steps), state, xy, yaw)
