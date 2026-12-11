"""Differentiable landing prediction in the deployed model's world and joint frames (paper §III-B a): the step-and-hold
commands rolled out through the controller in the learned dynamics model, both feet predicted (Eqs. 4 and 5).

Load a robot's bundle (``model.step.bundle``) produced by builders/step_model/export.py. TorchScript holds
one closed-loop tick. Native autodiff differentiates a rollout on its nominal
issue clocks. All poses below are sole-center (x, y, yaw), in m, m, rad.
"""

import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from cutamp.stepping.stance import abs_pose

#: What a format-2 bundle (the T1's landing-seed3.pt) does not record: the T1 controller's facts at its export, from
#: bfm_wm's robot/t1.py SPEC, src/dr.py XiLayout and src/landing.py LandingCfg. The dynamics context's normalization
#: (center, scale) and slices: floor friction 0.3 to 1.2, encoder offsets +-0.01 rad on 29 joints, the trunk's CoM
#: offset +-0.05 m, five actuator delays of 2 to 8 physics steps; its evaluation values in raw units (friction 1.0, no
#: offsets, the evaluation delay 5); the clock's range in control ticks; the standing start (trunk height m, pitch
#: rad). Format 3 records these itself.
FORMAT_2 = {
    "context": {
        "center": [0.75] + [0.0] * 29 + [0.0] * 3 + [5.0] * 5,
        "scale": [0.45] + [0.01] * 29 + [0.05] * 3 + [3.0] * 5,
        "slices": {"friction": [0, 1], "joint_offset": [1, 30], "com": [30, 33], "delay": [33, 38]},
    },
    "nominal_raw": [1.0] + [0.0] * 29 + [0.0] * 3 + [5.0] * 5,
    "clock_range": [40, 62],
    "standing": {"height": 0.688, "pitch": 0.0},
}


def controller_facts(metadata):
    """The controller's facts a bundle's ``metadata`` records (format 3), or :data:`FORMAT_2`'s for a format-2 bundle,
    as the :class:`LandingPredictor` attributes that hold them: ``context_dim``; ``context_center`` and
    ``context_scale`` (normalized = (raw - center) / scale); ``context_slices`` (name -> slice); ``nominal_raw``
    (bfm_wm's evaluation context, raw units); ``clock_range`` (control ticks); ``standing`` (trunk height m, pitch
    rad); ``action_scale`` (rad per action unit, one per joint of the bundle's ``joint_names``: a joint's target is
    its home angle plus the scale times the action), or None for a bundle whose export did not record it (every
    format-2 bundle)."""
    facts = metadata if metadata["format"] == 3 else FORMAT_2
    context = facts["context"]
    center, scale, raw = tuple(context["center"]), tuple(context["scale"]), tuple(facts["nominal_raw"])
    if not len(center) == len(scale) == len(raw):
        raise ValueError(f"A context of {len(center)} centers, {len(scale)} scales and {len(raw)} nominal values")
    action_scale = metadata.get("action_scale")
    if action_scale is not None:
        action_scale = tuple(float(s) for s in action_scale)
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
        "clock_range": tuple(facts["clock_range"]),
        "standing": (facts["standing"]["height"], facts["standing"]["pitch"]),
    }


def nominal_landing_dynamics(predictor, batch_size, lag):
    """``[batch_size, context_dim]`` float32 on the predictor's device: its controller's evaluation context
    (``nominal_raw``) with every actuator delay set to ``lag`` physics steps, normalized as its learned dynamics model
    reads it. Computed in float64 and rounded once."""
    raw = torch.tensor(predictor.nominal_raw, dtype=torch.float64)
    raw[predictor.context_slices["delay"]] = lag
    center = torch.tensor(predictor.context_center, dtype=torch.float64)
    scale = torch.tensor(predictor.context_scale, dtype=torch.float64)
    return ((raw - center) / scale).to(torch.float32).to(predictor.device).repeat(batch_size, 1)


@contextmanager
def prediction_precision():
    """Use the checkpoint evaluation's FP32 matmuls, restoring the planner's precision afterwards.

    Enclose a complete differentiated call, including autograd, when cuRobo has enabled TF32.
    """
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        # A profiling-mode HOLD can specialize the deployed tick before planning
        # and silently drop its input tangents on a subsequent batch shape, so a
        # call that can differentiate runs the plain ATen path. A call entered
        # with gradients off reads values only and keeps TorchScript's fuser:
        # a tick is 170 GPU kernels instead of 450, equal to rounding.
        # A model's first calls run before its fused programs exist and round
        # differently (1e-7), so a process's first plan can differ from its later
        # ones. Observed: once fused, a model also runs fused when called with
        # gradients on; no planner call differentiates through it.
        with torch.jit.optimized_execution(not torch.is_grad_enabled()):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _check_context(predictor, dynamics):
    """Refuse dynamics that are not ``[batch, predictor.context_dim]``, naming both sizes."""
    if dynamics.ndim != 2 or dynamics.shape[1] != predictor.context_dim:
        raise ValueError(f"The controller's dynamics context has {predictor.context_dim} numbers, not "
                         f"{dynamics.shape[-1] if dynamics.ndim else 0} (dynamics of shape {list(dynamics.shape)})")


def _wrap(angle):
    # Preserve exact small-angle boundary inputs for the strict comparison.
    return torch.where(angle.abs() <= math.pi, angle, torch.atan2(angle.sin(), angle.cos()))


def landing_errors(achieved, reference):
    """Return per-foot radial XY/wrapped yaw errors and the joint tracking pass for each row."""
    d = achieved - reference
    xy = torch.linalg.vector_norm(d[..., :2], dim=-1)
    yaw = _wrap(d[..., 2]).abs()
    return xy, yaw, ((xy < 0.020) & (yaw < math.radians(1))).all(dim=-1)


def _sole_trajectory(model, physical):
    """Read world sole pose, height and tilt for every [particle, tick] state in one FK call."""
    batch, ticks = physical[0].shape[:2]
    outputs = model.feet(tuple(value.flatten(0, 1) for value in physical))
    return tuple(value.reshape(batch, ticks, *value.shape[1:]) for value in outputs)


class _HoldTickGraph:
    """Replay a single deployed tick, advancing each particle until its own deadline."""

    def __init__(self, model, state, dynamics, capacity):
        self.state = tuple(x.clone(memory_format=torch.contiguous_format) for x in state)
        self.dynamics = dynamics.clone(memory_format=torch.contiguous_format)
        self.index = torch.zeros(1, device=dynamics.device, dtype=torch.long)
        self.end = self.index.new_full((len(dynamics),), capacity)
        self.hold = dynamics.new_zeros(len(dynamics), 5)  # captured kernels retain this device address
        physical_and_action = (*state[:6], state[6][:, :state[4].shape[1]])
        self.trace = tuple(x.new_empty((capacity, *x.shape)) for x in physical_and_action)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=dynamics.device)
        caller = torch.cuda.current_stream(dynamics.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            for _ in range(3):  # initialize kernels and the stream's BLAS workspace; the fuser compiles by the third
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
        # Each result outlives the next replay, including the single-particle case.
        terminal = tuple(x.clone() for x in self.state)
        trace = tuple(x[:ticks].transpose(0, 1).clone(memory_format=torch.contiguous_format) for x in self.trace)
        return terminal, trace[:6], trace[6]


def _hold_trace(predictor, state, dynamics, counts, ticks):
    """Return post-tick physical states and actions, preserving rows past their last valid tick."""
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
    """Phase tolerances in meters and radians for the model-predicted foot trace."""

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
    """The issued STEP produces frames 1..clock, then HOLD ends at the last valid frame."""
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
    """Root p,R,v,w, joints q,qd, 2-action queue, raw observation history, policy clock/anchors."""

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
    tracking_ok: Tensor
    terminal: LandingState
    # Batches can finish on different ticks. Padding holds the handoff state.
    trajectory: tuple[Tensor, ...]  # root p,R,v,w, joints q,qd; [B,T,...]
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
    tracking_ok: Tensor  # precision only, full manipulation/motion feasibility is assessed by the caller


class LandingPredictor:
    """A robot's frozen step model (formats 2 and 3). The controller's facts are read from the bundle
    (:func:`controller_facts`): ``context_dim``, ``context_center``, ``context_scale``, ``context_slices``,
    ``nominal_raw``, ``clock_range``, ``standing``, ``action_scale``."""

    def __init__(self, bundle: Path, device="cuda", *, use_cuda_graph=False):
        device = torch.device(device)
        if device.type != "cuda" or (device.index if device.index is not None else torch.cuda.current_device()) != 0:
            raise ValueError("A landing bundle requires logical CUDA device 0 (its FK uses traced device constants)")
        metadata = {"landing.json": ""}
        self.model = torch.jit.load(str(bundle), map_location=device, _extra_files=metadata).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.metadata = json.loads(metadata["landing.json"])
        #: The model takes a command on a fresh state (zero clock, never ticked), with no settling first: its
        #: controller was trained to be commanded on the first tick after another mode held the posture.
        self.first_tick_command = bool(self.metadata.get("first_tick_command", False))
        if self.metadata["format"] not in (2, 3):
            raise ValueError(f"Incompatible landing bundle (format {self.metadata['format']}): {bundle}")
        self.__dict__.update(controller_facts(self.metadata))
        self.device = self.model.home_joints.device
        self.hold_ticks = 75
        self.profile = LandingProfile()
        self._hold_graphs = {} if use_cuda_graph else None

    def standing_pose(self, batch):
        """``batch`` robots' physical state (p, R, v, w, joints, rates) at the controller's standing start, before its
        hold: the home joints at rest, the trunk at the start's height, pitched by its pitch (R = Ry(pitch))."""
        height, pitch = self.standing
        q = self.model.home_joints.expand(batch, -1)
        p = q.new_zeros(batch, 3)
        p[:, 2] = height
        R = torch.eye(3, device=q.device)
        if pitch:
            c, s = math.cos(pitch), math.sin(pitch)
            R = q.new_tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        v = torch.zeros_like(p)
        return p, R.expand(batch, -1, -1).contiguous(), v, v, q, torch.zeros_like(q)

    @torch.no_grad()
    @prediction_precision()
    def standing_start(self, dynamics: Tensor) -> LandingState:
        """Explicit synthetic home fixture: :meth:`standing_pose` held for 50 ticks. Scene or post-retract starts must
        supply their own state."""
        _check_context(self, dynamics)
        dynamics = dynamics.to(device=self.device, dtype=torch.float32)
        batch = len(dynamics)
        counts = torch.full((batch,), 50, dtype=torch.long, device=self.device)
        tensors, _, _ = _hold_trace(self, self.hold_start(self.standing_pose(batch)), dynamics, counts, 50)
        return LandingState(tensors, dynamics, "synthetic_home_50_hold")

    def observation(self, R, w, joints, rates, previous):
        """The controller's raw observation row: joints from home, joint rates, the body-frame angular velocity, the
        body-frame down axis and the newest previous action."""
        body_w = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
        latest = previous[:, : joints.shape[-1]]
        return torch.cat((joints - self.model.home_joints, rates, body_w, -R[:, 2, :], latest), -1)

    def hold_start(self, physical):
        """A HOLD-ready state at ``physical`` (p, R, v, w, joints, rates): its observation as the whole history, a
        zero clock, and as both previous actions the action whose joint targets are the posture itself, ``(joints -
        home) / action_scale``. A robot that reaches a hold was just commanded near its posture; its true last
        commands are not known here, and this is the estimate of them that needs the posture alone (the formula of
        bfm_wm's ``--reset_aprev_ref``, src/env.py, which the step controllers' own training did not use: their
        resets left zeros). A bundle that records no action scale gives zero previous actions ("the last targets were
        the home joints"): the same at the home joints, where the standing start is, and wrong for a hold that starts
        anywhere else."""
        _, R, _, w, joints, rates = physical
        if self.action_scale is None:
            previous = joints.new_zeros(len(joints), 2 * joints.shape[-1])
        else:
            previous = ((joints - self.model.home_joints) / joints.new_tensor(self.action_scale)).repeat(1, 2)
        history = self.observation(R, w, joints, rates, previous)[:, None].repeat(1, self.metadata["history_ticks"], 1)
        return (*physical, previous, history, joints.new_zeros(len(joints), 8))

    def _step(self, initial, side, command, hold_ticks):
        physical = initial.tensors
        before = self.model.feet(physical[:6])[0]
        clock = physical[-1]
        ready = (clock[:, 0] > 0.5) | bool(self.first_tick_command)  # a fresh state too, for a model trained for it
        if not (ready & (clock[:, 2:4] == 0).all(-1)).all():
            raise ValueError("A landing must be issued from an initialized HOLD"
                             + (" or a fresh state" if self.first_tick_command else ""))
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
        # These world-frame measurements are readouts. The policy's observation
        # feedback and command latch were already advanced inside each model tick.
        sole_trace, sole_height, sole_tilt = _sole_trajectory(self.model, trajectory)
        achieved = sole_trace[:, -1]
        xy, yaw, tracks = landing_errors(achieved, reference)
        terminal = LandingState(state, initial.dynamics, initial.history_source)
        return StepPrediction(
            "LR"[side],
            reference,
            achieved,
            clock,
            xy,
            yaw,
            tracks,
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
        """Issue consecutive steps at their deadlines, then HOLD after the final step. ``order`` names the feet that
        step, in turns (``""``, ``L``, ``RL``, ``LRL`` ...): no foot twice in a row.

        A single-command replay can supply the recorded HOLD duration to reproduce its handoff.

        Use normal ATen autograd for the deployed tick. Torch 2.9's profiling
        executor can specialize the recurrent backward incorrectly when a fresh
        module's first invocation consumes an externally supplied state and a
        differentiable command. Its forward values then still match deployment.
        """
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
        accurate = torch.ones(len(commands), dtype=torch.bool, device=commands.device)
        steps = []
        for j, foot in enumerate(order):
            side = "LR".index(foot)
            intended = intended_pair(intended, side, commands[:, j])
            hold_ticks = final_hold_ticks if j == len(order) - 1 else 0
            step = self._step(state, side, commands[:, j], hold_ticks)
            steps.append(step)
            state = step.terminal
            achieved = step.achieved
            accurate = accurate & step.tracking_ok
        xy, yaw, final_ok = landing_errors(achieved, intended)
        return LandingPrediction(tuple(steps), state, xy, yaw, accurate & final_ok)
