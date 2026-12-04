"""A plan inside the Adam loop: its starting values, its refresh on the world model
and controller, the route that runs it through the loop, and the helpers the stepped route shares with the motion
stage."""

from collections.abc import Iterable
from dataclasses import replace
from functools import partial
from time import monotonic

import torch

from cutamp.optimization.ik import held
from cutamp.optimization.objective.balance import physical_support_centroid
from cutamp.optimization.objective.cost_function import CostFunction
from cutamp.optimization.objective.judging import IKTol
from cutamp.optimization.ik.projection import GN_ITERS, gn_project_staged
from cutamp.stepping.landing_predictor import LandingState, nominal_landing_dynamics, prediction_precision
from cutamp.optimization.loop.adam_loop import _finite_step, run_adam_loop
from cutamp.optimization.ik.projection import GN_START_ITERS, GN_START_STAGES
from cutamp.sampling.plan import sample_plan
from cutamp.utils.plan_structure import action_groups, command_names, foot_orders, walk_targets
from cutamp.optimization.loop.rollout import Rollout, RolloutFunction, movable_spheres_fn
from cutamp.utils.placement import project_supported_placement
from cutamp.stepping.stance import UNIT_M, UNIT_RAD, planar, rel_pose, stance_joint_limits
from cutamp.stepping.step_bound import planner_step_bound, travel
from cutamp.stepping.step_set import rho
from cutamp.optimization.objective.step_costs import (
    GROWTH,
    WEIGHT_CAP,
    RequirementWeights,
    forward_lean,
    joint_effort,
    lines,
    plan_rank,
    plan_score,
    side_lean,
)
from cutamp.optimization.loop.plan_result import PlanResult, final_rows
from cutamp.optimization.loop.step_refresh import StandIn, _each, command_rows, refresh_gap
from cutamp.sampling.steps import NoStartingPath
from cutamp.stepping.step_validation import StepStateAdapter, validate_step_geometry
from cutamp.domain.constraints import NoLeanBack, StepCommand, StepTests
from cutamp.optimization.ik.projection import GN_LEAN_BACK
from cutamp.utils.common import check_deadline


def _batch(value, stop, tail, like):
    x = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if x.shape[1:] != tail or (len(x) != 1 and len(x) < stop):
        raise ValueError(f"Expected particle rows of shape {tail}; got {tuple(x.shape)}")
    return x.expand(stop, *tail) if len(x) == 1 else x[:stop]


def targets_of_values(groups, world, pools, values, *, project=True, poses=None):
    """``(objects, wrists, held_before)`` of a plan's present ``values`` (:func:`cutamp.utils.plan_structure
    .walk_targets`): each pick's grasp is its pool's at the candidate's index, each place's placement is the value
    put on its support (``project`` False: as it is)."""
    grasps = {}

    def grasp_of(op):
        grasp = op.arg("grasp")
        if op.operator.metadata.action_type == "pick":
            grasps[grasp] = pools[grasp].grasps[values[grasp + "_idx"]]
        return grasps[grasp]

    def placement_of(op, g):
        pose = values[op.arg("placement")]
        if not project:
            return pose
        return project_supported_placement(pose, world.get_collision_spheres(op.arg("obj")),
                                           world.get_aabb(op.arg("surface")))

    return walk_targets(groups, world, len(values["left_q0"]), grasp_of, placement_of, poses)


def landing_constraint_rows(predictor, incoming, order, u, pred, model):
    """Command domain, phase, per-landing and composed-stance checks on this actual issue state of ``model``'s robot,
    each its excess over its threshold per unit (``UNIT_M`` for a length, ``UNIT_RAD`` for an angle), so met where at
    most zero."""
    before = incoming
    rows = {}
    hard = torch.ones(len(u), dtype=torch.bool, device=u.device)
    if order:
        bounds = planner_step_bound(model, u.device, u.dtype)
        (lo, hi), r = model.step.travel, rho(model)
    for j, side in enumerate(order):
        prefix = f"step{j + 1}_"
        c = u[:, j]
        s = "LR".index(side)
        foot = torch.full((len(c),), s == 0, device=c.device)
        start = rel_pose(before[:, 1 - s], before[:, s])
        t = travel(start, c, r)
        rows[prefix + "min_travel"] = (lo - t) / UNIT_M
        rows[prefix + "max_travel"] = (t - hi) / UNIT_M
        rows[prefix + "command_bound"] = bounds.g(c, foot) / UNIT_M
        step = pred.steps[j]
        pair = step.achieved
        ph = step.phases
        profile = predictor.profile
        for key, unit in (
            ("deadline_height", UNIT_M),
            ("support_xy", UNIT_M),
            ("support_yaw", UNIT_RAD),
            ("hold_xy", UNIT_M),
            ("hold_yaw", UNIT_RAD),
        ):
            rows[prefix + key] = (getattr(ph, key) - getattr(profile, key)) / unit
        rows[prefix + "terminal_sole_height"] = (step.sole_height[:, -1].abs() - 0.02) / UNIT_M
        rows[prefix + "terminal_sole_tilt"] = (step.sole_tilt[:, -1] - 0.10) / UNIT_RAD
        hard = hard & ph.deadline_ok & ph.hold_ok & ph.support_ok
        actual = rel_pose(pair[:, 1 - s], pair[:, s])
        rows[prefix + "achieved_bound"] = bounds.g(actual, foot) / UNIT_M
        before = pair
    return rows, hard


def _gap_final(standin, j, before, u):
    """Gap ``j`` of ``standin`` placed on the pair ``before`` it starts from: its final pair, as
    :meth:`StandIn.stances` gives it."""
    gap = slice(j, j + 1)
    one = StandIn(standin.orders[gap], standin.relative[gap], standin.slope[gap], standin.at[gap])
    return one.stances(before, [u])[1][0]


def _check_line(line, u):
    """``[n, K]``: a gap's checks on their straight line at its commands ``u`` ``[n, s, 3]``."""
    return line["value"] + torch.einsum("nkc,nc->nk", line["slope"], (u - line["at"]).reshape(len(u), -1))


CLEARANCE = 1e-6  # m and rad: the depth :func:`validate_step_geometry`'s verdict accepts


def _clearances(check, n, blocks, device):
    """A gap's geometry verdict and clearances over its refresh's rows: ``blocks`` blocks of ``n``, the particles' own
    rows, then one block per nudged command number. ``check(rows)`` is :func:`validate_step_geometry` on the rows
    ``rows`` of that rollout. The own rows are always checked; a particle's copies only where its own row has a
    clearance above ``CLEARANCE``, else they take its own row's values, so its clearances get no slope. Returns ``(valid [n], penetration {name: [blocks * n]})``."""
    own = check(torch.arange(n, device=device))
    penetration = {name: value.repeat(blocks) for name, value in own["penetration"].items()}
    violating = (torch.stack(tuple(own["penetration"].values()), 1) > CLEARANCE).any(1).nonzero().flatten()
    if len(violating) and blocks > 1:
        rows = (torch.arange(1, blocks, device=device)[:, None] * n + violating).flatten()
        for name, value in check(rows)["penetration"].items():
            penetration[name][rows] = value
    return own["valid"], penetration


def _finite_rows(state):
    """``[B]`` bool: the rows of a physical state (p, R, v, w, q, qd) whose every value is finite."""
    return torch.stack([t.reshape(len(t), -1).isfinite().all(-1) for t in state]).all(0)


def _zero_unless(finite, state):
    """``state`` with the rows not ``finite`` set to zero, so a diverged row cannot make a batched solve raise."""
    return tuple(torch.where(finite.reshape(-1, *[1] * (t.ndim - 1)), t, 0) for t in state)


def _write(particles, key, value):
    """A new key takes a copy of ``value``; an existing one is written in place, so the loop's tensor stays the same
    object."""
    if key not in particles:
        particles[key] = value.clone()
    else:
        particles[key].copy_(value)


def _keep_finite(value, new):
    """``value`` ``[n, ...]`` overwritten in place by ``new``, except the rows where ``new`` is not finite."""
    finite = new.reshape(len(new), -1).isfinite().all(1)
    value.copy_(torch.where(finite.view(-1, *[1] * (value.ndim - 1)), new, value))


class PlanOptimization:
    """A plan inside the Adam loop; a plan without steps has no commands and stands on its start.

    A particle's commands, ``[n, s, 3]`` per gap with steps, are Adam variables that start on a surviving path of the
    plan's stance sets, the legal landings the plan search found, rebuilt by the sampler from the standing soles
    (:func:`cutamp.sampling.plan.reaching_set`). Each particle takes the first path from its turn that passes its own
    test from its own feet: legal, reaching each target and keeping the feet off objects
    (:func:`cutamp.sampling.steps.draw_step_paths`); when none passes, the path at its turn, which from the standing
    soles reaches the targets the map answered for. A particle's pick, place and retract postures are Adam variables
    that start from the posture the robot stands in on the stance the first refresh gives, projected onto its hand
    target, and are held on their hand target and stance: each evaluation puts them back first (:meth:`rollout`; in
    the loop, :meth:`put_back` and then the recorded step on :attr:`rollout_fn`), their slope along that hold reaches
    the commands and the placements (:meth:`hand_on`), and each Adam step ends with the postures inside their joint
    limits and the placements on their support (:meth:`step`). A refresh runs the world model and controller on every
    particle's commands, gap by gap, writes the landing postures (never optimized), sets the stand-in and the step's
    checks' straight lines the costs read until the next refresh, takes each pick and place posture through the
    planner's IK projection on its new stance (:meth:`project`) and puts the pick, place and retract postures back on
    the pairs they stand on. The starting pass is the first refresh and the same projection, with more iterations
    (``GN_START_ITERS``).

    A robot whose model cannot step (``world.model.can_step`` False) has no stepping model: its plan has no steps, no
    adapter and no dynamics context, and runs what a plan without steps runs.
    """

    def __init__(self, proposal, world, config, predictor, inputs, checker, *, reducer):
        """The plan's structure, read from the skeleton. It holds no values until :meth:`start`. A skeleton with a step
        on a robot that cannot step is refused (``ValueError``)."""
        self._began = monotonic()
        self.world, self.config, self.predictor, self.pools = world, config, predictor, None
        self.skeleton = list(proposal.skeleton)
        self.arm_skeleton = [op for op in self.skeleton if op.operator.metadata.action_type != "step"]
        self.groups = action_groups(self.skeleton)
        if not world.model.can_step and any(steps for steps, _ in self.groups):
            raise ValueError(f"the {world.model.name} model cannot step")
        self.orders, self.command_names = foot_orders(proposal.orders), command_names(self.groups)
        self.landing_confs = frozenset(step.arg("q_land") for steps, _ in self.groups for step in steps)
        self.rollout_fn = RolloutFunction(self.arm_skeleton, world)
        # Per pick or place, the scene's objects where that conf has them, for its IK projection (:meth:`project`).
        self._objects_at = [movable_spheres_fn(world, self.arm_skeleton, self.arm_skeleton.index(op))
                            for _, op in self.groups]
        self.adapter = StepStateAdapter(predictor, world.model) if world.model.can_step else None
        empty = [None] * len(self.groups)
        self.standin = StandIn(self.orders, list(empty), list(empty), list(empty))
        self.last, self.start_postures = {}, {}
        self.weights = RequirementWeights(reducer, checker)
        # Per gap with steps, its checks' straight lines in its commands and their weights.
        self.checks = {}
        self.stats = {"refresh_s": [], "standin_error_m": [], "command_move_m": [], "correction_capped": [],
                      "check_line_error": []}
        # Each held posture's J from its last put-back, and the rows the correction capped since the last refresh.
        self.held_jac, self.capped = {}, torch.zeros((), dtype=torch.long, device=world.device)
        # Each pick, place and retract posture's gap; the posture each gap starts from: the plan's start for the first,
        # else the retract after the gap before it (without one, the posture the robot stood in at that pick or place).
        self.gap_of, retract_of, gap = {}, {}, -1
        for op in self.arm_skeleton:
            kind = op.operator.metadata.action_type
            if kind in ("pick", "place"):
                gap += 1
                self.gap_of[op.arg("q")] = gap
            elif kind == "retract":
                self.gap_of[op.arg("q_retract")] = gap
                retract_of[gap] = op.arg("q_retract")
        self._start_of = ["left_q0"]
        for j, (steps, _) in enumerate(self.groups[:-1]):
            self._start_of.append(retract_of.get(j, steps[-1].arg("q_land") if steps else self._start_of[j]))

        self.cost_function = CostFunction(self.arm_skeleton, world)
        self._retract_of, self._inputs = retract_of, inputs
        self._first, self.incoming, self.particles, self.tests_ok = None, None, None, None

    def settle(self, values, objects, held, *, deadline=None):
        """``[n, 2, 3]``: the feet the first step starts from, for the sampler's draw of the step commands. The first
        group's hold starts from the plan's fixed start, so it is run once, here, when the first group has steps;
        without them the feet are where the robot stands. A robot that cannot step has no dynamics context
        (``_dynamics`` None)."""
        world, n, like = self.world, self.config.num_particles, self.world.q_init
        d, observed = None, None
        if world.model.can_step:
            lag = self.config.step_lag if self.config.step_lag is not None else world.model.step.lag
            d = nominal_landing_dynamics(self.predictor, n, lag)
            if self._inputs.initial_state is not None:
                full = self._inputs.initial_state
                ts = tuple(_batch(x, n, tuple(x.shape[1:]), like) for x in full.tensors)
                observed = LandingState(ts, _batch(full.dynamics, n, (self.predictor.context_dim,), like),
                                        full.history_source)
                d = observed.dynamics
        self._dynamics = d
        check_deadline(deadline, "step refinement exceeded the planner deadline")
        self._first = None
        self.incoming = planar(world.stance_soles).expand(n, -1, -1).clone()
        if self.groups[0][0]:
            rest = values["left_q0"]
            qd = self.adapter.planner(observed.tensors[:6])[1] if observed is not None else torch.zeros_like(rest)
            self._first = self.adapter.initialize(rest, d, qd, observed=observed, world=world, object_poses=objects,
                                                  held=held)
            self.incoming = self.predictor.model.feet(self._first.state.tensors[:6])[0]
        return self.incoming

    def start(self, sampled, *, deadline=None):
        """Take the sampled values (:class:`cutamp.sampling.plan.SampledPlan`) as the plan's particles and run the
        starting pass: the first refresh, each pick, place and retract posture set to the posture the robot stands
        in on the stance it gives, and the projection that takes each hand to its target."""
        particles, objects, held_before = sampled.values, sampled.objects, sampled.held_before
        self.pools = sampled.pools
        n, like = self.config.num_particles, self.world.q_init
        if sampled.draw is not None:
            self.stats["draw"] = sampled.draw
        ok, head, before = torch.ones(n, dtype=torch.bool, device=like.device), None, self.incoming
        for j, (steps, op) in enumerate(self.groups):
            check_deadline(deadline, "step refinement exceeded the planner deadline")
            seed = particles[self._start_of[j]]  # the posture the robot stands in here: the start, or its landing
            if steps:
                passed, before, head, _ = self._run_gap(j, particles, head, before, objects[j], held_before[j])
                ok &= passed
                seed = particles[steps[-1].arg("q_land")]
            self._start_postures(j, particles, before, held_before[j], seed)
        self.tests_ok = ok
        # The start is projected as every refresh is, with the iterations that take a standing posture's hand to
        # its target (GN_START_ITERS, in GN_START_STAGES stages), every posture together (nothing is recorded yet);
        # the loop starts from the projected postures, retracts included (the projection's put-back moves them too).
        self.project(particles, range(len(self.groups)), GN_START_ITERS, GN_START_STAGES)
        self.start_postures = {name: particles[name].clone() for name in self.gap_of}
        self.particles = particles
        self.stats["standin_error_m"].append(None)  # no stand-in before the first refresh
        self.stats["command_move_m"].append(None)
        self.stats["refresh_s"].append(monotonic() - self._began)

    def _start_postures(self, j, particles, before, held_before, seed):
        """Gap ``j``'s pick or place posture and its retract before the starting projection: the posture the robot
        stands in there (``seed``), inside the joint limits of the pair ``before`` ``[n, 2, 3]`` it stands on, with
        the other arm at home, or where it holds an object in the posture the gap starts from (``held_before``). The
        starting projection (:meth:`project`) then takes the pick's or place's hand to its target. The retract's
        soles are put back on the pair here, as the next gap's hold starts from it."""
        world, op = self.world, self.groups[j][1]
        arm, name, retract = op.operator.metadata.arm, op.arg("q"), self._retract_of.get(j)
        opposite = "right" if arm == "left" else "left"
        other = getattr(world.model, opposite + "_arm")
        q = seed.clone()
        if opposite in held_before:
            q[:, other] = particles[self._start_of[j]][:, other]
        else:
            q[:, other] = seed.new_tensor(world.model.home[other])
        lower, upper = stance_joint_limits(before.to(q), *world.joint_limits.to(q), model=world.model)
        q = q.clamp(lower, upper)
        _write(particles, name, q)
        if retract is not None:
            _write(particles, retract, held.put_back(world, q, before)[0])

    def _run_gap(self, j, particles, head, before, objects, held, slopes=True):
        """Gap ``j``'s hold, its rollout and slope at the current commands, the stand-in set, its landing postures and
        ``sole_to`` written, ``last[j]`` kept and its checks read (:meth:`_set_checks`): the landing's on every row of
        the rollout, the clearances as :func:`_clearances` reads them.
        ``head`` ``[n, 2]`` (None: zero) are the head angles the earlier rollout ended with; ``before`` ``[n, 2, 3]``
        is the stand-in's pair the gap starts on. Returns its tests' pass ``[n]`` (the particles' own rows), the pair
        after it, the head angles its rollout ends with and :meth:`_set_checks`'s misses."""
        steps, order = self.groups[j][0], self.orders[j]
        if j == 0:
            start = self._first
        else:
            self.adapter.head = head
            start = self.adapter.initialize(particles[self._start_of[j]].detach(), self._dynamics, world=self.world,
                                            object_poses=objects, held=held)
        u = particles[self.command_names[j]]
        n = len(u)
        anchor = before[:, 1 - "LR".index(order[0])]
        refreshed = refresh_gap(self.predictor, start.state, order, u, anchor, self.standin.slope[j], nudges=slopes)
        self.standin.set(j, refreshed)
        prediction, copies = refreshed.prediction, refreshed.copies
        blocks = len(refreshed.copy_commands) // n

        def per_copy(x):
            return x.repeat(blocks, *[1] * (x.ndim - 1))

        # A diverged row (a state not finite anywhere in its rollout) is garbage and fails the tests. It is zeroed where
        # the planner's batched solve reads it, so the solve still answers for the other rows.
        finite = torch.stack([_finite_rows(s.trajectory) & _finite_rows(s.terminal.tensors[:6])
                              for s in copies.steps]).all(0)
        own = finite[:n]
        checked = replace(copies, steps=tuple(replace(s, trajectory=_zero_unless(finite, s.trajectory))
                                              for s in copies.steps))
        for k, step in enumerate(steps):
            landed = prediction.steps[k]
            q_land = self.adapter.planner(_zero_unless(own, landed.terminal.tensors[:6]))[0]
            _write(particles, step.arg("q_land"), q_land)
            _write(particles, step.arg("sole_to"), landed.achieved[:, "LR".index(order[k])])
        self.last[j] = (start.state, refreshed.commands, prediction, start.preparation)
        feet = self.predictor.model.feet(start.state.tensors[:6])[0]
        rows, hard = landing_constraint_rows(self.predictor, per_copy(feet), order, refreshed.copy_commands, copies,
                                             self.world.model)

        def check(chosen):
            # The geometry of those rows of the rollout, each in its own particle's scene. per_copy first: it lays a
            # pose out row by row, as this check received every pose before, where a held pose (an inverse) comes
            # column by column and a product's last bit follows that layout.
            return validate_step_geometry(
                self.world, self.adapter, _each(checked, lambda x: x[chosen]),
                object_poses={name: per_copy(pose)[chosen] for name, pose in objects.items()},
                held={arm: (name, per_copy(pose)[chosen]) for arm, (name, pose) in held.items()},
            )

        valid, penetration = _clearances(check, n, blocks, u.device)
        passed = start.compatible & hard[:n] & (torch.cat([v[:n].reshape(n, -1) for v in rows.values()], 1) <= 0).all(1)
        passed &= valid
        miss = self._set_checks(j, rows, penetration, refreshed, finite)
        after = _gap_final(self.standin, j, before, u)
        head = prediction.terminal.tensors[4][:, self.adapter.columns]
        return passed & own, after, torch.where(own[:, None], head, 0), miss  # a diverged row hands on a zero head

    def _set_checks(self, j, rows, penetration, refreshed, finite):
        """``checks[j]`` from gap ``j``'s rows on every row of its refresh ``refreshed``: the
        :func:`landing_constraint_rows` ``rows`` other than the step's range, each the worst of its columns, then the
        clearances ``penetration`` (:func:`_clearances`), each counted from ``CLEARANCE`` and per unit;
        :func:`lines` gives their value and slope, ``finite`` ``[(1 + 3 s) n]`` the rows that did not
        diverge. The weights start at 1 and double, up to ``WEIGHT_CAP``, where a check is above zero at a later
        refresh. Returns how far the last refresh's lines missed the values read now, in units, over the checks either
        puts above zero on the particles whose own row did not diverge (None: no earlier line)."""
        names, columns = [], []
        for key, value in rows.items():
            if not key.endswith(("min_travel", "max_travel", "command_bound", "achieved_bound")):
                names.append(key)
                columns.append(value.reshape(len(value), -1).amax(1))
        for key, value in penetration.items():
            names.append("geometry_" + key)
            columns.append((value - CLEARANCE) / (UNIT_RAD if key.endswith("_rad") else UNIT_M))
        n, stacked = len(refreshed.commands), torch.stack(columns, 1)
        old, miss = self.checks.get(j), None
        same = old is not None and old["names"] == names
        if len(stacked) == n:  # a refresh without the nudged copies: the values, the slopes as they were
            value = stacked.nan_to_num(0.0, posinf=0.0, neginf=0.0)
            slope = old["slope"] if same else value.new_zeros(*value.shape, refreshed.commands[0].numel())
        else:
            value, slope = lines(stacked, n, refreshed.ticks_changed, finite)
        if same:
            guess = _check_line(old, refreshed.commands)
            miss = (guess - value)[((guess > 0) | (value > 0)) & finite[:n, None]].abs()
            weight = torch.where(value > 0, old["weight"] * GROWTH, old["weight"]).clamp_max(WEIGHT_CAP)
            for key, new in (("value", value), ("slope", slope), ("at", refreshed.commands), ("weight", weight)):
                old[key].copy_(new)  # in place: a recorded Adam step reads the lines at their addresses
        else:
            self.checks[j] = {"names": names, "value": value, "slope": slope, "at": refreshed.commands.clone(),
                              "weight": torch.ones_like(value)}
        return miss

    def refresh(self, particles: dict, slopes: bool = True) -> None:
        """One refresh at the particles' current commands, postures, placements and
        grasps, values only, gap by gap in order: its hold and rollout if it has steps, then its pick or place and
        retract postures put back (:meth:`put_back`) on the pair it stands on, so the next gap's hold starts from the
        retract put back. ``q_land``, ``sole_to`` and the postures are written in place; ``standin``, ``last``,
        ``checks``, ``tests_ok`` and ``stats`` follow, ``stats["correction_capped"]`` with the rows the correction
        capped since the last refresh and ``stats["check_line_error"]`` with the median miss of the checks' last lines
        over every gap (:meth:`_set_checks`; None where there is none). Each gap's pick or place posture goes through
        the IK projection on its new stance (:meth:`project`, 2026-11-25). Without ``slopes`` every gap is run on the
        particles' own rows only, the stand-in's and the checks' slopes stay as they were and the postures are put
        back without the projection: for the loop's last refresh, after which no command moves and nothing is judged
        again, so no slope is read and each posture stays the one that was judged (2026-11-24)."""
        began = monotonic()
        n = len(particles["left_q0"])
        with torch.no_grad(), prediction_precision():
            commands = self._commands(particles)
            read, _ = self.standin.stances(self.incoming, commands)  # what the costs read until now
            moves = [(u - self.standin.at[j])[..., :2].norm(dim=-1).amax()
                     for j, u in enumerate(commands) if u is not None]
            moved = torch.stack(moves).amax() if moves else None  # None: a plan without steps
            objects, _, held_before = targets_of_values(self.groups, self.world, self.pools, particles)
            ok, head, before = torch.ones(n, dtype=torch.bool, device=self.incoming.device), None, self.incoming
            errors, misses = {}, []
            for j, (steps, _) in enumerate(self.groups):
                if steps:  # else it stands on the pair before it
                    passed, before, head, miss = self._run_gap(j, particles, head, before, objects[j], held_before[j],
                                                               slopes)
                    ok &= passed
                    if miss is not None:
                        misses.append(miss)
                    landed = torch.stack([step.achieved for step in self.last[j][2].steps], 1)
                    distance = (read[j][..., :2] - landed[..., :2]).norm(dim=-1).amax((1, 2))
                    errors[j] = torch.stack((distance.nanmedian(), distance.nanquantile(0.9)))
                # The gap's pick or place on its new stance; it ends in the put-back. Gap by gap, so each call has the
                # particles' own row count: a call of another size would re-size the kinematics buffers the recorded
                # Adam step replays on, and its guard would refuse the next replay.
                if slopes:
                    self.project(particles, (j,))
                else:
                    self.put_back(particles, (j,))
            self.tests_ok.copy_(ok)  # in place, as the stand-in and the checks' lines are
            self.stats["standin_error_m"].append({j: e.tolist() for j, e in errors.items()})
            self.stats["command_move_m"].append(None if moved is None else moved.item())
            self.stats["correction_capped"].append(int(self.capped))
            self.capped.zero_()
            missed = torch.cat(misses) if misses else torch.empty(0)
            self.stats["check_line_error"].append(missed.median().item() if len(missed) else None)
        self.stats["refresh_s"].append(monotonic() - began)
        self.weights.grow()

    def variables(self, particles: dict) -> list[tuple[str, bool]]:
        """``(name, is a posture)`` per particle Adam moves, in the particles' order and then the commands: every
        pick, place and retract posture, every placement, and the step commands. The grasps, the starting postures
        and the postures a step lands in (the world model's) are not optimized."""
        places = {op.arg("placement") for _, op in self.groups if op.operator.metadata.action_type == "place"}
        moved = [(name, name in self.gap_of) for name in particles if name in self.gap_of or name in places]
        return moved + [(name, False) for name in self.command_names.values()]

    def _commands(self, particles):
        return [particles[self.command_names[j]] if j in self.command_names else None for j in range(len(self.groups))]

    def _stances(self, particles):
        """:meth:`stance_table` and the stand-in's pairs after each step of every gap."""
        after, final = self.standin.stances(self.incoming, self._commands(particles))
        table = {"left_q0": self.incoming, "right_q0": self.incoming}
        table.update({name: final[j] for name, j in self.gap_of.items()})
        return table, after

    def stance_table(self, particles: dict) -> dict[str, torch.Tensor]:
        """Posture name to the ``[n, 2, 3]`` sole pair it stands on, from the stand-in at the particles' current
        commands: ``left_q0`` and ``right_q0`` the incoming pair, every pick, place and retract posture its gap's final
        pair. Differentiable in the commands."""
        return self._stances(particles)[0]

    def hand_targets(self, particles: dict) -> list[torch.Tensor]:
        """Per gap, the hand's target ``[n, 4, 4]`` as the hand cost reads it: the placements as Adam holds them, not
        projected onto their support. Differentiable in the placements."""
        poses = {name: pose for name, (pose, _) in self.cost_function._movables.items()}
        return targets_of_values(self.groups, self.world, self.pools, particles, project=False, poses=poses)[1]

    def _holds_hand(self, name):
        """Whether posture ``name`` is a pick or place (held on its hand target and its soles), not a retract."""
        return name == self.groups[self.gap_of[name]][1].arg("q")

    def put_back(self, particles: dict, gaps: Iterable[int] | None = None) -> None:
        """Without a gradient, every pick, place and retract posture of the gaps ``gaps`` (None: all) put back in place
        on its stand-in stance by :func:`held.put_back`: a pick or place with its hand target
        and arm, a retract with its soles only. Each posture's ``J`` is kept in ``held_jac``; the rows the correction
        capped are added to ``capped``. Both are written in place once they exist: the loop's recorded step runs this
        (:meth:`recorded`), and a refresh's own put-back must write where the recording does."""
        gaps = set(range(len(self.groups)) if gaps is None else gaps)
        with torch.no_grad():
            table, targets = self.stance_table(particles), self.hand_targets(particles)
            for name, j in self.gap_of.items():
                if j not in gaps:
                    continue
                q = particles[name]
                if self._holds_hand(name):
                    hand = targets[j], self.groups[j][1].operator.metadata.arm
                else:
                    hand = None, None
                q_new, jac, capped = held.put_back(self.world, q.detach(), table[name], *hand)
                q.copy_(q_new)
                _write(self.held_jac, name, jac)
                self.capped.add_(capped.sum())

    def project(self, particles: dict, gaps: Iterable[int], iters: int = GN_ITERS, stages: int = 1) -> None:
        """Without a gradient, the pick and place postures of ``gaps`` through the planner's IK projection
        (:func:`~cutamp.optimization.ik.projection.gn_project_balanced`, 2026-11-25), all in one call (the start's; a refresh hands over
        one gap at a time), each on its stand-in stance and hand target, with the scene's objects where that pick or
        place has them: balance and feet, then the hand, then the side lean toward 0, then the CoM toward the centre,
        then last, at the start, the least human posture cost (every joint toward the standing posture, each by its
        weight) and, at a refresh, little trunk bow and turn; Adam's small moves reach these only over many refreshes.
        Then :meth:`put_back` on the same gaps: the hand and feet exact, each ``J`` kept. A row with anything not finite
        keeps its posture, and a retract, which has no hand target, is only put back. With ``stages`` above 1 (the
        start's, where the hand begins far away) the ``iters`` are shared among that many calls, the target of each a
        step further along the way from where the hand is
        (:func:`~cutamp.optimization.ik.projection.gn_project_staged`)."""
        gaps = set(gaps)
        with torch.no_grad():
            table, targets = self.stance_table(particles), self.hand_targets(particles)
            names, arms, rows, fines = [], [], [], []
            for name, j in self.gap_of.items():
                if j not in gaps or not self._holds_hand(name):
                    continue
                row = (particles[name].detach(), table[name], targets[j], self._objects_at[j](particles))
                fine = _finite_rows(row)
                if not fine.any():
                    continue
                first = fine.nonzero()[0]  # a batched solve cannot take a row that is not finite: it takes a copy of one
                rows.append([torch.where(fine.view(-1, *[1] * (x.ndim - 1)), x, x[first]) for x in row])
                names.append(name), arms.append(self.groups[j][1].operator.metadata.arm), fines.append(fine)
            if names:
                q, stance, target, objects = (torch.cat(x) for x in zip(*rows))
                new = gn_project_staged(self.world, q, target, arms, stance, iters, stages, movables=objects)
                for name, fine, block in zip(names, fines, new.split(len(fines[0]))):
                    _keep_finite(particles[name], torch.where(fine[:, None], block, particles[name]))
        self.put_back(particles, gaps)

    def rollout(self, particles: dict) -> Rollout:
        """:meth:`put_back` on every posture, then the arm skeleton's rollout (:attr:`rollout_fn`): what an evaluation
        outside the loop's Adam steps reads, and :func:`~cutamp.optimization.loop.plan_result.final_rows`. The loop's own step body calls the two itself, with
        the backward and :meth:`hand_on` after them, and is recorded whole as a GPU graph."""
        self.put_back(particles)
        return self.rollout_fn(particles)

    def recorded(self) -> tuple[list, list]:
        """``(tensors, kinematics)``: what a recording of the cost on :attr:`rollout_fn`'s rollout reads beyond the
        particles, each at the address it had when recorded. The tensors are those a refresh or an evaluation writes
        in place (the stand-in, the checks' lines, the tests' verdict, the requirements' weights and violated flags)
        and the pair the plan starts on (``incoming``); the kinematics are the FK sites the rollout and the cost run,
        and the joint effort's own."""
        tensors = [self.tests_ok, self.incoming, *self.weights.weight.values(), *self.weights.violated.values()]
        # What the put-back and the hand-on read and write: each kept J, the capped count, and their constants.
        tensors += [self.capped, *self.held_jac.values(), self.world.joint_limits]
        tensors += [pool for pool, _ in self.pools.values()]
        tensors += [pose for pose, _ in self.cost_function._movables.values()]
        for j in self.command_names:
            tensors += [self.standin.relative[j], self.standin.slope[j], self.standin.at[j]]
            tensors += [self.checks[j][key] for key in ("value", "slope", "at", "weight")]
        sites = ["rollout", "com", "stepped_scene"]
        if self.cost_function.retract_info:
            sites.append("retract_motion")
        return tensors, [*(self.world.site_kinematics(site) for site in sites), self.world.segment_torques.kin,
                         self.world.kinematics_jac]

    def hand_on(self, particles: dict) -> None:
        """After the backward: each posture with a gradient and a kept ``J`` keeps the part of
        its gradient that moves neither its hand nor its feet (:func:`held.split_gradient`), and its multipliers reach
        the commands through the stand-in's stances (:func:`held.stance_share`) and, for a pick or place, the
        placements through its hand target (:func:`held.target_share`): one gradient of their sum, added to the
        commands' and placements' gradients with entries that are not finite as zero."""
        mus = {}
        for name, jac in self.held_jac.items():
            grad = particles[name].grad
            if grad is not None:
                kept, mus[name] = held.split_gradient(grad, jac)
                grad.copy_(kept)
        places = [op.arg("placement") for _, op in self.groups if op.operator.metadata.action_type == "place"]
        leaves = [particles[key] for key in (*self.command_names.values(), *places)
                  if particles[key].requires_grad and particles[key].grad is not None]
        if not mus or not leaves:
            return
        with torch.enable_grad():
            table, targets = self.stance_table(particles), self.hand_targets(particles)
            share = sum(held.stance_share(mu, table[name]) for name, mu in mus.items())
            share = share + sum(held.target_share(mu, targets[self.gap_of[name]])
                                for name, mu in mus.items() if self._holds_hand(name))
            if not share.requires_grad:
                return
            grads = torch.autograd.grad(share, leaves, allow_unused=True)
        for leaf, grad in zip(leaves, grads):
            if grad is not None:
                leaf.grad.add_(grad.nan_to_num(0.0, posinf=0.0, neginf=0.0))

    def step(self, optimizer, params, particles: dict) -> None:
        """The Adam update, after the step body's :meth:`put_back`, backward and
        :meth:`hand_on`: :func:`_finite_step`, then without a gradient each
        posture clamped to its stand-in stance's joint limits (:func:`stance_joint_limits`) and each placement put
        back on its support (:func:`project_supported_placement`); a row that would not be finite keeps its value."""
        _finite_step(optimizer, params)
        with torch.no_grad():
            table = self.stance_table(particles)
            for name in self.gap_of:
                q = particles[name]
                lower, upper = stance_joint_limits(table[name].to(q), *self.world.joint_limits.to(q),
                                                   model=self.world.model)
                _keep_finite(q, q.clamp(lower, upper))
            for _, op in self.groups:
                if op.operator.metadata.action_type == "place":
                    pose = particles[op.arg("placement")]
                    _keep_finite(pose, project_supported_placement(pose, self.world.get_collision_spheres(op.arg("obj")),
                                                                   self.world.get_aabb(op.arg("surface"))))

    def __call__(self, rollout, particles: dict) -> dict:
        """The cost the Adam loop reads: today's cost on the stand-in's stances, the balance cost as the
        shortfall itself, the retracts' feet, the commands' rows, the last refresh's tests (read by the checker only),
        the step's checks on their straight lines in the commands (``StepChecks``) and, as the soft cost's
        only values, the preferences over the pick and place postures, each in its unit: side
        lean (:func:`side_lean`), off centre and joint effort (:func:`joint_effort`); beside them, detached, each
        particle's ``score`` (:func:`plan_score`: its worst side lean, off centre and forward lean, the first key of
        the order a plan's valid rows are tried in, ``PlanRow.order``, 2026-11-30), its ``rank`` (:func:`plan_rank`),
        its worst ``effort`` and
        ``cost_at_start_weights``, the total with
        every requirement at its starting weight and the check lines at weight 1, which the stop rule's countdown reads
        before any particle is valid. Every requirement row carries its weight per particle
        (:class:`RequirementWeights`); the hand and feet rows weigh zero: they are held, not
        costs, and the checker still reads them."""
        table, after = self._stances(particles)
        inner = {key: value for key, value in particles.items() if key not in self.landing_confs}
        cost = self.cost_function(rollout, inner, achieved_stances=table)
        stances = torch.stack([table[name] for name in rollout["conf_params"]], 1)
        com = rollout["com_xy"]
        rows = command_rows(self.orders, self.incoming, self._commands(particles), after, self.world.model)
        cost[StepCommand.type] = {"type": "constraint", "values": rows}
        cost[StepTests.type] = {"type": "constraint", "values": {"refresh_tests": (~self.tests_ok).to(com.dtype)}}
        steer, at_one = com.new_zeros(len(com)), com.new_zeros(len(com))
        for j, line in self.checks.items():
            excess = _check_line(line, particles[self.command_names[j]]).clamp_min(0)
            steer = steer + (line["weight"] * excess).sum(1)
            at_one = at_one + excess.detach().sum(1)
        cost["StepChecks"] = {"type": "cost", "values": {"lines": steer}}
        q = torch.stack([particles[name] for name in rollout["conf_params"]], 1)
        lean = side_lean(q, stances, self.world.model)
        distance = (rollout["com_xy"] - physical_support_centroid(stances, self.world.model.sole_box)).norm(dim=-1)
        effort = joint_effort(self.world, q)
        weight = self.config.com_center_weight
        worst = distance.detach().amax(1)
        # Detached per posture, for final_rows' report: the stances, the CoM's distance to the centroid, the side
        # lean's sine, the forward lean and the joint effort.
        soft = cost["soft"] = {"type": "cost", "stances": stances.detach(), "distance": distance.detach(),
                               "lean": lean.detach(), "effort_per_posture": effort.detach()}
        soft["values"] = {"side_lean": (lean / UNIT_RAD).square().sum(1),
                          "off_centre": weight * (distance / UNIT_M).sum(1),
                          "joint_effort": effort.sum(1)}
        tilt = lean.detach().abs().clamp(max=1).asin().amax(1)
        soft["rank"] = plan_rank(tilt, worst)
        bow = soft["bow"] = forward_lean(q.detach(), stances.detach(), self.world.model)
        soft["score"] = plan_score(tilt, worst, bow.abs().amax(1))
        # The lean's limit, for the checker: the worst backward lean past it over the particle's postures.
        cost[NoLeanBack.type] = {"type": "constraint",
                                 "values": {"lean_back": (-bow - GN_LEAN_BACK).clamp_min(0).amax(1)}}
        soft["effort"] = effort.detach().amax(1)
        self.weights.apply(cost)
        soft["cost_at_start_weights"] = self.weights.total_at_start(
            {**cost, "StepChecks": {"type": "cost", "values": {"lines": at_one}}})
        return cost


def start_optimization(proposal, world, config, predictor, inputs, checker, *, reducer, deadline=None, lift_cut=False):
    """A skeleton through its three stages up to the Adam loop: the plan's structure (:class:`PlanOptimization`), its
    sampled starting values (:func:`cutamp.sampling.plan.sample_plan`: grasps, placements, step commands), and the
    starting pass on them (:meth:`PlanOptimization.start`). The grasp choice's records go to
    ``plan.stats["grasp_choice"]``; ``lift_cut``: the planner's try with the cut lifted. Returns the plan, ready for
    the loop."""
    plan = PlanOptimization(proposal, world, config, predictor, inputs, checker, reducer=reducer)
    with torch.no_grad(), prediction_precision():
        sampled = sample_plan(proposal, world, config.num_particles, settle=partial(plan.settle, deadline=deadline),
                              tol=IKTol.from_checker(checker), deadline=deadline, lift_cut=lift_cut)
        plan.stats["grasp_choice"] = sampled.grasp_choice
        plan.start(sampled, deadline=deadline)
    return plan


def optimize_plan(proposal, world, config, cost_reducer, constraint_checker, *, inputs, predictor, timer,
                        visualizer, deadline, lift_cut=False) -> PlanResult:
    """A plan through the Adam loop, with or without steps: its starting values, the loop with its
    refreshes, and the rows its last refresh passes, each with what the arm-motion check needs
    (``PlanRow.motion_inputs``; :func:`cutamp.motion.step_preview.check_arm_motion`). Without steps the feet stay where the
    robot stands, so the loop is the IK projection and Adam on the postures and placements. A robot that cannot step
    has no stepping model (``predictor`` None) and plans without steps only; a robot that can step needs it for every
    plan, else ``unavailable``.

    ``diagnostics["adam"]`` holds the Adam steps run, their rate over the optimizer's call, the step the loop stopped
    early at (None: it did not) and the plan's ``stats``. A deadline that passes before the loop, or during it with no
    row passing, answers ``budget_exhausted``. ``lift_cut``: the planner's try with the cut lifted
    (:func:`start_optimization`)."""
    if predictor is None and world.model.can_step:
        return PlanResult([], None, "unavailable", "missing trained landing predictor")
    try:
        plan = start_optimization(proposal, world, config, predictor, inputs, constraint_checker,
                          reducer=cost_reducer, deadline=deadline, lift_cut=lift_cut)
    except TimeoutError as e:
        return PlanResult([], None, "budget_exhausted", str(e))
    except NoStartingPath as e:
        return PlanResult([], None, "initialization_failed", str(e))
    except ValueError as e:
        return PlanResult([], None, "unresolved", str(e))
    began = monotonic()
    opt_metrics, time_exceeded = run_adam_loop(plan, config, cost_reducer, constraint_checker, timer, visualizer,
                                               deadline=deadline)
    seconds = monotonic() - began
    result = final_rows(plan, plan.particles, cost_reducer, constraint_checker)
    if time_exceeded and not result.rows:
        result.status, result.reason = "budget_exhausted", "the Adam loop reached the planner deadline"
    run = len(opt_metrics["num_satisfying"])
    result.diagnostics["adam"] = {"steps_run": run, "seconds": seconds, "steps_per_s": run / seconds,
                                  "early_stopped_at": opt_metrics.get("early_stopped_at"), **plan.stats}
    return result
