"""Controller-aware joint refinement of stepping and manipulation (paper §III-D): a plan inside the Adam loop, its
starting values, its refresh on the learned dynamics model and controller, the route that runs it through the loop, and
the helpers the stepped route shares with the motion stage."""

from collections.abc import Iterable
from dataclasses import replace
from time import monotonic

import torch

from cutamp.optimization.ik import pose_constraints
from cutamp.optimization.objective.balance import physical_support_centroid
from cutamp.optimization.objective.cost_function import CostFunction
from cutamp.optimization.objective.judging import IKTol
from cutamp.optimization.ik.projection import GN_ITERS, gn_project_staged
from cutamp.stepping.landing_predictor import LandingState, nominal_landing_dynamics, prediction_precision
from cutamp.optimization.loop.adam_loop import _finite_step, run_adam_loop
from cutamp.optimization.ik.projection import GN_START_ITERS, GN_START_STAGES
from cutamp.sampling.plan import sample_particles
from cutamp.utils.plan_structure import action_groups, command_names, foot_orders, walk_targets
from cutamp.optimization.loop.rollout import Rollout, RolloutFunction, movable_spheres_fn
from cutamp.utils.placement import project_supported_placement
from cutamp.optimization.objective.posture_cost import posture_cost
from cutamp.stepping.chart import chart_heading, chart_key, rechart
from cutamp.stepping.stance import UNIT_M, UNIT_RAD, planar, rel_pose, stance_joint_limits
from cutamp.stepping.step_bound import planner_step_bound, travel
from cutamp.stepping.step_set import rho
from cutamp.optimization.objective.plan_costs import (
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
from cutamp.optimization.loop.step_refresh import LocalLandingModel, _each, command_rows, refresh_block
from cutamp.sampling.steps import NoStartingPath, draw_step_paths
from cutamp.task_planning.comfort import in_stance, outside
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
        hard = hard & ph.deadline_ok & ph.hold_ok & ph.support_ok
        actual = rel_pose(pair[:, 1 - s], pair[:, s])
        rows[prefix + "achieved_bound"] = bounds.g(actual, foot) / UNIT_M
        before = pair
    return rows, hard


def _block_final(local_model, j, before, u):
    """Block ``j`` of ``local_model`` placed on the pair ``before`` it starts from: its final pair, as
    :meth:`LocalLandingModel.stances` gives it."""
    block = slice(j, j + 1)
    m = local_model
    one = LocalLandingModel(m.orders[block], m.relative[block], m.slope[block], m.at[block])
    return one.stances(before, [u])[1][0]


def _check_line(line, u):
    """``[n, K]``: a block's checks on their straight line at its commands ``u`` ``[n, s, 3]``."""
    return line["value"] + torch.einsum("nkc,nc->nk", line["slope"], (u - line["at"]).reshape(len(u), -1))


CLEARANCE = 1e-6  # m and rad: the depth :func:`validate_step_geometry`'s verdict accepts


def _clearances(check, n, sets, device):
    """A block's geometry verdict and clearances over its refresh's rows: ``sets`` sets of ``n``, the particles' own
    rows, then one set per perturbed command coordinate. ``check(rows, ticks=None)`` is
    :func:`validate_step_geometry` on the rows ``rows`` of that rollout. The own rows are always checked, at every
    tick; a particle's copies only where its own row has a clearance above ``CLEARANCE``, and then only at the ticks
    its own row's checks are deepest at (a clearance's slope is its slope at its deepest tick), else they take its own
    row's values, so its clearances get no slope. Returns ``(valid [n], penetration {name: [sets * n]})``."""
    own = check(torch.arange(n, device=device))
    penetration = {name: value.repeat(sets) for name, value in own["penetration"].items()}
    violating = (torch.stack(tuple(own["penetration"].values()), 1) > CLEARANCE).any(1).nonzero().flatten()
    if len(violating) and sets > 1:
        rows = (torch.arange(1, sets, device=device)[:, None] * n + violating).flatten()
        ticks = [t[violating].repeat(sets - 1, 1) for t in own["peak_ticks"]]
        for name, value in check(rows, ticks)["penetration"].items():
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

    A particle's commands, ``[n, s, 3]`` per block with steps, are Adam variables that start on a surviving path of the
    plan's candidate stances, the legal landings the plan search found (``RankedPlan.stances``). Each particle takes
    the path at its turn
    (:func:`cutamp.sampling.steps.draw_step_paths`), which from the standing soles reaches the targets the map
    answered for. A particle's pick, place and retract postures are Adam variables
    that start from the posture the robot stands in on the stance the first refresh gives, projected onto its hand
    target, and are held on their hand target and stance: each evaluation projects them onto these constraints first
    (:meth:`rollout`; in the loop, :meth:`project_constraints` and then the recorded step on :attr:`rollout_fn`), their
    gradient is decomposed and transferred to the commands and the placements (Eqs. 11 and 12,
    :meth:`transfer_gradients`), and each Adam step ends with the postures inside their joint limits and the placements
    on their support (:meth:`step`). A refresh runs the learned dynamics model and controller on every particle's
    commands, block by block, writes the landing postures (never optimized), sets the local landing model and the step's
    checks' straight lines the costs read until the next refresh, takes each pick and place posture through the
    planner's IK projection on its new stance (:meth:`project`) and projects the pick, place and retract postures onto
    the pairs they stand on. The starting pass is the first refresh and the same projection, with more iterations
    (``GN_START_ITERS``).
    """

    def __init__(self, proposal, world, config, predictor, initial_state, checker, *, reducer):
        """The plan's structure, read from the skeleton. It holds no values until :meth:`start`."""
        self.world, self.config, self.predictor, self.pools = world, config, predictor, None
        self.skeleton = list(proposal.skeleton)
        self.arm_skeleton = [op for op in self.skeleton if op.operator.metadata.action_type != "step"]
        self.groups = action_groups(self.skeleton)
        self.orders, self.command_names = foot_orders(proposal.orders), command_names(self.groups)
        self.landing_confs = frozenset(step.arg("q_land") for steps, _ in self.groups for step in steps)
        self.rollout_fn = RolloutFunction(self.arm_skeleton, world)
        # Per pick or place, the scene's objects where that conf has them, for its IK projection (:meth:`project`).
        self._objects_at = [movable_spheres_fn(world, self.arm_skeleton, self.arm_skeleton.index(op))
                            for _, op in self.groups]
        self.adapter = StepStateAdapter(predictor, world.model)
        empty = [None] * len(self.groups)
        self.local_model = LocalLandingModel(self.orders, list(empty), list(empty), list(empty))
        self.last, self.start_postures = {}, {}
        self.weights = RequirementWeights(reducer, checker)
        # Per block with steps, its checks' straight lines in its commands and their weights.
        self.checks = {}
        self.stats = {}
        # Each constrained posture's J from its last constraint projection.
        self.constraint_jac = {}
        # Each pick, place and retract posture's block; the posture each block starts from: the plan's start for the
        # first, else the retract after the block before it (without one, the posture the robot stood in at that pick or
        # place).
        self.block_of, retract_of, block = {}, {}, -1
        for op in self.arm_skeleton:
            kind = op.operator.metadata.action_type
            if kind in ("pick", "place"):
                block += 1
                self.block_of[op.arg("q")] = block
            elif kind == "retract":
                self.block_of[op.arg("q_retract")] = block
                retract_of[block] = op.arg("q_retract")
        self._start_of = ["left_q0"]
        for j, (steps, _) in enumerate(self.groups[:-1]):
            self._start_of.append(retract_of.get(j, steps[-1].arg("q_land") if steps else self._start_of[j]))

        self.cost_function = CostFunction(self.arm_skeleton, world)
        self._retract_of, self._initial_state = retract_of, initial_state
        self._first, self.incoming, self.particles, self.tests_ok = None, None, None, None

    def settle(self, values, objects, held, *, deadline=None):
        """``[n, 2, 3]``: the feet the first step starts from, from the sampled ``values``. The first group's hold
        starts from the plan's fixed start, so it is run once, here, when the first group has steps; without them the
        feet are where the robot stands."""
        world, n, like = self.world, self.config.num_particles, self.world.q_init
        observed = None
        d = nominal_landing_dynamics(self.predictor, n, world.model.step.lag)
        if self._initial_state is not None:
            full = self._initial_state
            ts = tuple(_batch(x, n, tuple(x.shape[1:]), like) for x in full.tensors)
            observed = LandingState(ts, _batch(full.dynamics, n, (self.predictor.context_dim,), like),
                                    full.history_source)
            d = observed.dynamics
        self._dynamics = d
        check_deadline(deadline, "step refinement exceeded the planner deadline")
        self._first = None
        self.incoming = planar(world.stance_soles).expand(n, -1, -1).clone()
        if self.groups[0][0]:
            rest, heading = values["left_q0"], values[chart_key("left_q0")]
            qd = (self.adapter.planner(observed.tensors[:6], heading=heading)[1] if observed is not None
                  else torch.zeros_like(rest))
            self._first = self.adapter.initialize(rest, d, qd, observed=observed, world=world, object_poses=objects,
                                                  held=held, heading=heading)
            self.incoming = self.predictor.model.feet(self._first.state.tensors[:6])[0]
        return self.incoming

    def start(self, sampled, *, deadline=None):
        """Take the sampled values (:class:`cutamp.sampling.plan.SampledParticles`) as the plan's particles and run the
        starting pass: the first refresh, each pick, place and retract posture set to the posture the robot stands
        in on the stance it gives, and the projection that takes each hand to its target."""
        particles = sampled.values
        self.pools = sampled.pools
        ok = self._starting_pass(sampled, deadline)
        if self.command_names and not ok.any():
            ok = self._later_paths(sampled, deadline)
        self.tests_ok = ok
        # The start is projected as every refresh is, with the iterations that take a standing posture's hand to
        # its target (GN_START_ITERS, in GN_START_STAGES stages), every posture together (nothing is recorded yet);
        # the loop starts from the projected postures, retracts included (the constraint projection after it moves
        # them too).
        self.project(particles, range(len(self.groups)), GN_START_ITERS, GN_START_STAGES)
        self.start_postures = {name: particles[name].clone() for name in self.block_of}
        self.particles = particles

    def _starting_pass(self, sampled, deadline, slopes=True):
        """The starting pass's blocks at the sampled commands, in order: each block's rollout and tests, then its
        pick, place and retract postures set to the one the robot stands in there. Returns the step tests' pass
        ``[n]``. Without ``slopes`` the rollout is of the particles' own rows only (a pass that only asks which
        commands pass, after one with slopes)."""
        particles, objects, held_before = sampled.values, sampled.objects, sampled.held_before
        n, like = self.config.num_particles, self.world.q_init
        ok, head, before = torch.ones(n, dtype=torch.bool, device=like.device), None, self.incoming
        for j, (steps, op) in enumerate(self.groups):
            check_deadline(deadline, "step refinement exceeded the planner deadline")
            seed = self._start_of[j]  # the posture the robot stands in here: the start, or its landing
            if steps:
                passed, before, head = self._run_block(j, particles, head, before, objects[j], held_before[j], slopes)
                ok &= passed
                seed = steps[-1].arg("q_land")
            self._start_postures(j, particles, before, held_before[j], seed)
        return ok

    def _later_paths(self, sampled, deadline):
        """The start of a plan none of whose candidates passes the step tests on the pool's first paths
        (``sampled.paths``, the plan search's, which judges a landing by a standing body): the pool's next paths, a
        batch of one per candidate at a time and each path once, through the step tests until a candidate passes.
        Each candidate then starts on the path it passed on, else on the one of its paths with the least summed
        excess over the step checks (the lines the loop then drives down; a failing path with none above zero
        diverged, or fails a test the checks leave out, and counts as the worst), and the starting pass is run on
        those as on a first draw. Returns its step tests' pass. A pool that passes nowhere raises
        :class:`NoStartingPath`: the plan has no path to start on."""
        particles, n, pool = sampled.values, self.config.num_particles, sampled.paths
        names = list(self.command_names.values())

        def excess(ok):
            total = sum(self.checks[j]["value"].clamp_min(0).sum(1) for j in self.command_names)
            return torch.where(ok | (total > 0), total, torch.inf)

        best, least = {name: particles[name].clone() for name in names}, excess(False)
        # ponytail: every path of the pool is tried before giving up, a pass without slopes each batch; the pool
        # holds at most the search's 8,192 draws. Thin the pool in the search if a hopeless plan costs too much.
        for first in range(n, len(pool), n):
            commands, _ = draw_step_paths(self.orders, pool, n, least.device, deadline, first)
            for j, name in self.command_names.items():
                particles[name] = commands[j]
            ok = self._starting_pass(sampled, deadline, slopes=False)
            here = excess(ok)
            better = ok | (here < least)
            least = torch.where(better, here, least)
            for name in names:
                best[name] = torch.where(better[:, None, None], particles[name], best[name])
            if ok.any():
                break
        else:
            raise NoStartingPath(f"none of the plan's {len(pool)} step paths passes the step tests")
        for j, name in self.command_names.items():  # as on a first draw: nothing of the batches is left behind
            particles[name] = best[name]
            self.local_model.relative[j] = self.local_model.slope[j] = self.local_model.at[j] = None
        self.checks.clear()
        return self._starting_pass(sampled, deadline)

    def _start_postures(self, j, particles, before, held_before, seed):
        """Block ``j``'s pick or place posture and its retract before the starting projection: the posture the robot
        stands in there (the particles' ``seed``), written in the chart of the pair ``before`` ``[n, 2, 3]`` it stands
        on (:func:`~cutamp.stepping.chart.chart_heading`) and inside that pair's joint limits, with
        the other arm at home, or where it holds an object in the posture the block starts from (``held_before``). The
        starting projection (:meth:`project`) then takes the pick's or place's hand to its target. The retract's
        soles are projected onto the pair here, as the next block's hold starts from it."""
        world, op = self.world, self.groups[j][1]
        arm, name, retract = op.operator.metadata.arm, op.arg("q"), self._retract_of.get(j)
        opposite = "right" if arm == "left" else "left"
        other = getattr(world.model, opposite + "_arm")
        heading = chart_heading(world.model, before).to(particles[seed])
        q = rechart(particles[seed], particles[chart_key(seed)], heading)
        if opposite in held_before:
            q[:, other] = particles[self._start_of[j]][:, other]
        else:
            q[:, other] = q.new_tensor(world.model.home[other])
        lower, upper = stance_joint_limits(before.to(q), *world.joint_limits.to(q), model=world.model, heading=heading)
        q = q.clamp(lower, upper)
        _write(particles, name, q)
        _write(particles, chart_key(name), heading)
        if retract is not None:
            _write(particles, retract, pose_constraints.project(world, q, before, heading=heading)[0])
            _write(particles, chart_key(retract), heading)

    def _run_block(self, j, particles, head, before, objects, held, slopes=True):
        """Block ``j``'s hold, its rollout and slope at the current commands, the local landing model set, its landing
        postures and ``sole_to`` written, ``last[j]`` kept and its checks read (:meth:`_set_checks`): the landing's on
        every row of the rollout, the clearances as :func:`_clearances` reads them. ``head`` ``[n, 2]`` (None: zero) are
        the head angles the earlier rollout ended with; ``before`` ``[n, 2, 3]`` is the local landing model's pair the
        block starts on. Returns its tests' pass ``[n]`` (the particles' own rows), the pair after it and the head
        angles its rollout ends with."""
        steps, order = self.groups[j][0], self.orders[j]
        if j == 0:
            start = self._first
        else:
            self.adapter.head = head
            # a later block follows an arm motion (a retract) or an earlier block's landing posture: the tracking
            # mode held that posture, and a model that takes a command at once steps from it with no stand before
            start = self.adapter.initialize(particles[self._start_of[j]].detach(), self._dynamics, world=self.world,
                                            object_poses=objects, held=held,
                                            heading=particles[chart_key(self._start_of[j])], after_motion=True)
        u = particles[self.command_names[j]]
        n = len(u)
        anchor = before[:, 1 - "LR".index(order[0])]
        refreshed = refresh_block(self.predictor, start.state, order, u, anchor, self.local_model.slope[j],
                                  perturb=slopes)
        self.local_model.set(j, refreshed)
        prediction, copies = refreshed.prediction, refreshed.copies
        sets = len(refreshed.copy_commands) // n

        def per_copy(x):
            return x.repeat(sets, *[1] * (x.ndim - 1))

        # A diverged row (a state not finite anywhere in its rollout) is garbage and fails the tests. It is zeroed where
        # the planner's batched solve reads it, so the solve still answers for the other rows.
        finite = torch.stack([_finite_rows(s.trajectory) & _finite_rows(s.terminal.tensors[:6])
                              for s in copies.steps]).all(0)
        own = finite[:n]
        checked = replace(copies, steps=tuple(replace(s, trajectory=_zero_unless(finite, s.trajectory))
                                              for s in copies.steps))
        for k, step in enumerate(steps):
            landed = prediction.steps[k]
            # The landing, in the chart of the pair it lands on; a diverged row's (zeroed) stays in room coordinates.
            heading = torch.where(own, chart_heading(self.world.model, landed.achieved), 0).to(u)
            q_land = self.adapter.planner(_zero_unless(own, landed.terminal.tensors[:6]), heading=heading)[0]
            _write(particles, step.arg("q_land"), q_land)
            _write(particles, chart_key(step.arg("q_land")), heading)
            _write(particles, step.arg("sole_to"), landed.achieved[:, "LR".index(order[k])])
        self.last[j] = (start.state, refreshed.commands, prediction, start.preparation)
        feet = self.predictor.model.feet(start.state.tensors[:6])[0]
        rows, hard = landing_constraint_rows(self.predictor, per_copy(feet), order, refreshed.copy_commands, copies,
                                             self.world.model)

        def check(chosen, ticks=None):
            # The geometry of those rows of the rollout, each in its own particle's scene. per_copy first: it lays a
            # pose out row by row, where a held pose (an inverse) comes column by column, and a product's last bit
            # follows that layout.
            return validate_step_geometry(
                self.world, self.adapter, _each(checked, lambda x: x[chosen]),
                object_poses={name: per_copy(pose)[chosen] for name, pose in objects.items()},
                held={arm: (name, per_copy(pose)[chosen]) for arm, (name, pose) in held.items()}, ticks=ticks,
            )

        valid, penetration = _clearances(check, n, sets, u.device)
        passed = start.compatible & hard[:n] & (torch.cat([v[:n].reshape(n, -1) for v in rows.values()], 1) <= 0).all(1)
        passed &= valid
        self._set_checks(j, rows, penetration, refreshed, finite)
        after = _block_final(self.local_model, j, before, u)
        head = prediction.terminal.tensors[4][:, self.adapter.columns]
        return passed & own, after, torch.where(own[:, None], head, 0)  # a diverged row hands on a zero head

    def _set_checks(self, j, rows, penetration, refreshed, finite):
        """``checks[j]`` from block ``j``'s rows on every row of its refresh ``refreshed``: the
        :func:`landing_constraint_rows` ``rows`` other than the step's range, each the worst of its columns, then the
        clearances ``penetration`` (:func:`_clearances`), each counted from ``CLEARANCE`` and per unit;
        :func:`lines` gives their value and slope, ``finite`` ``[(1 + 3 s) n]`` the rows that did not
        diverge. The weights start at 1 and double, up to ``WEIGHT_CAP``, where a check is above zero at a later
        refresh."""
        names, columns = [], []
        for key, value in rows.items():
            if not key.endswith(("min_travel", "max_travel", "command_bound", "achieved_bound")):
                names.append(key)
                columns.append(value.reshape(len(value), -1).amax(1))
        for key, value in penetration.items():
            names.append("geometry_" + key)
            columns.append((value - CLEARANCE) / (UNIT_RAD if key.endswith("_rad") else UNIT_M))
        n, stacked = len(refreshed.commands), torch.stack(columns, 1)
        old = self.checks.get(j)
        same = old is not None and old["names"] == names
        if len(stacked) == n:  # a refresh without the perturbed copies: the values, the slopes as they were
            value = stacked.nan_to_num(0.0, posinf=0.0, neginf=0.0)
            slope = old["slope"] if same else value.new_zeros(*value.shape, refreshed.commands[0].numel())
        else:
            value, slope = lines(stacked, n, refreshed.ticks_changed, finite)
        if same:
            weight = torch.where(value > 0, old["weight"] * GROWTH, old["weight"]).clamp_max(WEIGHT_CAP)
            for key, new in (("value", value), ("slope", slope), ("at", refreshed.commands), ("weight", weight)):
                old[key].copy_(new)  # in place: a recorded Adam step reads the lines at their addresses
        else:
            self.checks[j] = {"names": names, "value": value, "slope": slope, "at": refreshed.commands.clone(),
                              "weight": torch.ones_like(value)}

    def refresh(self, particles: dict, slopes: bool = True) -> None:
        """One refresh at the particles' current commands, postures, placements and grasps, values only, block by block
        in order: its hold and rollout if it has steps, then its pick or place and retract postures projected
        (:meth:`project_constraints`) onto the pair it stands on, so the next block's hold starts from the projected
        retract. ``q_land``, ``sole_to`` and the postures are written in place; ``local_model``, ``last``, ``checks``
        and ``tests_ok`` follow. Each block's pick or place posture goes through the IK projection on its new stance
        (:meth:`project`). Without ``slopes`` every block is run on the particles' own rows only, the local landing
        model's and the checks' slopes stay as they were and the postures get the constraint projection without the IK
        projection: for the loop's last refresh, after which no command moves and nothing is judged again, so no slope
        is read and each posture stays the one that was judged."""
        n = len(particles["left_q0"])
        with torch.no_grad(), prediction_precision():
            objects, _, held_before = targets_of_values(self.groups, self.world, self.pools, particles)
            ok, head, before = torch.ones(n, dtype=torch.bool, device=self.incoming.device), None, self.incoming
            for j, (steps, _) in enumerate(self.groups):
                if steps:  # else it stands on the pair before it
                    passed, before, head = self._run_block(j, particles, head, before, objects[j], held_before[j],
                                                           slopes)
                    ok &= passed
                self._rechart(particles, j)
                # The block's pick or place on its new stance; it ends in the constraint projection. Block by block, so
                # each call has the particles' own row count: a call of another size would re-size the kinematics
                # buffers the recorded Adam step replays on, and its guard would refuse the next replay.
                if slopes:
                    self.project(particles, (j,))
                else:
                    self.project_constraints(particles, (j,))
            self.tests_ok.copy_(ok)  # in place, as the local landing model and the checks' lines are
        self.weights.grow()

    def _rechart(self, particles: dict, j: int) -> None:
        """Block ``j``'s pick, place and retract postures re-written, in place, in the chart of the stance they stand
        on now (:func:`~cutamp.stepping.chart.rechart`): the robot does not move. Between refreshes a posture keeps
        its chart while the commands move its stance a little under it; a row whose stance is not finite keeps its
        chart."""
        with torch.no_grad():
            table = self.stance_table(particles)
            for name, block in self.block_of.items():
                if block == j:
                    old = particles[chart_key(name)]
                    new = chart_heading(self.world.model, table[name]).to(old)
                    new = torch.where(new.isfinite(), new, old)
                    particles[name].copy_(rechart(particles[name], old, new))
                    old.copy_(new)

    def variables(self, particles: dict) -> list[tuple[str, bool]]:
        """``(name, is a posture)`` per particle Adam moves, in the particles' order and then the commands: every
        pick, place and retract posture, every placement, and the step commands. The grasps, the starting postures
        and the postures a step lands in (the learned dynamics model's) are not optimized."""
        places = {op.arg("placement") for _, op in self.groups if op.operator.metadata.action_type == "place"}
        moved = [(name, name in self.block_of) for name in particles if name in self.block_of or name in places]
        return moved + [(name, False) for name in self.command_names.values()]

    def _commands(self, particles):
        return [particles[self.command_names[j]] if j in self.command_names else None for j in range(len(self.groups))]

    def _stances(self, particles):
        """:meth:`stance_table` and the local landing model's pairs after each step of every block."""
        after, final = self.local_model.stances(self.incoming, self._commands(particles))
        table = {"left_q0": self.incoming, "right_q0": self.incoming}
        table.update({name: final[j] for name, j in self.block_of.items()})
        return table, after

    def stance_table(self, particles: dict) -> dict[str, torch.Tensor]:
        """Posture name to the ``[n, 2, 3]`` sole pair it stands on, from the local landing model at the particles'
        current commands: ``left_q0`` and ``right_q0`` the incoming pair, every pick, place and retract posture its
        block's final pair. Differentiable in the commands."""
        return self._stances(particles)[0]

    def hand_targets(self, particles: dict) -> list[torch.Tensor]:
        """Per block, the hand's target ``[n, 4, 4]`` as the hand cost reads it: the placements as Adam holds them, not
        projected onto their support. Differentiable in the placements."""
        poses = {name: pose for name, (pose, _) in self.cost_function._movables.items()}
        return targets_of_values(self.groups, self.world, self.pools, particles, project=False, poses=poses)[1]

    def human_costs(self, particles: dict, table: dict) -> dict[str, torch.Tensor]:
        """Each pick and place posture's human posture cost ``[n]`` on its own stance of ``table``
        (:meth:`stance_table`), by posture name."""
        return {name: posture_cost(particles[name], table[name], self.world.model, heading=particles[chart_key(name)])
                for name in self.block_of if self._holds_hand(name)}

    def _holds_hand(self, name):
        """Whether posture ``name`` is a pick or place (held on its hand target and its soles), not a retract."""
        return name == self.groups[self.block_of[name]][1].arg("q")

    def project_constraints(self, particles: dict, blocks: Iterable[int] | None = None) -> None:
        """The constraint projection (§III-D b), without a gradient: every pick, place and retract posture of the blocks
        ``blocks`` (None: all) projected onto its local landing model stance by :func:`pose_constraints.project`, a
        pick or place with its hand target and arm, a retract with its soles only. Each posture's ``J`` is kept in
        ``constraint_jac``, written in place once it exists: the loop's recorded step runs this (:meth:`recorded`), and
        a refresh's own projection must write where the recording does."""
        blocks = set(range(len(self.groups)) if blocks is None else blocks)
        with torch.no_grad():
            table, targets = self.stance_table(particles), self.hand_targets(particles)
            for name, j in self.block_of.items():
                if j not in blocks:
                    continue
                q = particles[name]
                if self._holds_hand(name):
                    hand = targets[j], self.groups[j][1].operator.metadata.arm
                else:
                    hand = None, None
                q_new, jac = pose_constraints.project(self.world, q.detach(), table[name], *hand,
                                                      heading=particles[chart_key(name)])
                q.copy_(q_new)
                _write(self.constraint_jac, name, jac)

    def project(self, particles: dict, blocks: Iterable[int], iters: int = GN_ITERS, stages: int = 1) -> None:
        """Without a gradient, the pick and place postures of ``blocks`` through the planner's IK projection
        (:func:`~cutamp.optimization.ik.projection.gn_project_balanced`), all in one call (the start's; a refresh hands
        over one block at a time), each on its local landing model stance and hand target, with the scene's objects
        where that pick or place has them: balance, feet, contact and the lean-back limit, then the hand, then the side
        lean toward 0, then the CoM toward the centre, then last, at the start, the least human posture cost (every
        joint toward the standing posture, each by its weight) and, at a refresh, little trunk bow and turn on a posture
        bowing deeper than people do (the same posture cost on any other); Adam's small moves reach these only over
        many refreshes. Then :meth:`project_constraints` on the same blocks: the hand
        and feet exact, each ``J`` kept. A row with anything not finite keeps its posture, and a retract, which has no
        hand target, gets only the constraint projection. With ``stages`` above 1 (the start's, where the hand begins
        far away) the ``iters`` are shared among that many calls, the target of each a step further along the way from
        where the hand is (:func:`~cutamp.optimization.ik.projection.gn_project_staged`)."""
        blocks = set(blocks)
        with torch.no_grad():
            table, targets = self.stance_table(particles), self.hand_targets(particles)
            names, arms, rows, fines = [], [], [], []
            for name, j in self.block_of.items():
                if j not in blocks or not self._holds_hand(name):
                    continue
                row = (particles[name].detach(), table[name], targets[j], self._objects_at[j](particles),
                       particles[chart_key(name)])
                fine = _finite_rows(row)
                if not fine.any():
                    continue
                first = fine.nonzero()[0]  # a batched solve cannot take a non-finite row: it takes a copy of one
                rows.append([torch.where(fine.view(-1, *[1] * (x.ndim - 1)), x, x[first]) for x in row])
                names.append(name), arms.append(self.groups[j][1].operator.metadata.arm), fines.append(fine)
            if names:
                q, stance, target, objects, heading = (torch.cat(x) for x in zip(*rows))
                new = gn_project_staged(self.world, q, target, arms, stance, iters, stages, movables=objects,
                                        heading=heading)
                for name, fine, q_new in zip(names, fines, new.split(len(fines[0]))):
                    _keep_finite(particles[name], torch.where(fine[:, None], q_new, particles[name]))
        self.project_constraints(particles, blocks)

    def rollout(self, particles: dict) -> Rollout:
        """:meth:`project_constraints` on every posture, then the arm skeleton's rollout (:attr:`rollout_fn`): what an
        evaluation outside the loop's Adam steps reads, and :func:`~cutamp.optimization.loop.plan_result.final_rows`.
        The loop's own step body calls the two itself, with the backward and :meth:`transfer_gradients` after them, and
        is recorded whole as a GPU graph."""
        self.project_constraints(particles)
        return self.rollout_fn(particles)

    def recorded(self) -> tuple[list, list]:
        """``(tensors, kinematics)``: what a recording of the cost on :attr:`rollout_fn`'s rollout reads beyond the
        particles, each at the address it had when recorded. The tensors are those a refresh or an evaluation writes in
        place (the local landing model, the checks' lines, the tests' verdict, the requirements' weights and violated
        flags) and the pair the plan starts on (``incoming``); the kinematics are the FK sites the rollout and the cost
        run, and the joint effort's own."""
        tensors = [self.tests_ok, self.incoming, *self.weights.weight.values(), *self.weights.violated.values()]
        # What the constraint projection and the gradient transfer read and write: each kept J and their constants.
        tensors += [*self.constraint_jac.values(), self.world.joint_limits]
        tensors += [pool for pool, _ in self.pools.values()]
        tensors += [pose for pose, _ in self.cost_function._movables.values()]
        for j in self.command_names:
            tensors += [self.local_model.relative[j], self.local_model.slope[j], self.local_model.at[j]]
            tensors += [self.checks[j][key] for key in ("value", "slope", "at", "weight")]
        sites = ["rollout", "com", "stepped_scene"]
        if self.cost_function.retract_info:
            sites.append("retract_motion")
        return tensors, [*(self.world.site_kinematics(site) for site in sites), self.world.segment_torques.kin,
                         self.world.kinematics_jac]

    def transfer_gradients(self, particles: dict) -> None:
        """The gradient decomposition and transfer (Eqs. 11 and 12), after the backward: each posture with a gradient
        and a kept ``J`` keeps the part of its gradient that moves neither its hand nor its feet
        (:func:`pose_constraints.decompose_gradient`), and its multipliers reach the commands through the local landing
        model's stances (:func:`pose_constraints.stance_transfer`) and, for a pick or place, the placements through its
        hand target (:func:`pose_constraints.target_transfer`): one gradient of their sum, added to the commands' and
        placements' gradients with entries that are not finite as zero."""
        mus = {}
        for name, jac in self.constraint_jac.items():
            grad = particles[name].grad
            if grad is not None:
                kept, mus[name] = pose_constraints.decompose_gradient(grad, jac)
                grad.copy_(kept)
        places = [op.arg("placement") for _, op in self.groups if op.operator.metadata.action_type == "place"]
        leaves = [particles[key] for key in (*self.command_names.values(), *places)
                  if particles[key].requires_grad and particles[key].grad is not None]
        if not mus or not leaves:
            return
        with torch.enable_grad():
            table, targets = self.stance_table(particles), self.hand_targets(particles)
            transfer = sum(pose_constraints.stance_transfer(mu, table[name]) for name, mu in mus.items())
            transfer = transfer + sum(pose_constraints.target_transfer(mu, targets[self.block_of[name]])
                                for name, mu in mus.items() if self._holds_hand(name))
            if not transfer.requires_grad:
                return
            grads = torch.autograd.grad(transfer, leaves, allow_unused=True)
        for leaf, grad in zip(leaves, grads):
            if grad is not None:
                leaf.grad.add_(grad.nan_to_num(0.0, posinf=0.0, neginf=0.0))

    def step(self, optimizer, params, particles: dict) -> None:
        """The Adam update, after the step body's :meth:`project_constraints`, backward and :meth:`transfer_gradients`:
        :func:`_finite_step`, then without a gradient each posture clamped to its local landing model stance's joint
        limits (:func:`stance_joint_limits`) and each placement put back on its support
        (:func:`project_supported_placement`); a row that would not be finite keeps its value."""
        _finite_step(optimizer, params)
        with torch.no_grad():
            table = self.stance_table(particles)
            for name in self.block_of:
                q = particles[name]
                lower, upper = stance_joint_limits(table[name].to(q), *self.world.joint_limits.to(q),
                                                   model=self.world.model, heading=particles[chart_key(name)])
                _keep_finite(q, q.clamp(lower, upper))
            for _, op in self.groups:
                if op.operator.metadata.action_type == "place":
                    pose = particles[op.arg("placement")]
                    _keep_finite(pose, project_supported_placement(pose, self.world.get_collision_spheres(op.arg("obj")),
                                                                   self.world.get_aabb(op.arg("surface"))))

    def __call__(self, rollout, particles: dict) -> dict:
        """The cost the Adam loop reads: the arm skeleton's cost (:class:`CostFunction`) on the local landing model's
        stances, its balance requirement as the barrier :func:`~cutamp.optimization.objective.balance.com_barrier`
        (nonzero from ``COM_INSIDE_MARGIN`` inside the region), the retracts' feet, the commands' rows, the last
        refresh's tests (read by the checker only), the lean-back limit (``NoLeanBack``), the step's checks on their
        straight lines in the commands (``StepChecks``) and, as the soft cost's only values, the preferences over the
        pick and place postures, each in its unit: side lean (:func:`side_lean`), off centre, joint effort
        (:func:`joint_effort`) and comfort (the metres each pick and place's hand target is outside the comfort region
        of its stance, :func:`cutamp.task_planning.comfort.outside`, summed, in ``UNIT_M``; ``outside`` has them per
        pick and place and ``comfort`` their whole units); beside them, detached, each particle's ``score`` (:func:`plan_score`: its worst side
        lean, off centre and forward lean, the stop rule's measure and the second key of the order a plan's valid rows
        are tried in, ``PlanRow.order``), its ``rank`` (:func:`plan_rank`), its worst ``effort`` and ``cost_at_start_weights``, the
        total with every requirement at its starting weight and the check lines at weight 1, which the stop rule's
        countdown reads before any particle is valid. Every requirement row carries its weight per particle
        (:class:`RequirementWeights`); the hand and feet rows weigh zero: they are held, not costs, and the checker
        still reads them."""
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
        charts = torch.stack([particles[chart_key(name)] for name in rollout["conf_params"]], 1)
        lean = side_lean(q, stances, self.world.model, heading=charts)
        distance = (rollout["com_xy"] - physical_support_centroid(stances, self.world.model.sole_box)).norm(dim=-1)
        effort = joint_effort(self.world, q, heading=charts)
        worst = distance.detach().amax(1)
        # Detached per posture, for final_rows' report: the stances, the CoM's distance to the centroid, the side
        # lean's sine, the forward lean and the joint effort.
        soft = cost["soft"] = {"type": "cost", "stances": stances.detach(), "distance": distance.detach(),
                               "lean": lean.detach(), "effort_per_posture": effort.detach()}
        soft["values"] = {"side_lean": (lean / UNIT_RAD).square().sum(1),
                          "off_centre": (distance / UNIT_M).sum(1),
                          "joint_effort": effort.sum(1)}
        tilt = lean.detach().abs().clamp(max=1).asin().amax(1)
        soft["rank"] = plan_rank(tilt, worst)
        bow = soft["bow"] = forward_lean(q.detach(), stances.detach(), self.world.model, heading=charts)
        soft["score"] = plan_score(tilt, worst, bow.abs().amax(1))
        # The lean's limit, for the checker: the worst backward lean past it over the particle's postures.
        cost[NoLeanBack.type] = {"type": "constraint",
                                 "values": {"lean_back": (-bow - GN_LEAN_BACK).clamp_min(0).amax(1)}}
        soft["effort"] = effort.detach().amax(1)
        # The worst pick or place posture's human posture cost: the first key the loop's record of valid plans
        # compares by (adam_loop._quality) and the motion stage orders a plan's rows by.
        soft["human"] = torch.stack(list(self.human_costs(particles, table).values()), 1).detach().amax(1)
        # The comfort preference: each pick and place's hand target against the comfort region of its stance, metres
        # outside it. A soft value like the others: no requirement and no check reads it.
        region = self.world.model.comfort
        targets = self.hand_targets(particles) if region is not None else None
        reach = []
        for j, (_, op) in enumerate(self.groups):
            if region is None:
                reach.append(com.new_zeros(len(com)))
                continue
            stance = table[op.arg("q")]
            target = targets[j].to(stance)
            reach.append(outside(region, op.operator.metadata.arm, in_stance(stance, target[:, :2, 3], xp=torch),
                                 target[:, 2, 3], xp=torch).to(com))
        reach = torch.stack(reach, 1)
        soft["outside"] = reach.detach()
        soft["values"]["comfort"] = (reach / UNIT_M).sum(1)
        soft["comfort"] = soft["values"]["comfort"].detach().floor()
        self.weights.apply(cost)
        # Without the comfort term: the loop's clock before any valid plan reads this total, and feet creeping toward
        # comfort are no progress to a plan.
        fixed = {name: value for name, value in soft["values"].items() if name != "comfort"}
        soft["cost_at_start_weights"] = self.weights.total_at_start(
            {**cost, "soft": {**soft, "values": fixed}, "StepChecks": {"type": "cost", "values": {"lines": at_one}}})
        return cost


def start_optimization(proposal, world, config, predictor, initial_state, checker, *, reducer, deadline=None,
                       lift_cut=False):
    """A skeleton through its three stages up to the Adam loop: the plan's structure (:class:`PlanOptimization`), its
    sampled starting values (:func:`cutamp.sampling.plan.sample_particles`: grasps, placements, step commands), and the
    starting pass on them (:meth:`PlanOptimization.start`). The grasp choice's records go to
    ``plan.stats["grasp_choice"]``; ``lift_cut``: the planner's try with the cut lifted. Returns the plan, ready for
    the loop."""
    plan = PlanOptimization(proposal, world, config, predictor, initial_state, checker, reducer=reducer)
    with torch.no_grad(), prediction_precision():
        sampled = sample_particles(proposal, world, config.num_particles, tol=IKTol.from_checker(checker),
                                   deadline=deadline, lift_cut=lift_cut)
        plan.settle(sampled.values, sampled.objects[0], sampled.held_before[0], deadline=deadline)
        plan.stats["grasp_choice"] = sampled.grasp_choice
        plan.start(sampled, deadline=deadline)
    return plan


def optimize_plan(proposal, world, config, cost_reducer, constraint_checker, *, initial_state, predictor, timer,
                        visualizer, deadline, lift_cut=False) -> PlanResult:
    """A plan through the Adam loop, with or without steps: its starting values, the loop with its
    refreshes, and the rows its last refresh passes, each with what the arm-motion check needs
    (``PlanRow.motion_inputs``; :func:`cutamp.motion.step_preview.check_arm_motion`). Without steps the feet stay where
    the robot stands, so the loop is the IK projection and Adam on the postures and placements. Every plan needs the
    stepping model (``predictor``), else ``unavailable``.

    ``diagnostics["adam"]`` holds the Adam steps run, their rate over the optimizer's call, the step the loop stopped
    early at (None: it did not) and the plan's ``stats``. A deadline that passes before the loop, or during it with no
    row passing, answers ``budget_exhausted``. ``lift_cut``: the planner's try with the cut lifted
    (:func:`start_optimization`)."""
    if predictor is None:
        return PlanResult([], None, "unavailable", "missing trained landing predictor")
    try:
        plan = start_optimization(proposal, world, config, predictor, initial_state, constraint_checker,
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
