"""The plan the Adam loop optimizes and the route that takes a proposal through it to judged rows."""

from collections.abc import Iterable
from dataclasses import replace
from time import monotonic

import torch

from cutamp.optimization.ik import pose_constraints
from cutamp.optimization.objective.cost_function import CostFunction
from cutamp.optimization.objective.judging import IKTol
from cutamp.optimization.ik.projection import GN_ITERS, GN_LEAN_BACK, GN_START_ITERS, GN_START_STAGES, gn_project_staged
from cutamp.stepping.landing_predictor import LandingState, nominal_landing_dynamics, prediction_precision
from cutamp.optimization.loop.adam_loop import _finite_step, run_adam_loop
from cutamp.sampling.plan import sample_particles
from cutamp.utils.plan_structure import walk_targets
from cutamp.optimization.loop.rollout import Rollout, RolloutFunction, movable_spheres_fn
from cutamp.problem.tamp_world import FK_SITES
from cutamp.utils.placement import project_supported_placement
from cutamp.optimization.objective.posture_lookup import PostureReference, _centre, likeness_cost, posture_reference
from cutamp.stepping.chart import chart_heading, chart_key, rechart
from cutamp.stepping.stance import UNIT_M, UNIT_RAD, into_chart, planar, stance_heading, stance_joint_limits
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
from cutamp.optimization.loop.step_refresh import LocalLandingModel, _each, command_rows, refresh_block, step_rows
from cutamp.sampling.steps import NoStartingPath, draw_step_paths
from cutamp.task_planning.comfort import in_stance, outside
from cutamp.stepping.step_validation import StepStateAdapter, finite_rows, validate_step_geometry
from cutamp.domain.constraints import NoLeanBack, StepCommand, StepTests
from cutamp.utils.common import check_deadline


def landing_constraint_rows(predictor, incoming, order, u, pred, model):
    """Each step's command, phase and stance checks as excess per unit."""
    before = incoming
    rows = {}
    for j, side in enumerate(order):
        prefix = f"step{j + 1}_"
        step = pred.steps[j]
        pair = step.achieved
        for key, value in step_rows(model, before, u[:, j], "LR".index(side), pair).items():
            rows[prefix + key] = value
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
        before = pair
    return rows


def _block_final(local_model, j, before, u):
    """Block ``j``'s final sole pair under ``local_model``, from the pair ``before`` at commands ``u``."""
    block = slice(j, j + 1)
    m = local_model
    one = LocalLandingModel(m.orders[block], m.relative[block], m.slope[block], m.at[block])
    return one.stances(before, [u])[1][0]


def _check_line(line, u):
    """``[n, K]``: a block's checks on their straight lines at its commands ``u``."""
    return line["value"] + torch.einsum("nkc,nc->nk", line["slope"], (u - line["at"]).reshape(len(u), -1))


CLEARANCE = 1e-6  # m and rad: the penetration depth the step geometry verdict accepts


def _clearances(check, n, sets, device):
    """``(valid, penetration)``: a block's geometry verdict on its own rows and its clearances on all ``sets`` copies,
    a copy checked only where its own row violates."""
    own = check(torch.arange(n, device=device))
    penetration = {name: value.repeat(sets) for name, value in own["penetration"].items()}
    violating = (torch.stack(tuple(own["penetration"].values()), 1) > CLEARANCE).any(1).nonzero().flatten()
    if len(violating) and sets > 1:
        rows = (torch.arange(1, sets, device=device)[:, None] * n + violating).flatten()
        ticks = [t[violating].repeat(sets - 1, 1) for t in own["peak_ticks"]]
        for name, value in check(rows, ticks)["penetration"].items():
            penetration[name][rows] = value
    return own["valid"], penetration


def _zero_unless(finite, state):
    """``state`` with the rows not ``finite`` set to zero."""
    return tuple(torch.where(finite.reshape(-1, *[1] * (t.ndim - 1)), t, 0) for t in state)


def _write(particles, key, value):
    """Store ``value`` under ``key``, as a copy for a new key and in place for an existing one."""
    if key not in particles:
        particles[key] = value.clone()
    else:
        particles[key].copy_(value)


def _keep_finite(value, new):
    """``value`` ``[n, ...]`` overwritten in place by ``new``, except the rows where ``new`` is not finite."""
    finite = new.reshape(len(new), -1).isfinite().all(1)
    value.copy_(torch.where(finite.view(-1, *[1] * (value.ndim - 1)), new, value))


def _into_stance(xy, stances):
    """World points ``xy`` ``[n, 2]`` as offsets in the frame of ``stances`` ``[n, 2, 3]`` that posture_lookup's
    ``to_stance`` uses: the origin at the stance's centre, x along its heading."""
    h = stance_heading(stances[..., 2].to(xy))
    return into_chart(torch.cat((xy, h[:, None]), -1), h)[:, :2] - _centre(stances).to(xy)


def _out_of_stance(offset, stances):
    """The world points of offsets ``offset`` ``[n, 2]`` in the frame of ``stances`` (:func:`_into_stance`'s inverse),
    differentiable in ``stances``."""
    h = stance_heading(stances[..., 2].to(offset))
    return into_chart(torch.cat((offset + _centre(stances).to(offset), h[:, None]), -1), -h)[:, :2]


class PlanOptimization:
    """A plan inside the Adam loop: its commands, postures and placements, and their refreshes, projections and cost."""

    def __init__(self, proposal, world, config, predictor, initial_state, checker, *, reducer):
        """Read the plan's structure from the skeleton, with no values until :meth:`start`."""
        self.world, self.config, self.predictor = world, config, predictor
        self.skeleton = list(proposal.skeleton)
        self.arm_skeleton = [op for op in self.skeleton if op.operator.metadata.action_type != "step"]
        self.groups, self.orders, self.command_names = proposal.groups, proposal.step_orders, proposal.command_names
        self.landing_confs = frozenset(step.arg("q_land") for steps, _ in self.groups for step in steps)
        self.rollout_fn = RolloutFunction(self.arm_skeleton, world)
        # Per pick or place, a function giving the objects' spheres at that posture.
        self._objects_at = [movable_spheres_fn(world, self.arm_skeleton, self.arm_skeleton.index(op))
                            for _, op in self.groups]
        self.adapter = StepStateAdapter(predictor, world.model)
        empty = [None] * len(self.groups)
        self.local_model = LocalLandingModel(self.orders, list(empty), list(empty), list(empty))
        self.last = {}
        self.weights = RequirementWeights(reducer, checker)
        # Per block with steps, its checks' straight lines in its commands and their weights.
        self.checks = {}
        self.stats = {}
        # Each constrained posture's J from its last constraint projection.
        self.constraint_jac = {}
        # Each pick, place and retract posture's block, and each block's retract.
        self.block_of, retract_of, block = {}, {}, -1
        for op in self.arm_skeleton:
            kind = op.operator.metadata.action_type
            if kind in ("pick", "place"):
                block += 1
                self.block_of[op.arg("q")] = block
            elif kind == "retract":
                self.block_of[op.arg("q_retract")] = block
                retract_of[block] = op.arg("q_retract")
        # The posture each block starts from: the start, else the block before's retract, last landing or start.
        self._start_of = ["left_q0"]
        for j, (steps, _) in enumerate(self.groups[:-1]):
            self._start_of.append(retract_of.get(j, steps[-1].arg("q_land") if steps else self._start_of[j]))

        self.cost_function = CostFunction(self.arm_skeleton, world)
        self._retract_of, self._initial_state = retract_of, initial_state
        self._first, self.incoming, self.particles, self.tests_ok = None, None, None, None
        # Each pick and place posture's reference as the last refresh looked it up, which the cost reads, its ``com``
        # held as an offset in its stance's frame so that the place rides the stance between refreshes.
        self.kept_references: dict[str, PostureReference] = {}

    def start(self, sampled, *, deadline=None):
        """Take the sampled values as the plan's particles, settle the feet the first step starts from, and run the
        starting pass and IK projection."""
        world, n, particles = self.world, self.config.num_particles, sampled.values
        observed = None
        d = nominal_landing_dynamics(self.predictor, n, world.model.step.lag)
        if self._initial_state is not None:
            full = self._initial_state
            observed = LandingState(tuple(x.expand(n, *x.shape[1:]) for x in full.tensors),
                                    full.dynamics.expand(n, *full.dynamics.shape[1:]), full.history_source)
            d = observed.dynamics
        self._dynamics = d
        check_deadline(deadline, "step refinement exceeded the planner deadline")
        self.incoming = planar(world.stance_soles).expand(n, -1, -1).clone()
        if self.groups[0][0]:  # the first step starts after the first block's hold
            rest, heading = particles["left_q0"], particles[chart_key("left_q0")]
            qd = (self.adapter.planner(observed.tensors[:6], heading=heading)[1] if observed is not None
                  else torch.zeros_like(rest))
            self._first = self.adapter.initialize(rest, d, qd, observed=observed, world=world,
                                                  object_poses=sampled.objects[0], held=sampled.held_before[0],
                                                  heading=heading)
            self.incoming = self.predictor.model.feet(self._first.state.tensors[:6])[0]
        ok = self._starting_pass(sampled, deadline)
        if self.command_names and not ok.any():
            ok = self._later_paths(sampled, deadline)
        self.tests_ok = ok
        # The starting IK projection, with more iterations in stages to bring each hand from its reference posture.
        self.project(particles, range(len(self.groups)), GN_START_ITERS, GN_START_STAGES)
        self._keep_references(particles)
        self.particles = particles

    def _starting_pass(self, sampled, deadline, slopes=True):
        """Run every block at the sampled commands and seed its postures, returning the step tests' pass ``[n]``."""
        particles, objects, held_before = sampled.values, sampled.objects, sampled.held_before
        n, like = self.config.num_particles, self.world.q_init
        ok, head, before = torch.ones(n, dtype=torch.bool, device=like.device), None, self.incoming
        for j, (steps, _) in enumerate(self.groups):
            check_deadline(deadline, "step refinement exceeded the planner deadline")
            seed = self._start_of[j]  # the posture the robot stands in before this block
            if steps:
                passed, before, head = self._run_block(j, particles, head, before, objects[j], held_before[j], slopes)
                ok &= passed
                seed = steps[-1].arg("q_land")
            self._start_postures(j, particles, before, held_before[j], seed)
        return ok

    def _later_paths(self, sampled, deadline):
        """Try the pool's later step paths until one passes the step tests, start each candidate on its best path and
        return the tests' pass, raising :class:`NoStartingPath` if no path passes."""
        particles, n, pool = sampled.values, self.config.num_particles, sampled.paths
        names = list(self.command_names.values())

        def excess(ok):
            total = sum(self.checks[j]["value"].clamp_min(0).sum(1) for j in self.command_names)
            return torch.where(ok | (total > 0), total, torch.inf)

        best, least = {name: particles[name].clone() for name in names}, excess(False)
        # ponytail: every path of the pool is tried before giving up, so thin the pool if hopeless plans cost too much.
        for first in range(n, len(pool), n):
            commands = draw_step_paths(self.orders, pool, n, least.device, deadline, first)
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
        for j, name in self.command_names.items():  # the best paths, with the landing model reset as on a first draw
            particles[name] = best[name]
            self.local_model.relative[j] = self.local_model.slope[j] = self.local_model.at[j] = None
        self.checks.clear()
        return self._starting_pass(sampled, deadline)

    def _start_postures(self, j, particles, before, held_before, seed):
        """Set block ``j``'s retract to ``seed``, recharted on the pair ``before`` and inside its joint limits, and its
        pick or place posture to the same except where its reference's posture is finite, which it starts at."""
        world, op = self.world, self.groups[j][1]
        arm, name, retract = op.operator.metadata.arm, op.arg("q"), self._retract_of.get(j)
        opposite = "right" if arm == "left" else "left"
        other = world.model.other_arm(arm)
        heading = chart_heading(before).to(particles[seed])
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
        reference = self.references(particles, {name: before})[name].posture
        _keep_finite(particles[name], reference.to(q).clamp(lower, upper))

    def _run_block(self, j, particles, head, before, objects, held, slopes=True):
        """Run block ``j``'s rollout and set its landings and checks, returning its tests' pass, the pair after it and
        its final head angles."""
        steps, order = self.groups[j][0], self.orders[j]
        if j == 0:
            start = self._first
        else:
            self.adapter.head = head
            # A later block starts right after an arm motion or an earlier landing, with no stand before.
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

        # The rows whose rollout stayed finite, the others zeroed so the landings and checks read finite states.
        finite = torch.stack([finite_rows(s.trajectory) & finite_rows(s.terminal.tensors[:6])
                              for s in copies.steps]).all(0)
        own = finite[:n]
        checked = replace(copies, steps=tuple(replace(s, trajectory=_zero_unless(finite, s.trajectory))
                                              for s in copies.steps))
        for k, step in enumerate(steps):
            landed = prediction.steps[k]
            # The landing's chart heading, zero for a diverged row.
            heading = torch.where(own, chart_heading(landed.achieved), 0).to(u)
            q_land = self.adapter.planner(_zero_unless(own, landed.terminal.tensors[:6]), heading=heading)[0]
            _write(particles, step.arg("q_land"), q_land)
            _write(particles, chart_key(step.arg("q_land")), heading)
            _write(particles, step.arg("sole_to"), landed.achieved[:, "LR".index(order[k])])
        self.last[j] = (start.state, refreshed.commands, prediction, start.preparation)
        feet = self.predictor.model.feet(start.state.tensors[:6])[0]
        rows = landing_constraint_rows(self.predictor, per_copy(feet), order, refreshed.copy_commands, copies,
                                       self.world.model)

        def check(chosen, ticks=None):
            # The step geometry of the chosen rollout rows, each in its own particle's scene.
            return validate_step_geometry(
                self.world, self.adapter, _each(checked, lambda x: x[chosen]),
                object_poses={name: per_copy(pose)[chosen] for name, pose in objects.items()},
                held={arm: (name, per_copy(pose)[chosen]) for arm, (name, pose) in held.items()}, ticks=ticks,
            )

        valid, penetration = _clearances(check, n, sets, u.device)
        passed = start.compatible & (torch.cat([v[:n].reshape(n, -1) for v in rows.values()], 1) <= 0).all(1)
        passed &= valid
        self._set_checks(j, rows, penetration, refreshed, finite)
        after = _block_final(self.local_model, j, before, u)
        head = prediction.terminal.tensors[4][:, self.adapter.columns]
        return passed & own, after, torch.where(own[:, None], head, 0)  # a diverged row hands on a zero head

    def _set_checks(self, j, rows, penetration, refreshed, finite):
        """Set ``checks[j]``, the straight lines and weights of block ``j``'s checks, from its refresh's rows and
        clearances."""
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
        if len(stacked) == n:  # without perturbed copies the slopes stay as they were
            value = stacked.nan_to_num(0.0, posinf=0.0, neginf=0.0)
            slope = old["slope"] if same else value.new_zeros(*value.shape, refreshed.commands[0].numel())
        else:
            value, slope = lines(stacked, n, refreshed.ticks_changed, finite)
        if same:
            weight = torch.where(value > 0, old["weight"] * GROWTH, old["weight"]).clamp_max(WEIGHT_CAP)
            for key, new in (("value", value), ("slope", slope), ("at", refreshed.commands), ("weight", weight)):
                old[key].copy_(new)  # in place, since the recorded Adam step reads these addresses
        else:
            self.checks[j] = {"names": names, "value": value, "slope": slope, "at": refreshed.commands.clone(),
                              "weight": torch.ones_like(value)}

    def refresh(self, particles: dict, slopes: bool = True) -> None:
        """Run every block at the particles' current values and project its postures onto its new stance, measuring
        slopes and running the IK projection only if ``slopes``, then look up the references the cost reads."""
        n = len(particles["left_q0"])
        with torch.no_grad(), prediction_precision():
            objects, _, held_before = self.targets(particles)
            ok, head, before = torch.ones(n, dtype=torch.bool, device=self.incoming.device), None, self.incoming
            for j, (steps, _) in enumerate(self.groups):
                if steps:  # else it stands on the pair before it
                    passed, before, head = self._run_block(j, particles, head, before, objects[j], held_before[j],
                                                           slopes)
                    ok &= passed
                self._rechart(particles, j)
                # One block per call, so the kinematics buffers keep the size the recorded Adam step replays on.
                if slopes:
                    self.project(particles, (j,))
                else:
                    self.project_constraints(particles, (j,))
            self.tests_ok.copy_(ok)  # in place, for the recorded Adam step
            self._keep_references(particles)
        self.weights.grow()

    def _rechart(self, particles: dict, j: int) -> None:
        """Rewrite block ``j``'s postures in place in the chart of the stance they now stand on."""
        with torch.no_grad():
            table = self.stance_table(particles)
            for name, block in self.block_of.items():
                if block == j:
                    old = particles[chart_key(name)]
                    new = chart_heading(table[name]).to(old)
                    new = torch.where(new.isfinite(), new, old)
                    particles[name].copy_(rechart(particles[name], old, new))
                    old.copy_(new)

    def variables(self, particles: dict) -> list[tuple[str, bool]]:
        """``(name, is a posture)`` per particle Adam moves: the pick, place and retract postures, placements and
        step commands."""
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
        """Posture name to the ``[n, 2, 3]`` sole pair it stands on under the local landing model."""
        return self._stances(particles)[0]

    def targets(self, values: dict):
        """``(objects, wrists, held_before)`` of ``values``, each placement as :meth:`step` left it on its support."""
        poses = {name: pose for name, (pose, _) in self.cost_function._movables.items()}
        return walk_targets(self.groups, self.world, len(values["left_q0"]), lambda op: values[op.arg("grasp")],
                            lambda op, g: values[op.arg("placement")], poses)

    def hand_targets(self, particles: dict) -> list[torch.Tensor]:
        """Per block, the hand's ``[n, 4, 4]`` target."""
        return self.targets(particles)[1]

    @torch.no_grad()
    def references(self, particles: dict, table: dict) -> dict[str, PostureReference]:
        """By name, the reference of each pick and place posture in ``table``: people's posture for its block's hand
        target on its stance in ``table``, in the posture's chart, the idle arm as the posture holds it. One lookup
        serves them all, its hand targets at FP32 as a refresh reads them, whatever the caller's precision."""
        names = [name for name in table if name in self.block_of and self._holds_hand(name)]
        if not names:
            return {}
        with prediction_precision():
            targets = self.hand_targets(particles)
            found = posture_reference(
                self.world, torch.cat([particles[name] for name in names]),
                torch.cat([targets[self.block_of[name]] for name in names]),
                [self.groups[self.block_of[name]][1].operator.metadata.arm for name in names],
                torch.cat([table[name] for name in names]),
                heading=torch.cat([particles[chart_key(name)] for name in names]))
        return dict(zip(names, (PostureReference(*rows) for rows in zip(*(x.chunk(len(names)) for x in found)))))

    def _keep_references(self, particles: dict) -> None:
        """Look every pick and place posture's reference up on its stance into ``kept_references``, its mass-centre
        place as an offset in the stance's frame, in place, since the recorded Adam step reads these addresses."""
        table = self.stance_table(particles)
        for name, found in self.references(particles, table).items():
            found = found._replace(com=_into_stance(found.com, table[name]))
            if name in self.kept_references:
                for kept, value in zip(self.kept_references[name], found):
                    kept.copy_(value)
            else:
                self.kept_references[name] = PostureReference(*(value.clone() for value in found))

    def reference_places(self, table: dict) -> dict[str, torch.Tensor]:
        """By name, each kept reference's mass-centre place, world x and y ``[n, 2]``: its offset in its stance's frame
        carried to the world by its stance in ``table``, so that a stance that moves between refreshes takes the place
        with it."""
        return {name: _out_of_stance(found.com, table[name]) for name, found in self.kept_references.items()}

    def human_costs(self, particles: dict, table: dict, references: dict | None = None) -> dict[str, torch.Tensor]:
        """Each pick and place posture's human posture cost ``[n]`` by name: its likeness to its reference in
        ``references``, by default :meth:`references` on ``table``."""
        references = self.references(particles, table) if references is None else references
        return {name: likeness_cost(particles[name], reference, self.world.model,
                                    self.groups[self.block_of[name]][1].operator.metadata.arm)
                for name, reference in references.items()}

    def _holds_hand(self, name):
        """Whether posture ``name`` is a pick or place rather than a retract."""
        return name == self.groups[self.block_of[name]][1].arg("q")

    def project_constraints(self, particles: dict, blocks: Iterable[int] | None = None) -> None:
        """Project every posture of ``blocks``, or of all blocks when None, onto its stance and hand target, keeping
        each Jacobian in ``constraint_jac``."""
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
        """Take the pick and place postures of ``blocks`` through the staged IK projection, then
        :meth:`project_constraints`."""
        blocks = set(blocks)
        with torch.no_grad():
            table, targets = self.stance_table(particles), self.hand_targets(particles)
            names, arms, rows, fines = [], [], [], []
            for name, j in self.block_of.items():
                if j not in blocks or not self._holds_hand(name):
                    continue
                row = (particles[name].detach(), table[name], targets[j], self._objects_at[j](particles),
                       particles[chart_key(name)])
                fine = finite_rows(row)
                if not fine.any():
                    continue
                first = fine.nonzero()[0]  # a finite row whose copy stands in for each non-finite one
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
        """Project every posture onto its constraints, then roll out the arm skeleton."""
        self.project_constraints(particles)
        return self.rollout_fn(particles)

    def recorded(self) -> tuple[list, list]:
        """``(tensors, kinematics)`` a recorded Adam step reads beyond the particles, for the graph's address guard."""
        tensors = [self.tests_ok, self.incoming, *self.weights.weight.values(), *self.weights.violated.values()]
        # The constraint projection's Jacobians and constants.
        tensors += [*self.constraint_jac.values(), self.world.joint_limits]
        tensors += [pose for pose, _ in self.cost_function._movables.values()]
        tensors += [value for found in self.kept_references.values() for value in found]
        for j in self.command_names:
            tensors += [self.local_model.relative[j], self.local_model.slope[j], self.local_model.at[j]]
            tensors += [self.checks[j][key] for key in ("value", "slope", "at", "weight")]
        return tensors, [*(self.world.site_kinematics(site) for site in FK_SITES), self.world.segment_torques.kin,
                         self.world.kinematics_jac]

    def transfer_gradients(self, particles: dict) -> None:
        """Hold each posture's idle arm, keep in its gradient only the part that moves neither its hand nor its feet,
        and pass the rest to the commands and placements."""
        mus = {}
        for name, jac in self.constraint_jac.items():
            grad = particles[name].grad
            if grad is not None:
                # The idle arm's gradient times zero, so a NaN there still holds its row in the Adam step.
                grad[:, self.world.model.other_arm(self.groups[self.block_of[name]][1].operator.metadata.arm)].mul_(0)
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
        """The Adam update, then each posture clamped to its stance's joint limits and each placement put on its
        support."""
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
        """The cost dict the Adam loop reads: requirements, step checks and preferences on the local landing model's
        stances, with the ranking keys in ``soft``."""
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
        charts = rollout["conf_headings"]
        # Each pick and place posture is measured against its reference as the last refresh looked it up (a lookup
        # cannot be recorded in the Adam step's CUDA graph). The mass-centre place rides the current stance, so the
        # off-centre term still places the feet; the likeness term has no slope on the stance.
        # ponytail: the reference posture itself is held where the refresh found it; carry it with its stance (a
        # rechart the CUDA graph can record) if stances come to move far between refreshes.
        refs, places = self.kept_references, self.reference_places(table)
        ref_q, ref_lean = (torch.stack([getattr(refs[name], key) for name in rollout["conf_params"]], 1)
                           for key in ("posture", "lean"))
        ref_com = torch.stack([places[name] for name in rollout["conf_params"]], 1)
        lean = side_lean(q, stances, self.world.model, heading=charts) - ref_lean.to(com)
        distance = (com - ref_com.to(com)).norm(dim=-1)
        with torch.no_grad():  # reported and a last tie-break; the loss prefers likeness to people's posture instead
            effort = joint_effort(self.world, q.detach(), heading=charts)
        likeness = self.human_costs(particles, table, refs)
        worst = distance.detach().amax(1)
        # Detached per-posture values for the final report.
        soft = cost["soft"] = {"type": "cost", "stances": stances.detach(), "distance": distance.detach(),
                               "lean": lean.detach(), "effort_per_posture": effort.detach()}
        soft["values"] = {"likeness": torch.stack(list(likeness.values()), 1).sum(1).to(com),
                          "off_centre": (distance / UNIT_M).sum(1)}
        tilt = lean.detach().abs().clamp(max=1).asin().amax(1)
        soft["rank"] = plan_rank(tilt, worst)
        # The forward lean from home's, for the checker's limit; the score reads it from the reference's.
        bow = soft["bow"] = forward_lean(q.detach(), stances.detach(), self.world.model, heading=charts)
        ref_bow = forward_lean(ref_q, stances.detach(), self.world.model, heading=charts).to(bow)
        soft["score"] = plan_score(tilt, worst, (bow - ref_bow).abs().amax(1))
        # The worst backward lean past the limit, for the checker.
        cost[NoLeanBack.type] = {"type": "constraint",
                                 "values": {"lean_back": (-bow - GN_LEAN_BACK).clamp_min(0).amax(1)}}
        soft["effort"] = effort.detach().amax(1)
        # The worst pick or place posture's human posture cost.
        human = soft["human_costs"] = {name: value.detach() for name, value in likeness.items()}
        soft["human"] = torch.stack(list(human.values()), 1).amax(1)
        # For the report: views of the kept tensors, which the next refresh rewrites, so a reader clones them.
        soft["reference_postures"] = {name: ref.posture for name, ref in refs.items()}
        # Metres each pick and place's hand target lies outside its stance's comfort region.
        region = self.world.model.comfort
        targets = self.hand_targets(particles)
        reach = []
        for j, (_, op) in enumerate(self.groups):
            stance = table[op.arg("q")]
            target = targets[j].to(stance)
            reach.append(outside(region, op.operator.metadata.arm, in_stance(stance, target[:, :2, 3], xp=torch),
                                 target[:, 2, 3], xp=torch).to(com))
        reach = torch.stack(reach, 1)
        soft["outside"] = reach.detach()
        soft["values"]["comfort"] = (reach / UNIT_M).sum(1)
        soft["comfort"] = soft["values"]["comfort"].detach().floor()
        self.weights.apply(cost)
        # The total at the starting weights without the comfort term, read by the early stop before any valid plan.
        fixed = {name: value for name, value in soft["values"].items() if name != "comfort"}
        soft["cost_at_start_weights"] = self.weights.total_at_start(
            {**cost, "soft": {**soft, "values": fixed}, "StepChecks": {"type": "cost", "values": {"lines": at_one}}})
        return cost


def start_optimization(proposal, world, config, predictor, initial_state, checker, *, reducer, deadline=None,
                       lift_cut=False):
    """Build ``proposal``'s plan, sample its starting values and run its starting pass, ready for the Adam loop."""
    plan = PlanOptimization(proposal, world, config, predictor, initial_state, checker, reducer=reducer)
    with torch.no_grad(), prediction_precision():
        sampled = sample_particles(proposal, world, config.num_particles, tol=IKTol.from_checker(checker),
                                   deadline=deadline, lift_cut=lift_cut)
        plan.stats["grasp_choice"] = sampled.grasp_choice
        plan.start(sampled, deadline=deadline)
    return plan


def optimize_plan(proposal, world, config, cost_reducer, constraint_checker, *, initial_state, predictor, timer,
                        visualizer, deadline, lift_cut=False) -> PlanResult:
    """Run ``proposal``'s plan through its starting pass, the Adam loop and the final judging into a
    :class:`PlanResult`."""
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
