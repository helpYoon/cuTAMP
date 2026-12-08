"""The plan search's task, in the shape pyperplan's searches expect: an initial node, a goal test, successors and a
heuristic. A state is the symbolic facts and a set of stances: every sole pair the steps taken so far could have
produced, as drawn legal landings (:class:`cutamp.sampling.steps.CandidateStances`). A step is an action like any other,
with one successor per foot, whose set is built from its parent's when the step leaves the queue. A pick or a place
is offered when the hand-reach map reaches its target from some stance of the set, and keeps every stance that
reaches. Its reach distance is the metres to its target from the nearest of them
(:func:`cutamp.task_planning.reachability_tests.reach_distance`), and its stretch the metres its target is outside the
robot's comfort region (:class:`cutamp.robots.model.ComfortReach`: where people reach with the arm alone, ahead of
them, a waist turn included, and low down the spot they pick over) from the stance that has it nearest
(:func:`cutamp.task_planning.reachability_tests.outside_distances`); a reach with a stretch is long. Comfort is a
preference: a long reach is offered like any other. A step costs 1, and a pick or a place costs its stretch priced as
people price a lean (:data:`WALKED_PER_LEANED` metres walked a metre), over the metres of reach one step is worth
(:func:`cutamp.stepping.step_region.reach_per_step`), and nothing for a reach inside the region. The stretches are charged along one path: each stance of a set carries the
stretches of the picks and places on its own path of steps (a landing takes over the charge of the stance it stepped
from), and a plan costs its steps plus the charge of its cheapest stance, so a pick and the place after it are never
priced from two stances no one path joins. So the search takes a step where it shortens the stretches ahead by more
than it costs, and the feet take turns for as many steps as that holds. The steps before a pick or place number at most
what the longest reach then ahead is worth where they start (:meth:`StepTask.steps_worth`), so the search runs out.
Every other action costs 0. Plans come out cheapest first; among those,
the ones with a map answer for every target, then the one with fewer long reaches, then the one whose long reaches
stretch least, then the one whose picking hands rest nearer their objects, then the one with fewer idle steps (steps
before a pick the robot could already make in comfort from where they start: people fetch what is nearer first,
Rosenbaum, Gong & Potts 2014), then the one with the largest reach margin: the stances its picks and places keep, on
average.
"""

from dataclasses import dataclass, field
from functools import cache, cached_property
from itertools import takewhile
from math import ceil, inf
from statistics import fmean

import numpy as np
import torch

from cutamp.domain.domain import STEP_OPERATORS
from cutamp.sampling import steps
from cutamp.sampling.steps import CandidateStances
from cutamp.stepping.step_region import reach_per_step
from cutamp.stepping.step_validation import foot_half_extents, standing_body
from cutamp.task_planning.grounding import _Node, get_valid_ground_operators
from cutamp.task_planning.reachability_tests import (TargetRegion, carried, outside_distances, reach_distance,
                                                     reach_distances)
from cutamp.task_planning.reachability import yaw_rotation, stance_frame

_FOOT = {"LeftStep": "L", "RightStep": "R"}
#: The metres people walk rather than lean one metre to reach an object: their choices between walking and reaching
#: paths are predicted with a lean costing 11 times a walk of the same length (Rosenbaum 2012, Psychological Science,
#: as given in Rosenbaum, Gong & Potts 2014). A step pays once it takes more than ``step_m / 11`` of stretch off.
WALKED_PER_LEANED = 11.0


@dataclass(frozen=True, eq=False)
class SearchNode(_Node):
    """A state reached by a path of actions: ``state`` (the facts), ``parent`` and ``operator`` as in ``_Node``, and

    - ``g``: the cost so far, the steps taken plus the charge of the cheapest stance of its set
      (``stances.charge``: the stretches of the picks and places on that stance's own path) in steps
      (:attr:`StepTask.step_m`); on a step, its parent's plus 1, which is at most that (a landing takes over a charge);
    - ``long_reaches``: the picks and places on the path that no stance reaches from inside the comfort region;
    - ``stretch``: the metres beyond the region of those long reaches, summed;
    - ``stances``: the set of stances the steps so far could have produced, ``None`` on a step until it leaves the
      queue (:meth:`StepTask.successors` builds it then);
    - ``origin``: the candidate stances at the last pick or place, or at the start: where the next steps start;
    - ``history``: the picks, places and steps so far, by name;
    - ``approach``: per pick, the metres from the picking arm's resting palm, carried to each stance of the origin of
      that pick, to its object, averaged over the origin, summed over the picks;
    - ``idle_steps``: the steps taken before picks that needed none: per pick whose object every stance of the origin
      of its steps reaches from inside the comfort region, the steps from that origin to the pick, summed (a hand
      without a map counts as reaching, as it does for the pick itself; without a comfort region nothing counts);
    - ``missing_reach``: the hand map had no answer for some pick or place on the path;
    - ``target``, ``answered``, ``count``, ``reach_distance``: the target of the pick or place that led here, whether
      the map had an answer for it (a bool), the number of stances of the set it kept and the metres to the target from
      the nearest of them (:func:`cutamp.task_planning.reachability_tests.reach_distance`), else ``None``;
    - ``h``: the heuristic, as ``StepTask`` sets it;
    - ``margin``: on a node that completes the plan, the mean number of stances its picks and places kept (the
      plan's reach margin); ``inf`` on every other node;
    - ``reach_tests``: the reach tests of ``stances`` by target, computed once and shared by the nodes that carry the
      set; a pick or place hands on the answers for the stances it keeps, and :func:`_replace` starts it empty for
      a step's set.
    """

    g: float = 0
    long_reaches: int = 0
    stretch: float = 0.0
    stances: CandidateStances | None = None
    origin: CandidateStances | None = None
    history: tuple = ()
    approach: float = 0.0
    idle_steps: int = 0
    missing_reach: bool = False
    target: TargetRegion | None = None
    answered: bool | None = None
    count: int | None = None
    reach_distance: float | None = None
    h: float = 0.0
    margin: float = inf
    key: tuple = field(default=(), repr=False)
    reach_tests: dict = field(default_factory=dict, repr=False)

    @property
    def after(self):
        """What orders nodes of equal cost: no missing map answer first, then fewer long reaches, then the smaller
        stretch of those, then the nearer hands, then fewer idle steps, then the largest reach margin. An unfinished
        node carries minus infinity there, so it leaves the queue before a finished plan it ties with, and every plan
        that ties is found before one of them is handed out (no key before the margin falls along a path)."""
        return (self.missing_reach, self.long_reaches, self.stretch, self.approach, self.idle_steps, -self.margin)

    @property
    def steps_taken(self):
        return sum(name in _FOOT.values() for name in self.history)

    def _actions(self):
        """The nodes of the path from the start, in order."""
        path, node = [], self
        while node.parent is not None:
            path.append(node)
            node = node.parent
        return reversed(path)

    def foot_orders(self):
        """Per pick or place on the path: the feet that step since the previous one, in order (``none`` for none)."""
        orders, order = [], ""
        for node in self._actions():
            if node.operator.operator.metadata.action_type == "step":
                order += _FOOT[node.operator.operator.name]
            elif node.target is not None:
                orders.append(order or "none")
                order = ""
        return tuple(orders)

    def reach_answers(self):
        """Per pick or place on the path: whether the map had an answer for its target (where it had, it reached the
        target)."""
        return tuple(node.answered for node in self._actions() if node.target is not None)

    def reach_counts(self):
        """Per pick or place on the path: how many stances of the set it kept."""
        return tuple(node.count for node in self._actions() if node.target is not None)

    def reach_distances(self):
        """Per pick or place on the path: the metres to its target (``reach_distance``)."""
        return tuple(node.reach_distance for node in self._actions() if node.target is not None)

    def targets(self):
        """The target of each pick and place on the path, in order."""
        return tuple(node.target for node in self._actions() if node.target is not None)


def _search_key(state):
    """Ignore facts which only record a unique binding (for example the latest standing posture, ``StandingAt``)."""
    return frozenset(atom for atom in state if atom.fluent.tells_states_apart)


class StepTask:
    """The task from ``world``'s initial facts and the feet ``incoming`` to its goal, over ``operators`` and the step
    operators, with ``options`` (:class:`ReachabilityTests`) for the hand-reach map. A step's set is drawn by the
    run's ``seed`` (:func:`cutamp.sampling.steps.stepped`) and kept clear of the step's scene by the model's foot box,
    ``foot_half``, and by the standing robot's legs and trunk, ``body``."""

    def __init__(self, options, world, operators, incoming, *, seed, deadline=None):
        self.options, self.world, self.seed, self.deadline = options, world, seed, deadline
        self.operators = [*operators, *STEP_OPERATORS]
        self.goal = world.goal_state
        start = CandidateStances.start(torch.as_tensor(incoming, dtype=torch.float64))
        frame = stance_frame(start.pairs[0].numpy())
        # Each palm's resting position in the frame of the starting stance: it is carried with the feet.
        self.palms = {}
        for arm, position in world.arm_home_ee_world.items():
            xyz = position.detach().cpu().numpy().astype(float)
            self.palms[arm] = ((xyz[:2] - frame[:2]) @ yaw_rotation(-frame[2]), xyz[2])
        initial = world.initial_state
        unpicked = {a.values[0] for a in initial if a.name == "HasNotPickedUp"}
        #: The objects the goal needs picked, and where the goal wants each one placed.
        self.to_pick = unpicked & {a.values[0] for a in self.goal - initial
                                   if a.name in ("On", "LeftHolding", "RightHolding")}
        self.goal_surface = {a.values[0]: a.values[1] for a in self.goal if a.name == "On"}
        self.pick_target = cache(self._pick_target)
        self.place_target = cache(self._place_target)
        self.pick_point = cache(self._pick_point)
        self._foot_scene = cache(lambda skip: steps.foot_scene(world, {}, {}, 1, skip=skip))
        root = SearchNode(initial, None, None, stances=start, origin=start)
        self.initial_node = self._scored(root)

    @cached_property
    def foot_half(self):
        """The half extents of the model's foot box, which the sets' landings keep clear of the scene. Read when the
        first step's set is built, so a search that never steps needs no step facts."""
        return torch.tensor(foot_half_extents(self.world.model), dtype=torch.float64)

    @cached_property
    def body(self):
        """The standing robot's leg and trunk spheres in the stance frame
        (:func:`cutamp.stepping.step_validation.standing_body`), which the sets' landings keep clear of the scene as
        well. Read when the first step's set is built."""
        return standing_body(self.world.model, self.world.kinematics, self.initial_node.stances.pairs[0])

    @cached_property
    def step_m(self):
        """The metres of reach one step is worth (:func:`cutamp.stepping.step_region.reach_per_step`): a pick or
        place is charged :data:`WALKED_PER_LEANED` times its stretch over this. Read at the first charged reach, so a
        search that never charges one needs no step facts."""
        return reach_per_step(self.world.model)

    # ---------------------------------------------------------------- targets and reach
    def _pick_target(self, arm, name):
        return TargetRegion.pick(arm, self.world.get_object(name))

    def _place_target(self, arm, name, surface):
        return TargetRegion.place(arm, self.world.get_object(name), self.world.get_object(surface))

    def _pick_point(self, name):
        """The point a pick's approach is measured to: the object's box centre, else its origin, else ``None``."""
        obj = self.world.get_object(name)
        point = self.pick_target("left", name).center
        if point is None and getattr(obj, "pose", None) is not None:
            point = tuple(obj.pose[:3])
        return point

    def next_targets(self, state):
        """The pick and place targets the goal still needs: every object still to pick, with either arm, and every held
        object the goal wants on a surface, with the arm that holds it."""
        held = {a.name[: -len("Holding")].lower(): a.values[0] for a in state
                if a.name in ("LeftHolding", "RightHolding")}
        unpicked = {a.values[0] for a in state if a.name == "HasNotPickedUp"}
        targets = [self.pick_target(arm, name) for name in sorted(self.to_pick & unpicked) for arm in ("left", "right")]
        targets += [self.place_target(arm, name, self.goal_surface[name])
                    for arm, name in sorted(held.items()) if name in self.goal_surface]
        return targets

    def _allowed(self, node, target):
        """:meth:`ReachabilityTests.allowed` of ``node``'s set for ``target``, ``(mask, answered)``, computed once per
        set and target."""
        if target not in node.reach_tests:
            node.reach_tests[target] = self.options.allowed(node.stances.pairs, target)
        return node.reach_tests[target]

    def steps_worth(self, node):
        """The most steps the picks and places next after ``node`` may have before them: per next target, its reach
        distance from the nearest stance of ``node``'s origin (the set those steps start from) over the metres a step
        is worth, rounded up; the largest of those: the steps that carry the comfort region's nearest centre onto the
        target. More cannot bring it nearer. A target whose reach has no length (no comfort region, or no box) counts each foot once,
        and so at least does one the hand reaches from no stance of ``node``'s set: only steps bring it in reach.
        Nothing left to pick or place: 0."""
        pairs = node.origin.pairs.numpy()
        everywhere, comfort = np.ones(len(pairs), dtype=bool), self.world.model.comfort
        worth = 0
        for target in self.next_targets(node.state):
            d = reach_distance(pairs, target, everywhere, comfort)
            steps = len(_FOOT) if d is None else ceil(d / self.step_m - 1e-9)  # a centre on the target: 0, to rounding
            if not self._allowed(node, target)[0].any():
                steps = max(steps, len(_FOOT))
            worth = max(worth, steps)
        return worth

    def _approach(self, origin, arm, point):
        """The metres from ``arm``'s resting palm, carried to each stance of the set ``origin``, to ``point``, averaged
        over the set."""
        local, z = self.palms[arm]
        xy = carried(origin.pairs.numpy(), local)
        return float(np.linalg.norm(np.c_[xy, np.full(len(xy), z)] - point, axis=1).mean())

    def scene(self, state):
        """The foot scene of a step from ``state`` (:func:`cutamp.sampling.steps.foot_scene`): the statics and the
        movables not yet picked, at the poses the world has for them. A picked object is left out, as its pose once
        placed is not known before sampling."""
        return self._foot_scene(self._picked(state))

    def _picked(self, state):
        """The movables ``state`` has picked up: a step's scene is without them."""
        unpicked = {a.values[0] for a in state if a.name == "HasNotPickedUp"}
        return frozenset(obj.name for obj in self.world.movables if obj.name not in unpicked)

    def _built(self, node):
        """``node``, a step without a set, with its set: its parent's, kept clear of the step's scene where this is the
        first step since a pick or place but not the plan's first (:func:`cutamp.sampling.steps.entering`), then
        stepped by its foot (:func:`cutamp.sampling.steps.stepped`), where a landing is kept only with the foot and the
        standing :attr:`body` clear of the scene. The step's number among the plan's steps seeds its
        draws: a reach's charge does not count."""
        scene = self.scene(node.state)
        stances = node.parent.stances
        number = node.steps_taken - 1
        if number and node.history[-2] not in _FOOT.values():
            stances = steps.entering(stances, scene, self.foot_half)
        body = None if self.body is None else (self.body, self.world, self._picked(node.state))
        stances = steps.stepped(stances, node.history[-1], self.seed, number, scene, self.foot_half,
                                self.world.model, body, device=getattr(self.world, "device", "cpu"))
        return _replace(node, stances=stances)

    def _scored(self, node):
        """``node`` with its duplicate key, the heuristic ``h`` and, when it completes the plan, its reach ``margin``
        (the mean of :meth:`SearchNode.reach_counts`: every pick and place counts, so a plan whose early pick hangs on
        one landing does not come first for a few more landings at its last place, and a mean, so a plan gains
        nothing by having more picks and places). ``h`` is 0 when some stance of
        its set is kept for some next target, when no target is left, or when its set is not built yet (a step's, so
        ``h`` never overestimates); else 1, since a step must come before any of them."""
        targets = self.next_targets(node.state)
        kept = node.stances is None or not targets or any(self._allowed(node, t)[0].any() for t in targets)
        return _replace(node, h=0.0 if kept else 1.0, key=(_search_key(node.state), node.history),
                        margin=fmean(node.reach_counts() or (1,)) if self.goal_reached(node) else inf)

    # ---------------------------------------------------------------- the task
    def goal_reached(self, node):
        return self.goal.issubset(node.state)

    def heuristic(self, node):
        return node.h

    def successors(self, node):
        """Every action applicable in ``node``, as the node it leads to. A step's set is built first; a step whose set
        is empty has none. A step is offered while the steps since the last pick or place number fewer than
        :meth:`steps_worth`. A pick or a place charges each stance it keeps the stretch from that stance, and costs
        what the cheapest stance has then been charged. Steps between a pick and its place are ordinary: a path's pick
        is charged where it stood when it picked, its place where it stands after its later steps. A pick counts the
        steps since the last pick or place as idle where every stance they started from (``node.origin``) already
        reached its object from inside the comfort region."""
        if node.stances is None:
            node = self._built(node)
        if not len(node.stances):
            return
        since = sum(1 for _ in takewhile(lambda name: name in _FOOT.values(), reversed(node.history)))
        room = None  # whether one more step may follow, worked out at the first step that applies
        for op in sorted(get_valid_ground_operators(node, self.operators, deadline=self.deadline),
                         key=lambda op: op.name):
            meta = op.operator.metadata
            state = op.apply(node.state)
            if meta.action_type == "step":
                if room is None:
                    room = since < self.steps_worth(node)
                if not room:
                    continue
                side = _FOOT[op.operator.name]
                yield self._scored(_replace(
                    node, state=state, parent=node, operator=op, g=node.g + 1, stances=None,
                    history=(*node.history, side), target=None, answered=None, count=None, reach_distance=None))
            elif meta.is_actionable:
                name, pick = op.arg("obj"), meta.action_type == "pick"
                if pick:
                    target = self.pick_target(meta.arm, name)
                else:
                    target = self.place_target(meta.arm, name, op.arg("surface"))
                comfort = self.world.model.comfort
                mask, answered = self._allowed(node, target)
                count = int(mask.sum())
                if not count:  # no stance of the set reaches the target
                    continue
                pairs = node.stances.pairs.numpy()
                distances, charges = reach_distances(pairs, target, comfort), outside_distances(pairs, target, comfort)
                distance = None if distances is None else float(distances[mask].min())
                stances = node.stances.keep(mask)
                approach = node.approach
                point = self.pick_point(name) if pick else None
                if point is not None:
                    approach += self._approach(node.origin, meta.arm, point)
                stretch = 0.0
                if charges is not None:
                    stretch = float(charges[mask].min())
                    stances = stances.charged(charges[mask])
                long = stretch > 0.0
                idle = node.idle_steps
                if pick and since:
                    start = node.origin.pairs
                    outside = outside_distances(start.numpy(), target, comfort)
                    if outside is not None and (outside <= 0).all() and self.options.allowed(start, target)[0].all():
                        idle += since
                g = node.steps_taken + WALKED_PER_LEANED * float(stances.charge.min()) / self.step_m  # cheapest path
                surface = [op.arg("surface")] if meta.action_type == "place" else []
                label = ":".join((op.operator.name, name, *surface))
                # A reach test looks at each stance by itself, so the stances kept keep the answers they have.
                tests = {key: (other[mask], known) for key, (other, known) in node.reach_tests.items()}
                yield self._scored(_replace(
                    node, state=state, parent=node, operator=op, g=g, stances=stances,
                    origin=stances, long_reaches=node.long_reaches + long, stretch=node.stretch + stretch,
                    approach=approach, idle_steps=idle, history=(*node.history, label),
                    missing_reach=node.missing_reach or not answered, target=target, answered=answered, count=count,
                    reach_distance=distance, reach_tests=tests))
            else:
                yield self._scored(_replace(node, state=state, parent=node, operator=op, target=None, answered=None,
                                            count=None, reach_distance=None))


def _replace(node, **changes):
    """A copy of ``node`` with ``changes``. A change of ``stances`` starts the copy's memo of reach tests empty unless
    ``changes`` has it; any other copy shares ``node``'s."""
    values = {name: getattr(node, name) for name in node.__dataclass_fields__}
    if "stances" in changes:
        values["reach_tests"] = {}
    values.update(changes)
    return SearchNode(**values)
