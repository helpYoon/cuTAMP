"""The plan search's task, in the shape pyperplan's searches expect: an initial node, a goal test, successors and a
heuristic. A state is the symbolic facts and a set of stances: every sole pair the steps taken so far could have
produced, as drawn legal landings (:class:`cutamp.sampling.steps.StanceSet`). A step is an action like any other,
with one successor per foot, whose set is built from its parent's when the step leaves the queue. A pick or a place
is offered when the hand-reach map reaches its target from some stance of the set, and keeps every stance that
reaches. Its reach distance is the metres to its target from the nearest of them
(:func:`cutamp.task_planning.landing_options.reach_distance`), and its stretch what of that is beyond the robot's
comfort region (:class:`cutamp.robots.model.ComfortReach`, where people stop using the arm alone) at the target's
height; a reach with a stretch is long. A step costs 1, and a pick or a place costs its stretch over the metres of
reach one step is worth (:func:`cutamp.stepping.step_region.reach_per_step`): the steps the stretch would take, and
nothing for a reach inside the region. So the search takes a step where it shortens the stretches ahead by more than
it costs, and the feet take turns for as many steps as that holds. The steps before a pick or place number at most
what the longest reach then ahead is worth where they start (:meth:`StepTask.steps_worth`), so the search runs out. A
robot that cannot step is charged no reach. Every other action costs 0. Plans come out cheapest first; among those,
the ones with a map answer for every target, then the one with fewer long reaches, then the one whose long reaches
stretch least, then the one whose picking hands rest nearer their objects, then the one with the largest reach
margin: the stances its picks and places keep, on average.
"""

from dataclasses import dataclass, field
from functools import cache, cached_property
from itertools import takewhile
from math import ceil, inf
from statistics import fmean

import numpy as np
import torch

from cutamp.domain.t1_domain import all_t1_step_operators
from cutamp.sampling import steps
from cutamp.sampling.steps import StanceSet
from cutamp.stepping.step_region import reach_per_step
from cutamp.stepping.step_validation import foot_half_extents
from cutamp.task_planning.grounding import _Node, get_valid_ground_operators
from cutamp.task_planning.landing_options import TargetRegion, carried, reach_distance
from cutamp.task_planning.reachability import _rot, stance_frame

_FOOT = {"LeftStep": "L", "RightStep": "R"}


@dataclass(frozen=True, eq=False)
class SearchNode(_Node):
    """A state reached by a path of actions: ``state`` (the facts), ``parent`` and ``operator`` as in ``_Node``, and

    - ``g``: the cost so far, the steps taken plus each pick's and place's stretch in steps
      (:attr:`StepTask.step_m`);
    - ``long_reaches``: the picks and places on the path that no stance reaches from inside the comfort region;
    - ``stretch``: the metres beyond the region of those long reaches, summed;
    - ``stances``: the set of stances the steps so far could have produced, ``None`` on a step until it leaves the
      queue (:meth:`StepTask.successors` builds it then);
    - ``anchor``: the set at the last pick or place, or at the start;
    - ``history``: the picks, places and steps so far, by name;
    - ``approach``: per pick, the metres from the picking arm's resting palm, carried to each stance of the anchor of
      that pick, to its object, averaged over the anchor, summed over the picks;
    - ``missing_reach``: the hand map had no answer for some pick or place on the path;
    - ``target``, ``answered``, ``count``, ``reach_distance``: the target of the pick or place that led here, whether
      the map had an answer for it (a bool), the number of stances of the set it kept and the metres to the target from
      the nearest of them (:func:`cutamp.task_planning.landing_options.reach_distance`), else ``None``;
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
    stances: StanceSet | None = None
    anchor: StanceSet | None = None
    history: tuple = ()
    approach: float = 0.0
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
        stretch of those, then the nearer hands, then the largest reach margin. An unfinished node carries minus
        infinity there, so it leaves the queue before a finished plan it ties with, and every plan that ties is found
        before one of them is handed out."""
        return (self.missing_reach, self.long_reaches, self.stretch, self.approach, -self.margin)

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
    """Ignore facts which only record a unique binding (for example the latest T1 rest posture)."""
    return frozenset(atom for atom in state if atom.fluent.tells_states_apart)


class StepTask:
    """The task from ``world``'s initial facts and the feet ``incoming`` to its goal, over ``operators`` and
    ``step_operators`` (none for a robot that cannot step: then every set is the start's one stance), with ``options``
    (:class:`LandingOptions`, or :class:`StandingOptions` for a robot that cannot step) for the hand-reach map and the
    rule for a sole on a pick object. A step's set is drawn by the run's ``seed``
    (:func:`cutamp.sampling.steps.stepped`) and kept clear of the step's scene by the model's foot box,
    ``foot_half``."""

    def __init__(self, options, world, operators, incoming, *, seed, deadline=None,
                 step_operators=all_t1_step_operators):
        self.options, self.world, self.seed, self.deadline = options, world, seed, deadline
        self.operators = [*operators, *step_operators]
        self.steps = bool(step_operators)
        self.goal = world.goal_state
        start = StanceSet.start(torch.as_tensor(incoming, dtype=torch.float64))
        frame = stance_frame(start.pairs[0].numpy())
        # Each palm's resting position in the frame of the starting stance: it is carried with the feet.
        self.palms = {}
        for arm, position in world.arm_home_ee_world.items():
            xyz = position.detach().cpu().numpy().astype(float)
            self.palms[arm] = ((xyz[:2] - frame[:2]) @ _rot(-frame[2]), xyz[2])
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
        root = SearchNode(initial, None, None, stances=start, anchor=start)
        self.initial_node = self._scored(root)

    @cached_property
    def foot_half(self):
        """The half extents of the model's foot box, which the sets' landings keep clear of the scene. Read when the
        first step's set is built, so a search that never steps needs no step facts."""
        return torch.tensor(foot_half_extents(self.world.model), dtype=torch.float64)

    @cached_property
    def step_m(self):
        """The metres of reach one step is worth (:func:`cutamp.stepping.step_region.reach_per_step`): a pick or
        place is charged its stretch over this. People too step rather than lean (a metre leaned costs them
        about 11 walked: Rosenbaum 2012, as given in Rosenbaum, Gong & Potts 2014), but the rate here is what one of
        the robot's own steps covers. Read at the first charged reach, so a search that never charges one needs no
        step facts."""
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
        """The picks and places the goal still needs, as ``(target, pick)``: every object still to pick, with either
        arm, and every held object the goal wants on a surface, with the arm that holds it."""
        held = {a.name[: -len("Holding")].lower(): a.values[0] for a in state
                if a.name in ("LeftHolding", "RightHolding")}
        unpicked = {a.values[0] for a in state if a.name == "HasNotPickedUp"}
        targets = [(self.pick_target(arm, name), True)
                   for name in sorted(self.to_pick & unpicked) for arm in ("left", "right")]
        targets += [(self.place_target(arm, name, self.goal_surface[name]), False)
                    for arm, name in sorted(held.items()) if name in self.goal_surface]
        return targets

    def _allowed(self, node, target, pick):
        """:meth:`LandingOptions.allowed` of ``node``'s set for ``target``, ``(mask, answered)``, computed once per set
        and target."""
        if (target, pick) not in node.reach_tests:
            node.reach_tests[target, pick] = self.options.allowed(node.stances.pairs, target, pick)
        return node.reach_tests[target, pick]

    def steps_worth(self, node):
        """The most steps the picks and places next after ``node`` may have before them: per next target, its reach
        distance from the nearest stance of ``node``'s anchor (the set those steps start from) over the metres a step
        is worth, rounded up; the largest of those. More steps than that cost more than the whole reach they could
        save, stretch or not. A target whose reach has no length (no comfort region, or no box) counts each foot once.
        Nothing left to pick or place: 0."""
        pairs = node.anchor.pairs.numpy()
        everywhere, comfort = np.ones(len(pairs), dtype=bool), self.world.model.comfort
        distances = [reach_distance(pairs, target, everywhere, comfort) for target, _ in self.next_targets(node.state)]
        return max((len(_FOOT) if d is None else ceil(d / self.step_m) for d in distances), default=0)

    def _approach(self, anchor, arm, point):
        """The metres from ``arm``'s resting palm, carried to each stance of the set ``anchor``, to ``point``, averaged
        over the set."""
        local, z = self.palms[arm]
        xy = carried(anchor.pairs.numpy(), local)
        return float(np.linalg.norm(np.c_[xy, np.full(len(xy), z)] - point, axis=1).mean())

    def scene(self, state):
        """The foot scene of a step from ``state`` (:func:`cutamp.sampling.steps.foot_scene`): the statics and the
        movables not yet picked, at the poses the world has for them. A picked object is left out, as its pose once
        placed is not known before sampling."""
        unpicked = {a.values[0] for a in state if a.name == "HasNotPickedUp"}
        return self._foot_scene(frozenset(obj.name for obj in self.world.movables if obj.name not in unpicked))

    def _built(self, node):
        """``node``, a step without a set, with its set: its parent's, kept clear of the step's scene where this is the
        first step since a pick or place but not the plan's first (:func:`cutamp.sampling.steps.entering`), then
        stepped by its foot (:func:`cutamp.sampling.steps.stepped`). The step's number among the plan's steps seeds its
        draws, as in the sampler, which rebuilds the sets from the steps alone: a reach's charge does not count."""
        scene = self.scene(node.state)
        stances = node.parent.stances
        number = node.steps_taken - 1
        if number and node.history[-2] not in _FOOT.values():
            stances = steps.entering(stances, scene, self.foot_half)
        stances = steps.stepped(stances, node.history[-1], self.seed, number, scene, self.foot_half,
                                self.world.model)
        return _replace(node, stances=stances)

    def _scored(self, node):
        """``node`` with its duplicate key, the heuristic ``h`` and, when it completes the plan, its reach ``margin``
        (the mean of :meth:`SearchNode.reach_counts`: every pick and place counts, so a plan whose early pick hangs on
        one landing does not come first for a few more landings at its last place, and a mean, so a plan gains
        nothing by having more picks and places). ``h`` is 0 when some stance of
        its set is kept for some next target, when no target is left, or when its set is not built yet (a step's, so
        ``h`` never overestimates); else 1, since a step must come before any of them."""
        targets = self.next_targets(node.state)
        kept = node.stances is None or not targets or any(self._allowed(node, t, pick)[0].any() for t, pick in targets)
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
        :meth:`steps_worth`."""
        if node.stances is None:
            node = self._built(node)
        if not len(node.stances):
            return
        room = None  # whether one more step may follow, worked out at the first step that applies
        for op in sorted(get_valid_ground_operators(node, self.operators, deadline=self.deadline),
                         key=lambda op: op.name):
            meta = op.operator.metadata
            state = op.apply(node.state)
            if meta.action_type == "step":
                if room is None:
                    since = sum(1 for _ in takewhile(lambda name: name in _FOOT.values(), reversed(node.history)))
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
                mask, answered = self._allowed(node, target, pick)
                count = int(mask.sum())
                if not count:  # no stance of the set reaches the target, or every one has a sole on the object
                    continue
                distance = reach_distance(node.stances.pairs.numpy(), target, mask, comfort)
                stances = node.stances.keep(mask)
                approach = node.approach
                point = self.pick_point(name) if pick else None
                if point is not None:
                    approach += self._approach(node.anchor, meta.arm, point)
                stretch = 0.0
                if distance is not None:
                    stretch = max(distance - comfort.allowance(target.arm, target.center[2]), 0.0)
                long = stretch > 0.0
                # The stretch in steps. Without step actions there is no step for the charge to buy.
                reach = stretch / self.step_m if self.steps and long else 0.0
                surface = [op.arg("surface")] if meta.action_type == "place" else []
                label = ":".join((op.operator.name, name, *surface))
                # A reach test looks at each stance by itself, so the stances kept keep the answers they have.
                tests = {key: (other[mask], known) for key, (other, known) in node.reach_tests.items()}
                yield self._scored(_replace(
                    node, state=state, parent=node, operator=op, g=node.g + reach, stances=stances,
                    anchor=stances, long_reaches=node.long_reaches + long, stretch=node.stretch + stretch,
                    approach=approach, history=(*node.history, label),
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
