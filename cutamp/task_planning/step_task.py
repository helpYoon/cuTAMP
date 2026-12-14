"""The plan search's A* task, whose states carry the symbolic facts and the stances the steps so far could give."""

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
from cutamp.stepping.step_validation import standing_body
from cutamp.task_planning.grounding import _Node, get_valid_ground_operators
from cutamp.task_planning.comfort import in_stance
from cutamp.task_planning.reachability_tests import TargetRegion, carried, outside_distances, reach_distance

_FOOT = {"LeftStep": "L", "RightStep": "R"}  # the foot letter of each step operator
#: The metres people walk rather than lean one metre to reach an object, from Rosenbaum (2012, Psychological Science).
WALKED_PER_LEANED = 11.0


@dataclass(frozen=True, eq=False)
class SearchNode(_Node):
    """A search state: the facts and stances a path of actions reaches, with the path's costs and tie-breaks."""

    g: float = 0  # the steps taken plus the cheapest stance's charge, in steps
    long_reaches: int = 0  # the picks and places on the path that no stance reaches inside the comfort region
    stretch: float = 0.0  # the summed metres beyond the comfort region of those long reaches
    stances: CandidateStances | None = None  # the stances the steps so far could give, None on an unexpanded step
    origin: CandidateStances | None = None  # the stances at the last pick or place, or at the start
    history: tuple = ()  # the names of the picks, places and steps so far
    approach: float = 0.0  # per pick, the mean metres from the resting palm at each origin stance to the object, summed
    idle_steps: int = 0  # the steps taken before picks that every origin stance already reached in comfort
    missing_reach: bool = False  # whether the hand map had no answer for some pick or place on the path
    target: TargetRegion | None = None  # the target of the pick or place that led here, else None
    answered: bool | None = None  # whether the hand map had an answer for that target
    count: int | None = None  # how many stances of the set that pick or place kept
    reach_distance: float | None = None  # the metres to that target from the nearest kept stance
    h: float = 0.0  # the heuristic
    margin: float = inf  # on a finished plan, the mean number of stances its picks and places kept, else inf
    key: tuple = field(default=(), repr=False)  # the search state's identity for A*
    reach_tests: dict = field(default_factory=dict, repr=False)  # the memo of ``stances``'s reach tests by target

    @property
    def after(self):
        """The tie-break among nodes of equal cost: no missing map answer, fewer long reaches, less stretch, nearer
        hands, fewer idle steps, then the largest reach margin."""
        return (self.missing_reach, self.long_reaches, self.stretch, self.approach, self.idle_steps, -self.margin)

    @property
    def steps_taken(self):
        return sum(name in _FOOT.values() for name in self.history)

    def foot_orders(self):
        """Per pick or place on the path, the feet that stepped since the previous one, or ``none``."""
        orders, order = [], ""
        for node in self._actions():
            if node.operator.operator.metadata.action_type == "step":
                order += _FOOT[node.operator.operator.name]
            elif node.target is not None:
                orders.append(order or "none")
                order = ""
        return tuple(orders)

    def reach_answers(self):
        """Per pick or place on the path, whether the hand map had an answer for its target."""
        return tuple(node.answered for node in self._actions() if node.target is not None)

    def reach_counts(self):
        """Per pick or place on the path, how many stances of the set it kept."""
        return tuple(node.count for node in self._actions() if node.target is not None)

    def reach_distances(self):
        """Per pick or place on the path, the metres to its target from the nearest kept stance."""
        return tuple(node.reach_distance for node in self._actions() if node.target is not None)


def _unpicked(state):
    """The objects ``state`` has not picked up yet."""
    return {a.values[0] for a in state if a.name == "HasNotPickedUp"}


def _search_key(state):
    """The facts of ``state`` that tell search states apart."""
    return frozenset(atom for atom in state if atom.fluent.tells_states_apart)


class StepTask:
    """The A* task from ``world``'s initial facts and the feet ``incoming`` to its goal, over ``operators`` and the
    step operators."""

    def __init__(self, options, world, operators, incoming, *, seed, deadline=None):
        self.options, self.world, self.seed, self.deadline = options, world, seed, deadline
        self.operators = [*operators, *STEP_OPERATORS]
        self.goal = world.goal_state
        start = CandidateStances.start(torch.as_tensor(incoming, dtype=torch.float64))
        # each arm's resting palm in the starting stance frame, as ``(xy, z)``
        self.palms = {}
        for arm, position in world.arm_home_ee_world.items():
            xyz = position.detach().cpu().numpy().astype(float)
            self.palms[arm] = (in_stance(start.pairs[0].numpy(), xyz[:2]), xyz[2])
        initial = world.initial_state
        #: The objects the goal needs picked.
        self.to_pick = _unpicked(initial) & {a.values[0] for a in self.goal - initial
                                   if a.name in ("On", "LeftHolding", "RightHolding")}
        #: The surface the goal wants each object on.
        self.goal_surface = {a.values[0]: a.values[1] for a in self.goal if a.name == "On"}
        self.pick_target = cache(self._pick_target)
        self.place_target = cache(self._place_target)
        self.pick_point = cache(self._pick_point)
        self._foot_scene = cache(lambda skip: steps.foot_scene(world, skip=skip))
        root = SearchNode(initial, None, None, stances=start, origin=start)
        self.initial_node = self._scored(root)

    @cached_property
    def body(self):
        """The standing robot's leg and trunk spheres in the stance frame, which landings keep clear of the scene."""
        return standing_body(self.world.model, self.world.kinematics, self.initial_node.stances.pairs[0])

    @cached_property
    def step_m(self):
        """The metres of reach one step is worth."""
        return reach_per_step(self.world.model)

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
        """The pick targets of the objects still to pick, with either arm, and the place targets of the held objects
        the goal wants on a surface."""
        held = {a.name[: -len("Holding")].lower(): a.values[0] for a in state
                if a.name in ("LeftHolding", "RightHolding")}
        targets = [self.pick_target(arm, name) for name in sorted(self.to_pick & _unpicked(state))
                   for arm in ("left", "right")]
        targets += [self.place_target(arm, name, self.goal_surface[name])
                    for arm, name in sorted(held.items()) if name in self.goal_surface]
        return targets

    def _allowed(self, node, target):
        """:meth:`ReachabilityTests.allowed` of ``node``'s set for ``target``, computed once per set and target."""
        if target not in node.reach_tests:
            node.reach_tests[target] = self.options.allowed(node.stances.pairs, target)
        return node.reach_tests[target]

    def steps_worth(self, node):
        """The most steps the next pick or place after ``node`` may have before it: the largest, over the next
        targets, of the steps that bring the comfort region's nearest centre onto the target."""
        pairs = node.origin.pairs.numpy()
        everywhere, comfort = np.ones(len(pairs), dtype=bool), self.world.model.comfort
        worth = 0
        for target in self.next_targets(node.state):
            d = reach_distance(pairs, target, everywhere, comfort)
            steps = len(_FOOT) if d is None else ceil(d / self.step_m - 1e-9)  # 0 for a centre on the target
            if not self._allowed(node, target)[0].any():
                steps = max(steps, len(_FOOT))
            worth = max(worth, steps)
        return worth

    def _approach(self, origin, arm, point):
        """The mean metres from ``arm``'s resting palm, carried to each stance of ``origin``, to ``point``."""
        local, z = self.palms[arm]
        xy = carried(origin.pairs.numpy(), local)
        return float(np.linalg.norm(np.c_[xy, np.full(len(xy), z)] - point, axis=1).mean())

    def scene(self, state):
        """The foot scene of a step from ``state``, without the objects already picked."""
        return self._foot_scene(self._picked(state))

    def _picked(self, state):
        """The movables ``state`` has picked up."""
        unpicked = _unpicked(state)
        return frozenset(obj.name for obj in self.world.movables if obj.name not in unpicked)

    def _built(self, node):
        """``node``, an unexpanded step, with its set: its parent's, cleared of the scene and stepped by its foot."""
        scene = self.scene(node.state)
        stances = node.parent.stances
        number = node.steps_taken - 1
        if number and node.history[-2] not in _FOOT.values():
            stances = steps.entering(stances, scene, self.world.model)
        body = None if self.body is None else (self.body, self.world, self._picked(node.state))
        stances = steps.stepped(stances, node.history[-1], self.seed, number, scene, self.world.model, body,
                                device=getattr(self.world, "device", "cpu"))
        return _replace(node, stances=stances)

    def _scored(self, node):
        """``node`` with its duplicate key, its heuristic ``h`` and, on a finished plan, its reach ``margin``."""
        targets = self.next_targets(node.state)
        # a step must come first only where no stance of a built set reaches a next target
        kept = node.stances is None or not targets or any(self._allowed(node, t)[0].any() for t in targets)
        return _replace(node, h=0.0 if kept else 1.0, key=(_search_key(node.state), node.history),
                        margin=fmean(node.reach_counts() or (1,)) if self.goal_reached(node) else inf)

    def goal_reached(self, node):
        return self.goal.issubset(node.state)

    def heuristic(self, node):
        return node.h

    def successors(self, node):
        """Every action applicable in ``node``, as the node it leads to, a step's set built first."""
        if node.stances is None:
            node = self._built(node)
        if not len(node.stances):
            return
        since = sum(1 for _ in takewhile(lambda name: name in _FOOT.values(), reversed(node.history)))
        room = None  # whether one more step may follow, decided at the first step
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
                distance = reach_distance(pairs, target, mask, comfort)
                charges = outside_distances(pairs, target, comfort)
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
                # the kept stances keep their reach-test answers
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
    """A copy of ``node`` with ``changes``, its reach-test memo emptied when ``stances`` changes unless given."""
    values = {name: getattr(node, name) for name in node.__dataclass_fields__}
    if "stances" in changes:
        values["reach_tests"] = {}
    values.update(changes)
    return SearchNode(**values)
