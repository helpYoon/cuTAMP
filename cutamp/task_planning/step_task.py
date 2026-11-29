"""The plan search's task, in the shape pyperplan's searches expect: an initial node, a goal test, successors and a
heuristic. A state is the symbolic facts and the two soles' floor poses. A step is an action like any other, with one
successor per command of the step menu; a pick or a place is offered only from a stance whose hand-reach map reaches
its target. A step costs 1 and every other action 0.
"""

from dataclasses import dataclass, field
from functools import cache

import numpy as np

from cutamp.domain.t1_domain import all_t1_step_operators
from cutamp.reachability import _rot, apply_command, canonical_stance
from cutamp.task_planning.grounding import _Node, get_valid_ground_operators
from cutamp.task_planning.landing_options import TargetRegion, _tuples

_FOOT = {"LeftStep": "L", "RightStep": "R"}


@dataclass(frozen=True, eq=False)
class SearchNode(_Node):
    """A state reached by a path of actions: ``state`` (the facts), ``parent`` and ``operator`` as in ``_Node``, and

    - ``g``: steps taken;
    - ``feet``: the left and right sole ``(x, y, yaw)``;
    - ``anchor``: the feet at the last pick or place, or at the start;
    - ``history``: the picks, places and steps so far, by name;
    - ``approach``: metres from each picking arm's resting palm, carried to the anchor of that pick, to its object;
    - ``missing_reach``: the hand map had no answer for some pick or place on the path;
    - ``command``: the menu command of the step that led here, else ``None``;
    - ``target``, ``reach``: the target of the pick or place that led here and its reach miss (0, or ``None`` when the
      map had no answer), else ``None``;
    - ``h``, ``d``: the heuristic and the smallest reach miss to a next target, as ``StepTask.successors`` set them.
    """

    g: int = 0
    feet: tuple = ()
    anchor: tuple = ()
    history: tuple = ()
    approach: float = 0.0
    missing_reach: bool = False
    command: tuple | None = None
    target: TargetRegion | None = None
    reach: float | None = None
    h: float = 0.0
    d: float = 0.0
    key: tuple = field(default=(), repr=False)

    before = ()

    @property
    def after(self):
        return (self.missing_reach, self.approach, self.d)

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
            if node.command is not None:
                order += _FOOT[node.operator.operator.name]
            elif node.target is not None:
                orders.append(order or "none")
                order = ""
        return tuple(orders)

    def reach_misses(self):
        """Per pick or place on the path: 0.0 where the map reached its target, ``None`` where it had no answer."""
        return tuple(node.reach for node in self._actions() if node.target is not None)

    def targets(self):
        """The target of each pick and place on the path, in order."""
        found = []
        node = self
        while node.parent is not None:
            if node.target is not None:
                found.append(node.target)
            node = node.parent
        return tuple(reversed(found))


def _search_key(state):
    """Ignore facts which only record a unique binding (for example the latest T1 rest posture)."""
    return frozenset(atom for atom in state if atom.fluent.tells_states_apart)


class StepTask:
    """The task from ``world``'s initial facts and the feet ``incoming`` to its goal, over ``operators`` and the step
    operators, with ``options`` (:class:`LandingOptions`) for the step menu, the hand-reach map and the soles' size."""

    def __init__(self, options, world, operators, incoming, *, deadline=None):
        self.options, self.world, self.deadline = options, world, deadline
        self.operators = [*operators, *all_t1_step_operators]
        self.goal = world.goal_state
        feet = _tuples(incoming)
        _, frame = canonical_stance(feet)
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
        root = SearchNode(initial, None, None, feet=feet, anchor=feet)
        self.initial_node = self._scored(root)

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
        """The targets of the picks and places the goal still needs: every object still to pick, with either arm, and
        every held object the goal wants on a surface, with the arm that holds it."""
        held = {a.name[: -len("Holding")].lower(): a.values[0] for a in state
                if a.name in ("LeftHolding", "RightHolding")}
        unpicked = {a.values[0] for a in state if a.name == "HasNotPickedUp"}
        targets = [self.pick_target(arm, name) for name in sorted(self.to_pick & unpicked) for arm in ("left", "right")]
        targets += [self.place_target(arm, name, self.goal_surface[name])
                    for arm, name in sorted(held.items()) if name in self.goal_surface]
        return targets

    def _scored(self, node):
        """``node`` with its duplicate key, the smallest reach miss ``d`` to a next target (0 without one, or without
        a map answer) and the heuristic ``h``: 0 when some next target is in reach, else 1, since a step must come
        before any of them."""
        targets = self.next_targets(node.state)
        d = min((self.options.reach_miss(t, node.feet) or 0.0 for t in targets), default=0.0)
        h = 0.0 if d == 0 else 1.0
        key = (_search_key(node.state), node.feet, node.history)
        return _replace(node, h=h, d=d, key=key)

    # ---------------------------------------------------------------- the task
    def goal_reached(self, node):
        return self.goal.issubset(node.state)

    def heuristic(self, node):
        return node.h

    def successors(self, node):
        """Every action applicable in ``node``, as the node it leads to."""
        for op in sorted(get_valid_ground_operators(node, self.operators, deadline=self.deadline),
                         key=lambda op: op.name):
            meta = op.operator.metadata
            state = op.apply(node.state)
            if meta.action_type == "step":
                side = _FOOT[op.operator.name]
                for command in self.options.commands[side]:
                    feet = apply_command(node.feet, side, command)
                    if feet is not None:
                        yield self._scored(_replace(
                            node, state=state, parent=node, operator=op, g=node.g + 1, feet=_tuples(feet),
                            history=(*node.history, side), command=command, target=None, reach=None))
            elif meta.is_actionable:
                name = op.arg("obj")
                if meta.action_type == "pick":
                    target = self.pick_target(meta.arm, name)
                    if self.options.blocked_feet(node.feet, target):
                        continue
                else:
                    target = self.place_target(meta.arm, name, op.arg("surface"))
                reach = self.options.reach_miss(target, node.feet)
                if reach:  # out of reach from this stance
                    continue
                approach = node.approach
                point = self.pick_point(name) if meta.action_type == "pick" else None
                if point is not None:
                    _, frame = canonical_stance(node.anchor)
                    local, z = self.palms[meta.arm]
                    xy = frame[:2] + local @ _rot(frame[2])
                    approach += float(np.linalg.norm(np.r_[xy, z] - point))
                yield self._scored(_replace(
                    node, state=state, parent=node, operator=op, anchor=node.feet, approach=approach,
                    history=(*node.history, ":".join((op.operator.name, name, *([op.arg("surface")] if meta.action_type == "place" else [])))),
                    missing_reach=node.missing_reach or reach is None, command=None, target=target, reach=reach))
            else:
                yield self._scored(_replace(node, state=state, parent=node, operator=op, command=None, target=None,
                                            reach=None))


def _replace(node, **changes):
    values = {name: getattr(node, name) for name in node.__dataclass_fields__}
    values.update(changes)
    return SearchNode(**values)
