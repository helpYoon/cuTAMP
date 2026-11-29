"""The generic A* generator, on a toy task over integers."""

from dataclasses import dataclass
from time import monotonic

from cutamp.task_planning.astar import astar


@dataclass(frozen=True)
class N:
    n: int
    g: float = 0.0
    path: tuple = ()
    before: tuple = ()
    after: tuple = ()

    @property
    def key(self):
        return self.n


class Toy:
    """From n: n + 1 at cost 1, 2n at cost 3. Goal: n >= ``goal``."""

    def __init__(self, goal=10, h=lambda node: 0.0, start=1):
        self.initial_node, self.goal, self.h, self.expanded = N(start), goal, h, []

    def goal_reached(self, node):
        return node.n >= self.goal

    def heuristic(self, node):
        return self.h(node)

    def successors(self, node):
        self.expanded.append(node.n)
        yield N(node.n + 1, node.g + 1, (*node.path, "+1"))
        if node.n:
            yield N(node.n * 2, node.g + 3, (*node.path, "x2"))


def test_goals_come_out_in_order_of_cost():
    goals = [node.g for _, node in zip(range(6), astar(Toy()))]
    assert goals == sorted(goals) and goals[0] == 7  # 1 -> 2 -> 3 -> 4 -> 5 (+1 four times) -> 10 (x2): 4 + 3
    assert all(node.n >= 10 for _, node in zip(range(6), astar(Toy())))


def test_a_cheaper_path_replaces_a_dearer_one():
    task = Toy()
    goal = next(astar(task))
    assert len(task.expanded) == len(set(task.expanded))  # each state expanded once
    # 4 is first pushed as 2 x2 at cost 4, then reached as 3 + 1 at cost 3: the goal's path goes through the cheaper.
    assert goal.path == ("+1", "+1", "+1", "+1", "x2") and goal.g == 7


def test_ties_break_by_the_after_fields_then_insertion_order():
    class Tied(Toy):
        def successors(self, node):
            if node.n == 0:
                yield N(10, 1, ("late",), after=(2,))
                yield N(11, 1, ("first",), after=(1,))
                yield N(12, 1, ("second",), after=(1,))

    assert [node.path[0] for node in astar(Tied(start=0))] == ["first", "second", "late"]


def test_before_fields_outrank_cost():
    class Flagged(Toy):
        def successors(self, node):
            if node.n == 0:
                yield N(10, 1, ("cheap, flagged",), before=(True,))
                yield N(11, 5, ("dear, unflagged",), before=(False,))

    assert [node.path[0] for node in astar(Flagged(start=0))] == ["dear, unflagged", "cheap, flagged"]


def test_an_infinite_heuristic_drops_the_node():
    task = Toy(h=lambda node: float("inf") if node.n % 2 and node.n > 1 else 0.0)
    first = next(astar(task))
    assert first.n >= 10 and not any(n % 2 and n > 1 for n in task.expanded)


def test_a_passed_deadline_ends_the_generator():
    assert list(astar(Toy(), deadline=monotonic() - 1)) == []


def test_no_goal_ends_the_generator_without_yielding():
    class DeadEnd(Toy):
        def successors(self, node):
            return iter(())

    assert list(astar(DeadEnd())) == []
