"""Tests of the generic A* generator on a toy task over integers."""

from dataclasses import dataclass
from time import monotonic

from cutamp.task_planning.astar import astar


@dataclass(frozen=True)
class N:
    n: int
    g: float = 0.0
    path: tuple = ()
    after: tuple = ()
    h: float = 0.0


class Toy:
    """A toy task that steps n to n + 1 at cost 1 or to 2n at cost 3 until n >= ``goal``."""

    def __init__(self, goal=10, start=1):
        self.initial_node, self.goal = N(start), goal

    def goal_reached(self, node):
        return node.n >= self.goal

    def successors(self, node):
        yield N(node.n + 1, node.g + 1, (*node.path, "+1"))
        if node.n:
            yield N(node.n * 2, node.g + 3, (*node.path, "x2"))


def test_goals_come_out_in_order_of_cost():
    goals = [node.g for _, node in zip(range(6), astar(Toy()))]
    assert goals == sorted(goals) and goals[0] == 7  # 1 -> 2 -> 3 -> 4 -> 5 (+1 four times) -> 10 (x2): 4 + 3
    assert all(node.n >= 10 for _, node in zip(range(6), astar(Toy())))


def test_ties_break_by_the_after_fields_then_insertion_order():
    class Tied(Toy):
        def successors(self, node):
            if node.n == 0:
                yield N(10, 1, ("late",), after=(2,))
                yield N(11, 1, ("first",), after=(1,))
                yield N(12, 1, ("second",), after=(1,))

    assert [node.path[0] for node in astar(Tied(start=0))] == ["first", "second", "late"]


def test_a_passed_deadline_ends_the_generator():
    assert list(astar(Toy(), deadline=monotonic() - 1)) == []


def test_no_goal_ends_the_generator_without_yielding():
    class DeadEnd(Toy):
        def successors(self, node):
            return iter(())

    assert list(astar(DeadEnd())) == []
