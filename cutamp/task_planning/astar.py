"""A* search, after pyperplan's ``astar_search``, that yields every goal node in the order it leaves the heap."""

from heapq import heappop, heappush
from itertools import count
from time import monotonic


def astar(task, *, deadline=None):
    """Yield ``task``'s goal nodes cheapest first, equal costs ordered by each node's ``after``, until ``deadline``."""
    serial = count()
    heap = []

    def push(node):
        heappush(heap, (node.g + node.h, *node.after, next(serial), node))

    push(task.initial_node)
    while heap and (deadline is None or monotonic() < deadline):
        node = heappop(heap)[-1]
        if task.goal_reached(node):
            yield node
            continue
        # No closed list: each action path is its own search state, because the domain forces every motion.
        for succ in task.successors(node):
            push(succ)
