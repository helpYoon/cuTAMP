"""A* search, after pyperplan's ``astar_search``, that yields every goal node in the order it leaves the heap."""

from heapq import heappop, heappush
from itertools import count
from math import inf
from time import monotonic


def astar(task, *, deadline=None):
    """Yield ``task``'s goal nodes cheapest first, equal costs ordered by each node's ``after``, until ``deadline``."""
    serial = count()
    root = task.initial_node
    state_cost = {root.key: root.g}
    heap = []

    def push(node, h):
        heappush(heap, (node.g + h, *node.after, next(serial), node))

    h = task.heuristic(root)
    if h != inf:
        push(root, h)
    while heap and (deadline is None or monotonic() < deadline):
        node = heappop(heap)[-1]
        if state_cost[node.key] != node.g:  # a cheaper path to this state was pushed after this entry
            continue
        if task.goal_reached(node):
            yield node
            continue
        for succ in task.successors(node):
            if succ.g >= state_cost.get(succ.key, inf):
                continue
            h = task.heuristic(succ)
            if h == inf:
                continue
            state_cost[succ.key] = succ.g
            push(succ, h)
