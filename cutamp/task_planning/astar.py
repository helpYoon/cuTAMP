"""A* search as a generator of goal nodes, after pyperplan's ``astar_search`` (pyperplan/search/a_star.py).

It differs from pyperplan's in three ways: a successor carries its own cost so far (actions need not cost 1), a node
may put fields before and after ``g + h`` in its heap entry, and the search does not stop at the first goal: it yields
every goal node, in the order they leave the heap.
"""

from heapq import heappop, heappush
from itertools import count
from math import inf
from time import monotonic


def astar(task, *, deadline=None):
    """Goal nodes of ``task``, cheapest first.

    ``task`` offers ``initial_node``, ``goal_reached(node)``, ``successors(node)`` (nodes) and ``heuristic(node)`` (a
    lower bound of the cost still to come; ``inf`` drops the node). A node offers ``g`` (its cost so far), ``key``
    (hashable: nodes with equal keys are the same state, and only the cheapest is expanded) and the tuples ``before``
    and ``after``. The heap entry is ``(*before, g + h, *after, insertion count, node)``. A goal node is yielded and
    not expanded. ``deadline`` is a ``time.monotonic()`` value after which the generator ends.
    """
    serial = count()
    root = task.initial_node
    state_cost = {root.key: root.g}
    heap = []

    def push(node, h):
        heappush(heap, (*node.before, node.g + h, *node.after, next(serial), node))

    h = task.heuristic(root)
    if h != inf:
        push(root, h)
    while heap and (deadline is None or monotonic() < deadline):
        node = heappop(heap)[-1]
        if state_cost[node.key] != node.g:  # a cheaper path to this state was found after this entry was pushed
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
