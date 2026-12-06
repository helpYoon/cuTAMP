"""The plan search (paper §III-A a), which proposes the plan skeletons: an A* search (``cutamp.task_planning.astar``)
over the actions of the domain (``cutamp.domain.domain``), steps included (``cutamp.task_planning.step_task``), which
hands out ranked plans one at a time: cheapest first (a step costs 1, a pick or a place its stretch beyond the comfort
region in steps), then plans with a map answer for every target, then fewer long reaches, then the smaller stretch, then
the nearer arm, then the largest reach margin. A pick or a place is proposed only when the hand-reach map reaches its
target from some stance of the set its plan's steps could give, drawn by the run's seed, and keeps every stance that
reaches."""

from dataclasses import dataclass

from cutamp.task_planning.astar import astar
from cutamp.task_planning.reachability_tests import ReachabilityTests
from cutamp.task_planning.step_task import StepTask
from cutamp.task_planning.tamp_structs import PlanSkeleton


@dataclass
class RankedPlan:
    """A proposed plan skeleton σ (paper §III-A a), as the plan search hands it to sampling: the ``skeleton`` (its step
    actions say that a foot steps, not where), the foot order (``none``, or the feet in turns: ``L``, ``RL``, ``LRL``
    ...) before each pick and place, the ``targets`` (one ``TargetRegion`` per pick and place), and per pick and place
    whether the hand-reach map answered for it (``reach``: True where the map reaches the target, False where it had no
    answer). ``reachability_tests`` is the reach map the search used, with which the sampler rebuilds the search's
    candidate stances (:func:`cutamp.sampling.plan.reaching_set`) and tests each candidate's path from that candidate's
    own feet (:func:`cutamp.sampling.steps.draw_step_paths`). ``arm_approach_m`` is the search's arm tie-break. For the
    run's record: ``pairs`` is, per pick and place, how many stances of the search's set it kept, ``reach_m`` the metres
    to its target from the nearest of them (``reachability_tests.reach_distance``), and ``long_reaches`` how many picks
    and places keep no stance inside the comfort region. ``seed`` is the run's seed, which the sets were drawn by, in
    the search and again in the sampler."""

    skeleton: PlanSkeleton
    orders: tuple[str, ...]
    arm_approach_m: float | None = None
    targets: tuple = ()
    reach: tuple = ()
    reachability_tests: ReachabilityTests | None = None
    pairs: tuple = ()
    reach_m: tuple = ()
    long_reaches: int = 0
    seed: int = 0

    @property
    def step_count(self) -> int:
        return sum(len(order) for order in self.orders if order != "none")


def plan_search(options, world, operators, incoming, *, admitted, seed, deadline=None):
    """Ranked plans, best first (:mod:`cutamp.task_planning.step_task` gives the costs and the order of plans of equal
    cost), from the feet ``incoming``, over ``operators`` and the step operators, with ``options``
    (:class:`ReachabilityTests`) for the hand-reach map, and the steps' sets of stances drawn by the run's ``seed``.
    ``admitted`` maps each distinct order of picks and places handed out so far to the foot orders already yielded
    with it."""
    task = StepTask(options, world, operators, incoming, seed=seed, deadline=deadline)
    for node in astar(task, deadline=deadline):
        skeleton = node.extract_solution()
        orders = node.foot_orders()
        identity = tuple(name for name in node.history if name not in ("L", "R"))  # the picks and places
        seen = admitted.setdefault(identity, set())
        if orders in seen:
            continue
        seen.add(orders)
        yield RankedPlan(skeleton, orders, node.approach, targets=node.targets(), reach=node.reach_answers(),
                         reachability_tests=options, pairs=node.reach_counts(), reach_m=node.reach_distances(),
                         long_reaches=node.long_reaches, seed=seed)
