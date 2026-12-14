"""The plan search: an A* search over the domain's actions, steps included, that hands out ranked plan skeletons."""

from dataclasses import dataclass
from functools import cached_property

from cutamp.sampling.steps import CandidateStances
from cutamp.task_planning.astar import astar
from cutamp.task_planning.step_task import StepTask
from cutamp.task_planning.tamp_structs import PlanSkeleton
from cutamp.utils.plan_structure import action_groups


@dataclass
class RankedPlan:
    """A proposed plan skeleton with what the plan search found about it, as sampling receives it."""

    skeleton: PlanSkeleton  # the actions, whose steps say which foot steps but not where
    orders: tuple[str, ...]  # the foot order before each pick and place, such as none, L or RL
    arm_approach_m: float | None = None  # the summed metres from the picking palms to their objects
    reach: tuple = ()  # per pick and place, whether the hand-reach map answered for its target
    stances: CandidateStances | None = None  # the candidate stances the search ended on, cheapest first
    pairs: tuple = ()  # per pick and place, how many stances of the search's set it kept
    reach_m: tuple = ()  # per pick and place, the metres to its target from the nearest kept stance
    long_reaches: int = 0  # how many picks and places keep no stance inside the comfort region

    @property
    def step_count(self) -> int:
        return sum(len(order) for order in self.step_orders)

    @cached_property
    def groups(self):
        """Each pick or place of the skeleton with the steps before it, as ``[(steps, action)]``."""
        return action_groups(self.skeleton)

    @cached_property
    def step_orders(self) -> tuple[str, ...]:
        """The foot order per pick or place, ``""`` where there are no steps."""
        return tuple("" if order == "none" else order for order in self.orders)

    @cached_property
    def command_names(self) -> dict:
        """The parameter name of the step commands of each group ``j`` with steps, as ``{j: name}``."""
        return {j: f"step_commands_{j}" for j, (steps, _) in enumerate(self.groups) if steps}


def plan_search(options, world, operators, incoming, *, seed, deadline=None):
    """Yield ranked plans from the feet ``incoming``, best first, over ``operators`` and the step operators."""
    task = StepTask(options, world, operators, incoming, seed=seed, deadline=deadline)
    for node in astar(task, deadline=deadline):
        yield RankedPlan(node.extract_solution(), node.foot_orders(), node.approach, reach=node.reach_answers(),
                         stances=node.stances.cheapest_first(), pairs=node.reach_counts(),
                         reach_m=node.reach_distances(), long_reaches=node.long_reaches)
