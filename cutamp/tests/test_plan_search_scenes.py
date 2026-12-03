"""The plan search on the shipped scenes: the first plan it proposes for each."""

import itertools

import pytest
import torch

from cutamp.tests.conftest import needs_cuda, needs_graspgenx

# The T1's comfort line is at 0.79 arm lengths. A comment gives the first plan's reaches that are beyond it without the
# extra steps, where these bring them inside.
FIRST = {
    "blocks_t1": ("R", "L", "none", "none"),  # standing: both places at 0.98
    "cup_t1": ("none", "none"),
    "cylinder_t1": ("none", "none"),
    "shelf_t1": ("none", "none"),
    "two_steps_floor_transfer": ("RL", "RL"),  # with one step before the place (LR, L): the place at 0.91
    "two_steps_right_transfer": ("RL", "RL"),  # with one step before the place (RL, R): the place at 0.88
}


class _Recorded(Exception):
    pass


def first_plans(scene, count, tmp_path, monkeypatch):
    """The first ``count`` plans the planner's own call of the plan search proposes on ``scene``, as dicts of the
    grounded operator names, the foot orders, each pick and place's reach answer, and the seconds to plan 1 and to
    the last plan. The planner is stopped once they are recorded."""
    from time import monotonic

    import cutamp.algorithm as alg
    from cutamp.config import TAMPConfiguration
    from cutamp.optimization.objective.judging import ConstraintChecker
    from cutamp.optimization.objective.judging import CostReducer
    from cutamp.problem.utils import load_env, resolve_env_path
    from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
    from cutamp.task_planning import plan_search as search_module

    real, plans, seconds = search_module.plan_search, [], []

    def record(*args, **kwargs):
        start = monotonic()
        for plan in itertools.islice(real(*args, **kwargs), count):
            seconds.append(monotonic() - start)
            plans.append({
                "skel": [op.name for op in plan.skeleton],
                "orders": tuple(plan.orders),
                "reach": list(plan.reach),
            })
        raise _Recorded

    monkeypatch.setattr(search_module, "plan_search", record)
    cfg = TAMPConfiguration(enable_visualizer=False, experiment_root=str(tmp_path), max_loop_dur=None)
    torch.manual_seed(1)  # the search draws its steps' landings by the run's seed; FIRST was recorded with seed 1
    with pytest.raises(_Recorded):
        alg.run_cutamp(load_env(resolve_env_path(scene)), cfg, CostReducer(default_constraint_to_mult),
                       ConstraintChecker(default_constraint_to_tol), experiment_id=f"search-{scene}")
    return plans, seconds


@needs_cuda
@needs_graspgenx
@pytest.mark.parametrize("scene", list(FIRST))
def test_first_plan_on_each_scene(scene, tmp_path, monkeypatch):
    plans, _ = first_plans(scene, 1, tmp_path, monkeypatch)
    assert plans[0]["orders"] == FIRST[scene]
