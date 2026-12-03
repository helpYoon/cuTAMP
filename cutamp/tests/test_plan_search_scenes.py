"""The plan search on the shipped scenes: the first plan it proposes for each."""

import itertools

import pytest
import torch

from cutamp.tests.conftest import needs_cuda, needs_graspgenx

# The T1's comfort line is at 0.79 arm lengths; a comment gives the reaches of the first plan that are beyond it.
FIRST = {
    "blocks_t1": ("none", "none", "none", "none"),  # standing, a hand a block: both places at 0.98
    "cup_t1": ("none", "none"),  # the place at 0.98
    "cylinder_t1": ("none", "none"),  # the place at 0.98
    "shelf_t1": ("none", "none"),  # the place at 0.88
    "two_steps_floor_transfer": ("R", "L"),  # 1.18 and 1.35: medians over random landings, most of them far
    "two_steps_right_transfer": ("L", "R"),  # 1.18 and 1.34, as above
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
