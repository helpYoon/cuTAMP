"""A T1 marked as unable to step plans a pick end to end through ``run_cutamp``, standing. Apart from
``test_standing_route``, which holds conftest's module-scoped ``real_world``: ``run_cutamp`` builds its own planning
world, and two at once run a 24 GiB card out of memory."""

import dataclasses

import pytest
import torch

import cutamp.algorithm as alg
from cutamp.config import TAMPConfiguration
from cutamp.domain.t1_domain import all_t1_fluents
from cutamp.optimization.objective.judging import ConstraintChecker, CostReducer
from cutamp.problem.utils import load_env, resolve_env_path
from cutamp.robots.t1 import REAL_LEGS
from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
from cutamp.task_planning import landing_options
from cutamp.tests.conftest import first_schedules, needs_cuda, needs_graspgenx
from cutamp.tests.t2_scene import _boom


@needs_cuda
@needs_graspgenx
@pytest.mark.parametrize("with_motion", [False, True])
def test_a_t1_marked_unable_to_step_plans_a_pick_through_run_cutamp(tmp_path, monkeypatch, with_motion):
    """``test_real_pick_only_checks_bound_configuration_and_returns_its_row``'s pick (test_search_loop), on a T1 model
    marked as unable to step (a test-only model): the run loads no stepping model and no reach map, and returns its row
    with a standing motion that predicts no landing."""
    env = load_env(resolve_env_path("blocks_t1"))
    env.goal_state = frozenset([next(f for f in all_t1_fluents if f.name == "LeftHolding").ground("block3")])
    block = next(obj for obj in env.movables if obj.name == "block3")
    block.pose[:3] = [0.38, 0.23, 0.73]
    cfg = TAMPConfiguration(
        curobo_plan=with_motion,
        num_particles=16,
        num_opt_steps=20,
        enable_visualizer=False,
        cuda_graphs=False,
        experiment_root=str(tmp_path),
    )
    no_step = dataclasses.replace(REAL_LEGS, can_step=False)

    def load_model(robot):
        assert robot == "t1"
        return no_step

    monkeypatch.setattr(alg, "load_model", load_model)
    monkeypatch.setattr(alg, "_load_predictor", _boom)
    monkeypatch.setattr(landing_options, "load_landing_options", _boom)
    first_schedules(monkeypatch, 1)
    torch.manual_seed(1)
    motion, n, metrics = alg.run_cutamp(
        env,
        cfg,
        CostReducer(default_constraint_to_mult),
        ConstraintChecker(default_constraint_to_tol),
        experiment_id="standing-pick",
    )
    assert n > 0 and metrics["total_steps"] == 0
    if with_motion:
        assert motion is not None and metrics["status"] == "standing_motion"
    else:
        assert motion is None and metrics["status"] == "model_feasible"
    assert "max_predicted_landing_xy_m" not in metrics and "max_predicted_landing_yaw_deg" not in metrics
    assert metrics["min_com_margin_m"] == min(metrics["com_margins_m"]) > 0
    assert metrics["selected_particle"]["left_q1"] != metrics["selected_particle"]["left_q0"]
    assert metrics["row_index"] < cfg.num_particles and metrics["best_soft_cost"] >= 0
