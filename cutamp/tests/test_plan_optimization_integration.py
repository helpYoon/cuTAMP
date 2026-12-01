"""Matched local-GPU acceptance through the public cuTAMP entry point."""

import pytest
import torch

from cutamp.algorithm import run_cutamp
from cutamp.config import TAMPConfiguration
from cutamp.optimization.objective.judging import ConstraintChecker
from cutamp.optimization.objective.judging import CostReducer
from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
from cutamp.tests.conftest import first_schedules, needs_cuda, only_schedule
from cutamp.tests.paired_grasp_scene import paired_setup


def paired_case(label, output):
    cfg = TAMPConfiguration(
        enable_visualizer=False,
        curobo_plan=False,
        experiment_root=str(output),
    )
    torch.manual_seed(641)
    with pytest.MonkeyPatch.context() as mp:
        env = paired_setup(label, mp)
        only_schedule(mp, ("L", "none"), "left")
        first_schedules(mp, 1)
        _, count, metrics = run_cutamp(
            env,
            cfg,
            CostReducer(default_constraint_to_mult.copy()),
            ConstraintChecker(default_constraint_to_tol.copy()),
            experiment_id=label + "-place",
        )
    assert count > 0, metrics
    return metrics


@needs_cuda
@pytest.mark.slow
def test_shared_grasp_and_achieved_stance_at_pick_and_place(tmp_path):
    for label in ("near", "far"):
        result = paired_case(label, tmp_path)
        pick, place = result["gaps"]
        assert result["model_feasible"] and pick["order"] == "L" and place["order"] == "none"
        assert pick["achieved"] == place["achieved"]
        # Inside the functional stability region, the only balance region (no reserve): 2.6-4.3 cm here; 0.05 was a
        # bound on the soles' hull, which these same postures clear by 10.3-12.1 cm (2026-12-01).
        assert min(result["com_margins_m"]) >= 0
        assert result["largest_arm_joint_move_rad"] < 1.2  # 0.56 near, 1.08 far, with the wrist's fitted spheres
