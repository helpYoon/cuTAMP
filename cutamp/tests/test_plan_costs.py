import pytest
import torch

from cutamp.optimization.objective.judging import ConstraintChecker
from cutamp.optimization.objective.judging import CostReducer
from cutamp.scripts.utils import default_constraint_to_mult
from cutamp.stepping.stance import UNIT_M
from cutamp.optimization.objective.plan_costs import GROWTH, WEIGHT_CAP, RequirementWeights, start_weight


def make():
    reducer = CostReducer(default_constraint_to_mult)
    checker = ConstraintChecker({"Collision": {"default": 1e-3},
                                 "FunctionalStability": {"default": 4e-4}, "KinematicConstraint": {"pos_err": 0.005},
                                 "Motion": {"self_collision": 0.0}})
    return reducer, RequirementWeights(reducer, checker)


def test_starting_weights():
    reducer, _ = make()
    assert start_weight("KinematicConstraint", "pos_err", reducer) == 0.0
    assert start_weight("Motion", "self_collision", reducer) == 1 / UNIT_M
    assert start_weight("FunctionalStability", "left_q1", reducer) == 10.0
    assert start_weight("Collision", "robot_to_world", reducer) == 1.0


def test_a_weight_doubles_only_while_its_row_is_violated():
    _, weights = make()
    short = torch.tensor([[0.0, 0.01], [0.0, 0.0]])
    cost = {"Motion": {"type": "constraint", "values": {"self_collision": short}},
            "soft": {"type": "cost", "values": {"x": torch.zeros(2)}}}
    weights.apply(cost)
    start = 1 / UNIT_M
    grown = torch.tensor([[start, GROWTH * start], [start, start]])
    torch.testing.assert_close(cost["Motion"]["weights"]["self_collision"], torch.full((2, 2), start))
    assert "weights" not in cost["soft"]
    weights.grow()
    short[0, 1] = 0.0                                   # met, so the weight stays where it is
    weights.apply(cost)
    torch.testing.assert_close(cost["Motion"]["weights"]["self_collision"], grown)
    weights.grow()
    weights.apply(cost)
    torch.testing.assert_close(cost["Motion"]["weights"]["self_collision"], grown)


def test_a_weight_stops_at_its_cap_and_a_held_row_weighs_nothing():
    _, weights = make()
    cost = {"Motion": {"type": "constraint", "values": {"self_collision": torch.tensor([[1e-3]])}},
            "KinematicConstraint": {"type": "constraint", "values": {"pos_err": torch.tensor([[0.02]])}}}
    for _ in range(40):
        weights.apply(cost)
        weights.grow()
    weights.apply(cost)
    assert cost["Motion"]["weights"]["self_collision"].item() == pytest.approx(WEIGHT_CAP / UNIT_M)
    assert cost["KinematicConstraint"]["weights"]["pos_err"].item() == 0.0


def test_inside_half_its_tolerance_a_row_is_not_violated():
    _, weights = make()
    cost = {"Collision": {"type": "constraint", "values": {"robot_to_world": torch.tensor([[4e-4, 6e-4]])}}}
    weights.apply(cost)
    weights.grow()
    weights.apply(cost)
    assert cost["Collision"]["weights"]["robot_to_world"].tolist() == [[1.0, GROWTH]]


def test_a_row_configured_to_weigh_nothing_stays_at_zero():
    reducer = CostReducer({"StepTests": {"refresh_tests": 0.0}})
    weights = RequirementWeights(reducer, ConstraintChecker({"StepTests": {"refresh_tests": 0.0}}))
    assert start_weight("StepTests", "refresh_tests", reducer) == 0.0
    cost = {"StepTests": {"type": "constraint", "values": {"refresh_tests": torch.ones(2)}}}
    weights.apply(cost)
    weights.grow()
    weights.apply(cost)
    assert (cost["StepTests"]["weights"]["refresh_tests"] == 0).all()


def test_lines_read_the_value_and_the_slope_from_the_copies():
    from cutamp.optimization.objective.plan_costs import lines
    from cutamp.optimization.loop.step_refresh import PERTURBATION
    n, c = 2, 3
    own = torch.tensor([[0.5, -1.0], [2.0, 0.0]])                                # [n, K]
    true = torch.arange(12.0).reshape(n, 2, c)                                   # [n, K, c]
    blocks = [own] + [own + PERTURBATION * true[:, :, k] for k in range(c)]
    value, slope = lines(torch.cat(blocks), n, torch.zeros(n, c, dtype=torch.bool), torch.ones(4 * n, dtype=torch.bool))
    torch.testing.assert_close(value, own)
    torch.testing.assert_close(slope, true, rtol=1e-3, atol=1e-3)


def test_lines_are_flat_where_a_copy_cannot_be_trusted():
    from cutamp.optimization.objective.plan_costs import lines
    n, c = 2, 3
    values = torch.rand(4 * n, 2)
    ticks = torch.zeros(n, c, dtype=torch.bool)
    ticks[0, 1] = True                                    # that perturbation changed a tick count
    finite = torch.ones(4 * n, dtype=torch.bool)
    finite[3 * n + 1] = False                             # particle 1's third copy diverged
    values[3 * n + 1] = float("nan")
    value, slope = lines(values, n, ticks, finite)
    assert (slope[0, :, 1] == 0).all() and (slope[1, :, 2] == 0).all() and slope.isfinite().all()
    assert (slope[0, :, 0] != 0).any() and value.isfinite().all()
    finite[1] = False                                     # particle 1's own row diverged
    value, slope = lines(values, n, ticks, finite)
    assert (slope[1] == 0).all()


def test_lines_zero_what_is_not_finite_and_keep_each_particle_apart():
    from cutamp.optimization.objective.plan_costs import lines
    n, c = 2, 3
    values = torch.rand(4 * n, 2)
    values[0, 1], values[1, 0] = float("nan"), float("inf")      # the particles' own rows
    ticks = torch.zeros(n, c, dtype=torch.bool)
    finite = torch.ones(4 * n, dtype=torch.bool)
    value, slope = lines(values, n, ticks, finite)
    assert value[0, 1] == 0 and value[1, 0] == 0 and value[0, 0] == values[0, 0] and value[1, 1] == values[1, 1]
    finite[1] = False                                     # particle 1's own row diverged
    _, again = lines(values, n, ticks, finite)
    assert torch.equal(again[0], slope[0]) and (slope[0, 0] != 0).all() and (again[1] == 0).all()


def test_side_lean_is_measured_across_the_feet():
    from cutamp.robots import load_t2
    from cutamp.optimization.objective.plan_costs import forward_lean, side_lean
    model = load_t2()
    names = list(model.joint_names)
    q = torch.zeros(3, len(names))
    q[0, names.index("base_j_roll")] = 0.3          # a roll, feet pointing along x
    q[1, names.index("base_j_pitch")] = 0.3         # a bow, feet pointing along x
    q[2, names.index("base_j_pitch")] = 0.3         # the same bow, feet turned a quarter turn
    stance = torch.zeros(3, 2, 3)
    stance[2, :, 2] = torch.pi / 2
    lean = side_lean(q, stance, model, heading=0.0)
    torch.testing.assert_close(lean.abs(), torch.tensor([0.3, 0.0, 0.3]).sin(), atol=1e-6, rtol=0)
    # The forward lean is the bow along the feet as an angle, so a fold past 90 degrees back reads past -90.
    home_pitch, _ = model.home_lean
    torch.testing.assert_close(forward_lean(q, stance, model, heading=0.0), torch.tensor([0.0, 0.3, 0.0]) - home_pitch,
                               atol=1e-6, rtol=0)
    folded = torch.zeros(1, len(names))
    folded[0, names.index("base_j_pitch")] = -2.1
    torch.testing.assert_close(forward_lean(folded, stance[:1], model, heading=0.0), torch.tensor([-2.1]) - home_pitch,
                               atol=1e-6, rtol=0)


def test_the_rank_counts_whole_units_of_off_centre():
    from cutamp.optimization.objective.plan_costs import plan_rank
    assert plan_rank(torch.tensor([0.011, 0.001, 0.006])).tolist() == [2.0, 0.0, 1.0]


def test_a_plan_is_met_when_centred_with_its_likeness_at_or_under_the_level():
    from cutamp.optimization.objective.plan_costs import plan_missed
    likeness = torch.tensor([26.5, 26.5, 26.500002, 5.0, float("nan"), 5.0])
    rank = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, float("nan")])
    # Met at the level and centred; missed off its aim, above the level, or with a key that is not a number.
    assert plan_missed(likeness, rank, 26.5).tolist() == [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]


def test_the_score_adds_whole_units_of_likeness_and_off_centre():
    """The score adds the whole units of the likeness cost and of the off-centre distance, the loss's preferences."""
    from cutamp.optimization.objective.plan_costs import plan_score
    likeness, off_centre = torch.tensor([0.9, 15.2, 57.0, 8.99]), torch.tensor([0.011, 0.001, 0.0005, 0.019])
    assert plan_score(likeness, off_centre).tolist() == [2.0, 15.0, 57.0, 11.0]
