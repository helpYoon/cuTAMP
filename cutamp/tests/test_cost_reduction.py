"""Tests of CostReducer's multiplier lookup and row weights."""
import torch

from cutamp.optimization.objective.judging import CostReducer


def test_default_multiplier_fallback_used_when_name_missing():
    """A missing (cost_type, name) falls back to the cost type's default multiplier."""
    reducer = CostReducer({"MyCostType": {"default": 7.0}})
    assert reducer._get_multiplier("MyCostType", "some_specific_name") == 7.0


def test_exact_name_multiplier_takes_precedence_over_default():
    """An exact (cost_type, name) multiplier wins over the default."""
    reducer = CostReducer({"MyCostType": {"default": 7.0, "exact_name": 100.0}})
    assert reducer._get_multiplier("MyCostType", "exact_name") == 100.0


def test_no_multiplier_when_neither_exact_nor_default_exists():
    """Without an exact or a default entry there is no multiplier."""
    reducer = CostReducer({"OtherCostType": {"default": 99.0}})  # different type
    assert reducer._get_multiplier("MyCostType", "name") is None


def test_a_row_that_carries_its_own_weight_uses_it():
    reducer = CostReducer({"K": {"a": 5.0}})
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    cost = {"K": {"type": "constraint", "values": {"a": values},
                  "weights": {"a": torch.tensor([[2.0, 0.0], [1.0, 1.0]])}}}
    torch.testing.assert_close(reducer(cost), torch.tensor([2.0, 7.0]))
    cost["K"]["weights"]["a"] = 0.0
    torch.testing.assert_close(reducer(cost), torch.zeros(2))


def test_a_row_without_a_weight_passes_through():
    """A row without a weight, like the soft cost's, is summed over time as it is."""
    reducer = CostReducer({})
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    cost = {"K": {"type": "constraint", "values": {"b": values}, "weights": {"b": 1.0}},
            "soft": {"type": "cost", "values": {"a": values}}}
    torch.testing.assert_close(reducer(cost), torch.tensor([3.0 + 3.0, 7.0 + 7.0]))
