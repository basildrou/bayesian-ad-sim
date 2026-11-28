import numpy as np
import pytest

from src.allocators import BudgetAllocator, HeuristicRuleAllocator, NaiveEqualAllocator


def test_budget_allocator_updates_state_vectorized():
    a = BudgetAllocator(3)
    a.update([1000, 500, 200], [50, 10, 5], [2, 0, 1], [20.0, 15.0, 5.0])
    a.update([500, 500, 0], [25, 5, 0], [1, 0, 0], [10.0, 10.0, 0.0])
    assert a.impressions.tolist() == [1500, 1000, 200]
    assert a.clicks.tolist() == [75, 15, 5]
    assert a.calls.tolist() == [3, 0, 1]
    assert a.spend == pytest.approx([30.0, 25.0, 5.0])
    assert a.days == 2


def test_budget_allocator_validation_errors():
    with pytest.raises(ValueError):
        BudgetAllocator(0)

    a = BudgetAllocator(3)
    with pytest.raises(ValueError):
        a.update([10, 10], [1, 1], [0, 0], [1.0, 1.0])                  # wrong length
    with pytest.raises(ValueError):
        a.update(10, [1, 1, 1], [0, 0, 0], [1.0, 1.0, 1.0])             # scalar broadcast guard
    with pytest.raises(ValueError):
        a.update([10, 10, 10], [1, 1, 1], [0, 0, 0], [-1.0, 1.0, 1.0])  # negative spend
    with pytest.raises(ValueError):
        a.update([10, 10, 10], [15, 1, 1], [0, 0, 0], [1.0, 1.0, 1.0])  # clicks > impressions
    with pytest.raises(ValueError):
        a.update([10, 10, 10], [5, 1, 1], [6, 0, 0], [1.0, 1.0, 1.0])   # calls > clicks


def test_naive_equal_allocator_splits_evenly_and_ignores_history():
    a = NaiveEqualAllocator(4)
    assert a.allocate(100.0) == pytest.approx([25.0, 25.0, 25.0, 25.0])
    a.update([1000, 1000, 1000, 1000], [50, 0, 10, 5], [5, 0, 0, 0], [25.0, 25.0, 25.0, 25.0])
    assert a.allocate(100.0) == pytest.approx([25.0, 25.0, 25.0, 25.0])
    assert a.allocate(0.0) == pytest.approx([0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        a.allocate(-1.0)


def test_heuristic_kills_zero_call_arms_and_reallocates():
    a = HeuristicRuleAllocator(3, spend_threshold=50.0)
    assert a.allocate(90.0) == pytest.approx([30.0, 30.0, 30.0])

    # arm 0: $50, 0 calls (killed)
    # arm 1: $50, 1 call (kept)
    # arm 2: $40, 0 calls (kept)
    a.update([1000, 1000, 1000], [20, 20, 20], [0, 1, 0], [50.0, 50.0, 40.0])
    assert a.active.tolist() == [False, True, True]
    assert a.allocate(100.0) == pytest.approx([0.0, 50.0, 50.0])


def test_heuristic_kill_is_permanent():
    a = HeuristicRuleAllocator(2, spend_threshold=50.0)
    a.update([1000, 1000], [20, 20], [0, 1], [50.0, 50.0])
    assert a.active.tolist() == [False, True]

    # even if a delayed call arrives on arm 0 later, it stays killed
    a.update([10, 1000], [1, 20], [1, 0], [0.0, 50.0])
    assert a.active.tolist() == [False, True]
    assert a.allocate(100.0) == pytest.approx([0.0, 100.0])


def test_heuristic_all_arms_killed_returns_zeros():
    a = HeuristicRuleAllocator(2, spend_threshold=50.0)
    a.update([1000, 1000], [20, 20], [0, 0], [50.0, 60.0])
    assert a.active.tolist() == [False, False]
    assert a.allocate(100.0) == pytest.approx([0.0, 0.0])


@pytest.mark.parametrize("bad_threshold", [0.0, -10.0])
def test_heuristic_rejects_nonpositive_threshold(bad_threshold):
    with pytest.raises(ValueError):
        HeuristicRuleAllocator(3, spend_threshold=bad_threshold)