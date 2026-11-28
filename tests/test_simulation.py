import numpy as np
import pytest

from src.allocators import NaiveEqualAllocator
from src.bayesian_bandit import HierarchicalThompsonBandit
from src.environment import AdVariant, make_ads
from src.simulation import (
    compare_allocators,
    run_simulation,
    step_day,
    summarize_results,
)


def test_step_day_invariants_and_zero_ctr_guard():
    ads = [
        AdVariant("Google", ctr=0.0, cvr=0.05, cost_model="CPC", unit_cost=4.0),
        AdVariant("Reddit", ctr=0.02, cvr=0.05, cost_model="CPM", unit_cost=5.0),
    ]
    imp, clicks, calls, spend = step_day(ads, [50.0, 50.0], np.random.default_rng(0))
    assert (imp[0], clicks[0], calls[0], spend[0]) == (0, 0, 0, 0.0)
    assert 0 <= calls[1] <= clicks[1] <= imp[1]

    with pytest.raises(ValueError):
        step_day(ads, [-1.0, 50.0], np.random.default_rng(0))
    with pytest.raises(ValueError):
        step_day(ads, [50.0], np.random.default_rng(0))


def test_step_day_matches_expected_spend_and_calls():
    ads = [
        AdVariant("Google", ctr=0.04, cvr=0.05, cost_model="CPC", unit_cost=5.0),
        AdVariant("Reddit", ctr=0.01, cvr=0.05, cost_model="CPM", unit_cost=10.0),
    ]
    budgets = np.array([100_000.0, 100_000.0])
    _, _, calls, spend = step_day(ads, budgets, np.random.default_rng(0))
    expected_calls = budgets * np.array([ad.calls_per_dollar for ad in ads])
    assert spend == pytest.approx(budgets, rel=0.05)
    assert calls == pytest.approx(expected_calls, rel=0.15)


def test_run_simulation_shapes_posteriors_and_zero_call_cac():
    ads = [
        AdVariant("Google", ctr=0.05, cvr=0.0, cost_model="CPC", unit_cost=4.0),
        AdVariant("Reddit", ctr=0.01, cvr=0.0, cost_model="CPM", unit_cost=5.0),
    ]
    bandit = HierarchicalThompsonBandit(
        ["CPC", "CPM"], [4.0, 5.0], rng=np.random.default_rng(0), n_samples=200
    )
    res = run_simulation(ads, bandit, daily_budget=100.0, n_days=10, rng=np.random.default_rng(1))

    assert res.budgets.shape == (10, 2)
    assert res.regret.shape == (10,)
    assert len(res.ctr_posteriors) == 11
    assert len(res.cvr_posteriors) == 11
    # Day-0 prior snapshot must remain untouched after 10 days of updates
    assert res.ctr_posteriors[0][0] == pytest.approx([1.0, 1.0])
    assert res.total_calls == 0
    assert res.cac == float("inf")
    assert res.wasted_spend == pytest.approx(0.0)


def test_compare_allocators_reproducible_and_bandit_beats_baselines():
    ads = make_ads(24, np.random.default_rng(0))
    res_a = compare_allocators(ads, daily_budget=100.0, n_days=60, seed=42, n_samples=500)
    res_b = compare_allocators(ads, daily_budget=100.0, n_days=60, seed=42, n_samples=500)

    for key in res_a:
        assert res_a[key].calls.tolist() == res_b[key].calls.tolist()
        assert res_a[key].regret == pytest.approx(res_b[key].regret)

    bandit = res_a["bayesian bandit"]
    naive = res_a["naive A/B"]
    heuristic = res_a["heuristic rules"]
    assert bandit.cumulative_regret < naive.cumulative_regret
    assert bandit.cumulative_regret < heuristic.cumulative_regret

    summary = summarize_results(res_a)
    assert list(summary.index) == ["naive A/B", "heuristic rules", "bayesian bandit"]
    assert summary.loc["naive A/B", "Wasted Spend Saved ($)"] == pytest.approx(0.0)
    assert summary.loc["bayesian bandit", "Wasted Spend Saved ($)"] > 0.0


def test_simulation_validation_errors():
    ads = make_ads(4, np.random.default_rng(0))
    alloc = NaiveEqualAllocator(4)

    with pytest.raises(ValueError):
        run_simulation([], alloc, 100.0)
    with pytest.raises(ValueError):
        run_simulation(ads, NaiveEqualAllocator(2), 100.0)
    with pytest.raises(ValueError):
        run_simulation(ads, alloc, -10.0)
    with pytest.raises(ValueError):
        run_simulation(ads, alloc, 100.0, n_days=0)
    with pytest.raises(ValueError):
        summarize_results({})
    with pytest.raises(KeyError):
        summarize_results(
            {"naive A/B": run_simulation(ads, alloc, 100.0, n_days=2)}, baseline="missing"
        )