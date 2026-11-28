import numpy as np
import pytest

from src.bayesian_bandit import HierarchicalThompsonBandit


def test_bandit_conjugate_posteriors_update_exact():
    b = HierarchicalThompsonBandit(
        ["CPC", "CPM"], [4.0, 8.0], rng=np.random.default_rng(0)
    )
    b.update([1000, 500], [50, 10], [3, 0], [200.0, 4.0])

    alpha_ctr, beta_ctr = b.ctr_posterior
    assert alpha_ctr == pytest.approx([51.0, 11.0])
    assert beta_ctr == pytest.approx([1049.0, 589.0])

    alpha_cvr, beta_cvr = b.cvr_posterior
    assert alpha_cvr == pytest.approx([4.0, 1.0])
    assert beta_cvr == pytest.approx([71.0, 34.0])


def test_bandit_allocate_invariants_and_reproducibility():
    a = HierarchicalThompsonBandit(
        ["CPC", "CPM", "CPC"], [4.0, 8.0, 6.0], rng=np.random.default_rng(7)
    )
    b = HierarchicalThompsonBandit(
        ["CPC", "CPM", "CPC"], [4.0, 8.0, 6.0], rng=np.random.default_rng(7)
    )

    budgets_a = a.allocate(100.0)
    budgets_b = b.allocate(100.0)
    assert budgets_a == pytest.approx(budgets_b)
    assert budgets_a.shape == (3,)
    assert np.all(budgets_a >= 0)
    assert budgets_a.sum() == pytest.approx(100.0)
    assert a.allocate(0.0) == pytest.approx([0.0, 0.0, 0.0])


def test_bandit_concentrates_budget_on_clear_winner():
    b = HierarchicalThompsonBandit(
        ["CPC", "CPC", "CPM"], [4.0, 4.0, 8.0], rng=np.random.default_rng(0)
    )
    # arm 1 has 12 calls on 100 clicks, arms 0 and 2 have 0 calls
    b.update([5000, 5000, 10_000], [100, 100, 30], [0, 12, 0], [400.0, 400.0, 80.0])
    probs = b.win_probabilities()
    assert probs[1] > 0.90


def test_boost_helps_high_ctr_early_and_decays():
    # two identical CPC arms with equal clicks & 0 calls, but arm 0 has 20x higher CTR
    no_boost = HierarchicalThompsonBandit(
        ["CPC", "CPC"], [4.0, 4.0], rng=np.random.default_rng(0), ctr_boost_weight=0.0
    )
    boosted = HierarchicalThompsonBandit(
        ["CPC", "CPC"],
        [4.0, 4.0],
        rng=np.random.default_rng(0),
        ctr_boost_weight=1.0,
        boost_half_life=20.0,
    )
    for b in (no_boost, boosted):
        b.update([100, 2000], [5, 5], [0, 0], [20.0, 20.0])

    p_no_boost = no_boost.win_probabilities()[0]
    p_early = boosted.win_probabilities()[0]
    assert p_no_boost == pytest.approx(0.5, abs=0.05)
    assert p_early > 0.60

    # once both arms accumulate many clicks with identical CVR, the CTR boost decays away
    boosted.update([40_000, 800_000], [2000, 2000], [100, 100], [8000.0, 8000.0])
    p_decayed = boosted.win_probabilities()[0]
    assert p_decayed == pytest.approx(0.5, abs=0.08)


def test_bandit_validation_errors():
    with pytest.raises(ValueError):
        HierarchicalThompsonBandit([], [])
    with pytest.raises(ValueError):
        HierarchicalThompsonBandit(["CPA"], [4.0])
    with pytest.raises(ValueError):
        HierarchicalThompsonBandit(["CPC"], [0.0])
    with pytest.raises(ValueError):
        HierarchicalThompsonBandit(["CPC"], [4.0], ctr_prior=(0.0, 10.0))
    with pytest.raises(ValueError):
        HierarchicalThompsonBandit(["CPC"], [4.0], n_samples=0)
    with pytest.raises(ValueError):
        HierarchicalThompsonBandit(["CPC"], [4.0], ctr_boost_weight=-0.1)
    with pytest.raises(ValueError):
        HierarchicalThompsonBandit(["CPC"], [4.0], boost_half_life=0.0)

    b = HierarchicalThompsonBandit(["CPC"], [4.0])
    with pytest.raises(ValueError):
        b.allocate(-10.0)