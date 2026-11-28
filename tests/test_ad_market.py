import numpy as np
import pytest

from src.environment import CHANNELS, AdMarket, AdVariant, _beta_params, make_ads


def test_beta_params_preserves_mean_and_enforces_floor():
    # small mean (X.com) where floor 1/mean > k applies, so alpha == 1
    alpha, beta = _beta_params(0.003, k=100)
    assert alpha == pytest.approx(1.0)
    assert alpha / (alpha + beta) == pytest.approx(0.003)

    # larger mean (Google) where base k=100 applies
    alpha_g, beta_g = _beta_params(0.035, k=100)
    assert alpha_g == pytest.approx(3.5)
    assert beta_g == pytest.approx(96.5)


@pytest.mark.parametrize("bad_mean", [0.0, 1.0, -0.1, 1.2])
def test_beta_params_rejects_invalid_mean(bad_mean):
    with pytest.raises(ValueError):
        _beta_params(bad_mean, k=100)


def test_make_ads_count_channels_and_reproducibility():
    ads_a = make_ads(12, np.random.default_rng(42))
    ads_b = make_ads(12, np.random.default_rng(42))
    assert len(ads_a) == 12
    assert ads_a == ads_b
    assert {ad.channel for ad in ads_a} == set(CHANNELS)


def test_make_ads_means_match_channel_config():
    ads = make_ads(4000, np.random.default_rng(0))
    for name, cfg in CHANNELS.items():
        ch_ads = [ad for ad in ads if ad.channel == name]
        assert np.mean([ad.ctr for ad in ch_ads]) == pytest.approx(cfg["ctr_mean"], rel=0.15)
        assert np.mean([ad.cvr for ad in ch_ads]) == pytest.approx(cfg["cvr_mean"], rel=0.15)


# AdMarket tests
def make_small_market(seed=0):
    ads = [
        AdVariant("LinkedIn", ctr=0.03, cvr=0.06, cost_model="CPC", unit_cost=10.0),
        AdVariant("Reddit", ctr=0.01, cvr=0.04, cost_model="CPM", unit_cost=8.0),
    ]
    return AdMarket(ads, np.random.default_rng(seed))


def test_ad_market_best_arm_ranks_by_calls_per_dollar():
    m = make_small_market()
    assert m.n_arms == 2
    # Arm 0 has higher CTR and CVR, but Arm 1 wins on calls_per_dollar (0.05 vs 0.006)
    assert m.best_arm == 1


def test_ad_market_pull_invariants_and_zero_impressions():
    m = make_small_market()
    assert m.pull(0, 0) == (0, 0, 0.0)
    assert m.pull(1, 0) == (0, 0, 0.0)

    for arm in range(m.n_arms):
        clicks, calls, cost = m.pull(arm, 5_000)
        assert 0 <= calls <= clicks <= 5_000
        assert cost == pytest.approx(m.ads[arm].cost(5_000, clicks))


def test_ad_market_pull_empirical_rates_and_reproducibility():
    a, b = make_small_market(7), make_small_market(7)
    clicks_a, calls_a, cost_a = a.pull(0, 500_000)
    assert (clicks_a, calls_a, cost_a) == b.pull(0, 500_000)
    assert clicks_a / 500_000 == pytest.approx(0.03, rel=0.05)
    assert calls_a / clicks_a == pytest.approx(0.06, rel=0.15)


def test_ad_market_validation_errors():
    with pytest.raises(ValueError):
        AdMarket([], np.random.default_rng(0))

    m = make_small_market()
    with pytest.raises(IndexError):
        m.pull(-1, 100)
    with pytest.raises(IndexError):
        m.pull(2, 100)
    with pytest.raises(ValueError):
        m.pull(0, -1)