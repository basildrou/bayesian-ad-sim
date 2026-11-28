import pytest

from src.environment import AdVariant


def test_cpc_cost_depends_on_clicks_only():
    ad = AdVariant("Google", 0.02, 0.05, "CPC", 4.0)
    assert ad.cost(impressions=10_000, clicks=50) == pytest.approx(200)


def test_cpm_cost_depends_on_impressions_only():
    ad = AdVariant("Reddit", 0.01, 0.05, "CPM", 8.0)
    assert ad.cost(impressions=10_000, clicks=0) == pytest.approx(80)


def test_calls_per_dollar_cpc():
    ad = AdVariant("Google", 0.02, 0.05, "CPC", 4.0)
    assert ad.calls_per_dollar == pytest.approx(0.05 / 4.0)


def test_calls_per_dollar_cpm():
    ad = AdVariant("Reddit", 0.01, 0.05, "CPM", 8.0)
    assert ad.calls_per_dollar == pytest.approx(0.5 / 8.0)


@pytest.mark.parametrize("bad", [
    ("X", 1.5, 0.1, "CPC", 1.0),
    ("X", 0.1, -0.1, "CPC", 1.0),
    ("X", 0.1, 0.1, "CPA", 1.0),
    ("X", 0.1, 0.1, "CPC", 0.0),
])
def test_invalid_ad_raises(bad):
    with pytest.raises(ValueError):
        AdVariant(*bad)