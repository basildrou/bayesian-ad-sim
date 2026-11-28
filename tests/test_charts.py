import numpy as np
import pytest

from charts import (
    ARM_COLORS,
    HEATMAP_COLORSCALE,
    PLOTLY_CONFIG,
    STRATEGY_ORDER,
    build_allocation_heatmap,
    build_calls_chart,
    build_cpd_interval_chart,
    build_hero_takeaway,
    build_posterior_chart,
    build_saved_spend_chart,
    compute_kpis,
    format_ad_label,
    format_comparison_table,
    style_comparison_table,
)
from src.environment import CHANNELS, AdVariant, _beta_params
from src.simulation import SimulationResult, compare_allocators, summarize_results


def _make_demo_ads(n_ads: int = 36, sparsity: float = 1.0, seed: int = 85):
    rng = np.random.default_rng(seed)
    names = list(CHANNELS)
    ads = []
    for i in range(n_ads):
        ch_name = names[i % len(names)]
        ch = CHANNELS[ch_name]
        ads.append(
            AdVariant(
                channel=ch_name,
                ctr=rng.beta(*_beta_params(ch["ctr_mean"], 100.0)),
                cvr=rng.beta(*_beta_params(ch["cvr_mean"] / sparsity, 100.0)),
                cost_model=ch["model"],
                unit_cost=rng.uniform(*ch["unit_cost"]),
            )
        )
    return ads


@pytest.fixture(scope="module")
def sim_bundle():
    ads = _make_demo_ads(n_ads=36, seed=85)
    results = compare_allocators(
        ads,
        daily_budget=180.0,
        n_days=90,
        spend_threshold=50.0,
        seed=85,
        ctr_boost_weight=0.25,
    )
    summary = summarize_results(results)
    return ads, results, summary


def test_format_ad_label():
    ad = AdVariant(
        channel="Reddit", ctr=0.01, cvr=0.03, cost_model="CPM", unit_cost=6.0
    )
    assert format_ad_label(1, 14, ad) == "#1 · Ad 14 · Reddit (CPM)"


def test_compute_kpis_normal_and_zero_calls(sim_bundle):
    ads, results, _ = sim_bundle
    kpis = compute_kpis(
        ads, results, daily_budget=180.0, n_days=90, spend_threshold=50.0
    )
    assert kpis["top_k"] == 5
    assert kpis["winners_killed"] == 1
    assert kpis["killed_value"] == "1 of 5"
    assert kpis["calls_delta"].startswith("+")
    assert "$" in kpis["cac_delta"]
    assert kpis["cac_delta_desc"] == "vs. Heuristic Rules"

    # Zero-call edge case should return "—" instead of "∞"
    small_ads = _make_demo_ads(n_ads=3, seed=1)
    n_days = 5
    zero_res = {
        key: SimulationResult(
            name=key,
            budgets=np.full((n_days, 3), 20.0),
            impressions=np.zeros((n_days, 3), dtype=int),
            clicks=np.zeros((n_days, 3), dtype=int),
            calls=np.zeros((n_days, 3), dtype=int),
            spend=np.full((n_days, 3), 20.0),
            regret=np.full(n_days, 0.5),
            best_cpd=0.05,
        )
        for key in STRATEGY_ORDER
    }
    zero_kpis = compute_kpis(
        small_ads, zero_res, daily_budget=60.0, n_days=n_days, spend_threshold=50.0
    )
    assert zero_kpis["cac_value"] == "—"
    assert zero_kpis["cac_delta"] is None
    assert zero_kpis["top_k"] == 3
    assert zero_kpis["winners_killed"] == 3
    assert zero_kpis["top1_killed"] is True
    assert "killed" in zero_kpis["killed_delta"].lower()


def test_build_hero_takeaway(sim_bundle):
    ads, results, _ = sim_bundle
    text = build_hero_takeaway(ads, results)
    assert "60%+" in text
    assert "Day " in text
    assert "vs. Heuristic Rules." in text


def test_calls_and_saved_charts_static_with_direct_labels(sim_bundle):
    _, results, _ = sim_bundle
    fig_calls = build_calls_chart(results)
    assert len(fig_calls.frames) == 0
    assert fig_calls.layout.showlegend is False
    assert len(fig_calls.layout.annotations) == 3

    fig_saved = build_saved_spend_chart(results)
    assert len(fig_saved.frames) == 0
    assert fig_saved.layout.showlegend is False
    assert len(fig_saved.layout.annotations) == 2

    # Force identical terminal values to ensure annotation de-overlap prevents collision
    same_res = {}
    for k in STRATEGY_ORDER:
        same_res[k] = SimulationResult(
            name=k,
            budgets=np.ones((10, 2)) * 50.0,
            impressions=np.ones((10, 2), dtype=int) * 100,
            clicks=np.ones((10, 2), dtype=int) * 10,
            calls=np.ones((10, 2), dtype=int) * 2,
            spend=np.ones((10, 2)) * 50.0,
            regret=np.ones(10),
            best_cpd=0.05,
        )
    colliding = build_calls_chart(same_res)
    ys = sorted(ann.y for ann in colliding.layout.annotations)
    assert ys[1] > ys[0] and ys[2] > ys[1]


def test_allocation_heatmap_top15_and_all(sim_bundle):
    ads, results, _ = sim_bundle
    bandit = results["bayesian bandit"]

    fig_top, note = build_allocation_heatmap(ads, bandit, top_n=15)
    assert len(fig_top.frames) == 0
    assert len(fig_top.data[0].y) == 15
    assert note is not None and "Showing top 15 of 36 ads" in note
    assert not any("All others" in lbl for lbl in fig_top.data[0].y)
    assert fig_top.data[0].y[-1].startswith("#1 · Ad ")
    assert fig_top.data[0].zmin == 0
    assert fig_top.data[0].zauto is False
    assert fig_top.data[0].colorscale == tuple(
        (c[0], c[1]) for c in HEATMAP_COLORSCALE
    ) or list(fig_top.data[0].colorscale) == [tuple(c) for c in HEATMAP_COLORSCALE]
    assert fig_top.layout.xaxis.showgrid is False
    assert fig_top.layout.yaxis.showgrid is False

    fig_all, note_all = build_allocation_heatmap(ads, bandit, top_n=None)
    assert note_all is None
    assert len(fig_all.data[0].y) == 36
    assert fig_all.layout.height == max(380, 16 * 36 + 70)


def test_posterior_chart_animated_and_omits_frame_x(sim_bundle):
    ads, results, _ = sim_bundle
    bandit = results["bayesian bandit"]

    for stage in ("CVR", "CTR"):
        fig = build_posterior_chart(ads, bandit, stage)
        assert len(fig.frames) == len(bandit.cvr_posteriors)
        assert fig.frames[0].data[0].x is None
        assert fig.frames[0].data[0].y is not None
        assert fig.layout.updatemenus[0].buttons[1].args2 is not None
        assert len(fig.data) == 5
        assert fig.data[0].line.color == ARM_COLORS[0]


def test_charts_disable_pan_zoom_and_crop(sim_bundle):
    ads, results, _ = sim_bundle
    bandit = results["bayesian bandit"]
    assert PLOTLY_CONFIG == {
        "displayModeBar": False,
        "scrollZoom": False,
        "doubleClick": False,
    }
    figs = [
        build_calls_chart(results),
        build_saved_spend_chart(results),
        build_allocation_heatmap(ads, bandit, top_n=15)[0],
        build_posterior_chart(ads, bandit, "CVR"),
        build_cpd_interval_chart(ads, bandit),
    ]
    for fig in figs:
        assert fig.layout.dragmode is False
        assert fig.layout.xaxis.fixedrange is True
        assert fig.layout.yaxis.fixedrange is True


def test_cpd_interval_chart(sim_bundle):
    ads, results, _ = sim_bundle
    bandit = results["bayesian bandit"]
    fig = build_cpd_interval_chart(ads, bandit)
    assert len(fig.frames) == 0
    # 5 arm traces + 1 hidden true rate marker trace
    assert len(fig.data) == 6
    for trace in fig.data[:5]:
        mean = trace.x[0]
        lo, hi, tv = trace.customdata[0]
        assert lo <= mean <= hi
        assert tv > 0
    assert PLOTLY_CONFIG["displayModeBar"] is False


def test_comparison_table_formatting_and_style(sim_bundle):
    _, _, summary = sim_bundle
    df = format_comparison_table(summary)
    assert list(df["Strategy"]) == [
        "Bayesian Bandit",
        "Heuristic Rules",
        "Naive A/B",
    ]
    assert "Wasted Spend Saved ($)" not in df.columns
    assert list(df.columns) == [
        "Strategy",
        "Booked calls",
        "Total spend",
        "Cost per call",
        "Cumulative regret",
        "Wasted spend",
    ]
    html = style_comparison_table(df).to_html()
    assert "Bayesian Bandit" in html
    assert "rgba(59, 130, 246, 0.12)" in html
