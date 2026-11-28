import numpy as np
import streamlit as st

from charts import (
    PLOTLY_CONFIG,
    build_allocation_heatmap,
    build_calls_chart,
    build_cpd_interval_chart,
    build_hero_takeaway,
    build_posterior_chart,
    build_saved_spend_chart,
    compute_kpis,
    format_comparison_table,
    style_comparison_table,
)
from src.environment import CHANNELS, AdVariant, _beta_params
from src.simulation import compare_allocators, summarize_results

st.set_page_config(
    page_title="Revnu Ad Budget Allocator",
    page_icon=":material/analytics:",
    layout="wide",
)

DEFAULT_SETTINGS: dict = {
    "daily_budget": 180,
    "n_ads": 36,
    "n_days": 90,
    "sparsity": 1.0,
    "spend_threshold": 50,
    "ctr_boost_weight": 0.25,
    "seed": 1,
}

SCENARIOS: dict[str, dict] = {
    "Baseline": {
        "seed": 1,
        "note": "Bandit finds a clear winner and locks onto the best ad early",
    },
    "Late breakout": {
        "seed": 9,
        "note": "Early spend favors mid-pack arms, before #1 breaks out after day 60",
    },
    "Knife-edge flip": {
        "seed": 85,
        "note": "A high-CTR Google ad leads early, until a low-CTR Reddit winner flips it around day 30",
    },
    "3-channel": {
        "seed": 67,
        "note": "Bandit rotates budget across X, Google, and Reddit arms (and heuristic rules actually kill the true #1 arm!)",
    },
    "Double reversal": {
        "seed": 72,
        "note": "Two opposite-funnel Reddit contenders trade the lead twice before converging",
    },
    "Late reclamation": {
        "seed": 65,
        "note": "#1 opens ahead, yields to #2 mid-campaign, then reclaims the lead after day 70",
    },
}

SEED_HELP: str = (
    "A seed fixes each simulated ad's hidden CTR, CVR, unit cost, and daily click/call draws"
)

for _k, _v in DEFAULT_SETTINGS.items():
    st.session_state.setdefault(_k, _v)


def _current_scenario() -> str | None:
    market_matches = all(
        st.session_state.get(k) == v
        for k, v in DEFAULT_SETTINGS.items()
        if k != "seed"
    )
    if market_matches:
        current_seed = st.session_state.get("seed")
        for name, cfg in SCENARIOS.items():
            if cfg["seed"] == current_seed:
                return name
    return None


st.session_state.setdefault("scenario_pills", _current_scenario())


def _apply_scenario() -> None:
    name = st.session_state.get("scenario_pills")
    if name in SCENARIOS:
        for k, v in DEFAULT_SETTINGS.items():
            st.session_state[k] = v
        st.session_state["seed"] = SCENARIOS[name]["seed"]
    else:
        cur = _current_scenario()
        if cur is not None:
            st.session_state["scenario_pills"] = cur


def _sync_scenario_from_controls() -> None:
    st.session_state["scenario_pills"] = _current_scenario()


def _reset_defaults() -> None:
    for k, v in DEFAULT_SETTINGS.items():
        st.session_state[k] = v
    st.session_state["scenario_pills"] = "Baseline"


def generate_ads(
    n_ads: int, sparsity: float, rng: np.random.Generator, k: float = 100.0
):
    """Generate synthetic ads with CVR scaled down by the funnel sparsity multiplier."""
    names = list(CHANNELS)
    ads = []
    for i in range(n_ads):
        name = names[i % len(names)]
        ch = CHANNELS[name]
        sparse_cvr_mean = ch["cvr_mean"] / sparsity
        ads.append(
            AdVariant(
                channel=name,
                ctr=rng.beta(*_beta_params(ch["ctr_mean"], k)),
                cvr=rng.beta(*_beta_params(sparse_cvr_mean, k)),
                cost_model=ch["model"],
                unit_cost=rng.uniform(*ch["unit_cost"]),
            )
        )
    return ads


@st.cache_data(max_entries=128, show_spinner="Running Monte Carlo simulation...")
def run_cached_experiment(
    n_ads: int,
    daily_budget: float,
    n_days: int,
    sparsity: float,
    spend_threshold: float,
    ctr_boost_weight: float,
    seed: int,
):
    ads = generate_ads(n_ads, sparsity, np.random.default_rng(seed))
    results = compare_allocators(
        ads,
        daily_budget=daily_budget,
        n_days=n_days,
        spend_threshold=spend_threshold,
        seed=seed,
        ctr_boost_weight=ctr_boost_weight,
    )
    summary = summarize_results(results)
    return ads, results, summary


def _how_it_works_html() -> str:
    return """<style>
.st-key-hero_stage {
    position: relative;
    --how-w: clamp(255px, 24.5%, 330px);
    --how-gap: 16px;
}
.st-key-hero_header {
    padding-right: calc(var(--how-w) + var(--how-gap));
    padding-bottom: 1rem;
    box-sizing: border-box;
}
.st-key-hero_content {
    box-sizing: border-box;
    width: 100%;
    padding-right: 0;
}
.st-key-hero_stage:has(details.how-drawer[open]) .st-key-hero_content {
    padding-right: calc(var(--how-w) + var(--how-gap));
}
.st-key-how_slot {
    position: absolute;
    top: 44px;
    bottom: 0;
    right: 0;
    width: var(--how-w);
    z-index: 5;
    pointer-events: none;
}
.st-key-how_slot :is(div:not(.how-drawer-body):not(.how-drawer-body *)) {
    height: 100%;
}
details.how-drawer {
    interpolate-size: allow-keywords;
    pointer-events: auto;
    display: flex;
    flex-direction: column;
    box-sizing: border-box;
    block-size: 40px;
    overflow: hidden;
    background: light-dark(#FFFFFF, #09090B);
    border: 1px solid light-dark(#E4E4E7, #27272A);
    border-radius: 6px;
    color: light-dark(#09090B, #FAFAFA);
}
details.how-drawer[open] {
    block-size: 100%;
}
details.how-drawer > summary {
    list-style: none;
    box-sizing: border-box;
    height: 38px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0 14px;
    font-size: 0.875rem;
    font-weight: 500;
    cursor: pointer;
    user-select: none;
    border-radius: 5px;
}
details.how-drawer[open] > summary {
    border-radius: 5px 5px 0 0;
}
details.how-drawer > summary::-webkit-details-marker {
    display: none;
}
details.how-drawer > summary:hover {
    background: light-dark(#F4F4F5, #18181B);
}
details.how-drawer > summary::before {
    content: "";
    width: 6px;
    height: 6px;
    flex-shrink: 0;
    border-right: 1.75px solid currentColor;
    border-bottom: 1.75px solid currentColor;
    rotate: -45deg;
    opacity: 0.72;
}
details.how-drawer[open] > summary::before {
    rotate: 45deg;
}
details.how-drawer::details-content {
    display: flex;
    flex-direction: column;
    flex: 1 1 auto;
    min-height: 0;
    overflow-y: auto;
    contain: layout;
    opacity: 0;
}
details.how-drawer[open]::details-content {
    opacity: 1;
}
.how-drawer-body {
    box-sizing: border-box;
    flex: 1 0 auto;
    border-top: 1px solid light-dark(#E4E4E7, #27272A);
    padding: 18px 16px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 16px;
    font-size: 0.85rem;
    line-height: 1.58;
    color: light-dark(#3F3F46, #D4D4D8);
}
.how-step + .how-step {
    padding-top: 16px;
    border-top: 1px solid light-dark(#F4F4F5, #1F1F23);
}
.how-step-title {
    display: block;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: light-dark(#71717A, #A1A1AA);
    margin-bottom: 6px;
}
.how-step p {
    margin: 0;
}
@media (prefers-reduced-motion: no-preference) {
    .st-key-hero_content {
        transition: padding-right 210ms cubic-bezier(0.22, 1, 0.36, 1) 160ms;
    }
    .st-key-hero_stage:has(details.how-drawer[open]) .st-key-hero_content {
        transition: padding-right 200ms cubic-bezier(0.22, 1, 0.36, 1) 0ms;
    }
    details.how-drawer > summary::before {
        transition: rotate 200ms ease;
    }
    details.how-drawer {
        transition: block-size 190ms cubic-bezier(0.4, 0, 0.2, 1) 0ms;
    }
    details.how-drawer[open] {
        transition: block-size 260ms cubic-bezier(0.22, 1, 0.36, 1) 160ms;
    }
    details.how-drawer::details-content {
        transition:
            opacity 120ms ease-in 0ms,
            content-visibility 190ms allow-discrete 0ms;
    }
    details.how-drawer[open]::details-content {
        transition:
            opacity 200ms ease-out 180ms,
            content-visibility 260ms allow-discrete 160ms;
    }
}
@media (max-width: 900px) {
    .st-key-hero_header,
    .st-key-hero_content,
    .st-key-hero_stage:has(details.how-drawer[open]) .st-key-hero_content {
        padding-right: 0;
        padding-bottom: 0;
    }
    .st-key-how_slot {
        position: static;
        top: auto;
        bottom: auto;
        width: 100%;
        height: auto;
        pointer-events: auto;
    }
    .st-key-how_slot :is(div:not(.how-drawer-body):not(.how-drawer-body *)) {
        height: auto;
    }
    details.how-drawer[open] {
        block-size: auto;
    }
}
</style>
<details class="how-drawer">
  <summary>How the model works</summary>
  <div class="how-drawer-body">
    <section class="how-step">
      <span class="how-step-title">preface &middot; Why rules fail</span>
      <p>With 20+ ads on a $50&ndash;$200/day budget, booked calls are sparse. Equal allocation wastes budget on weak ads, while hard kill rules (say, "kill an ad after $50 spent with 0 calls") will still cut over 1 in 5 real winners due to Poisson noise (<em>e</em><sup>&minus;1.5</sup> &approx; 22%).</p>
    </section>
    <section class="how-step">
      <span class="how-step-title">01 &middot; Two-stage Thompson Sampling</span>
      <p>Each ad tracks its own two Beta-Binomial stages: impressions to clicks (CTR) and clicks to calls (CVR). Every simulated day, 2,000 Monte Carlo draws score CPC and CPM ads by calls per dollar, and allocate tomorrow's budget by probability it is a winning ad.</p>
    </section>
    <section class="how-step">
      <span class="how-step-title">02 &middot; Combatting a cold start</span>
      <p>Early on, a small decaying CTR boost keeps promising high-CTR ads from starving before their first calls land due to lucky low-CTR ads. This then fades toward zero as clicks grow so boosted clicks never beat actual booked calls.</p>
    </section>
  </div>
</details>"""


with st.sidebar:
    st.subheader("Market controls")
    daily_budget = st.slider(
        "Daily budget ($)",
        min_value=50,
        max_value=200,
        step=10,
        key="daily_budget",
        on_change=_sync_scenario_from_controls,
    )
    n_ads = st.slider(
        "Ad variants",
        min_value=8,
        max_value=48,
        step=4,
        key="n_ads",
        on_change=_sync_scenario_from_controls,
    )
    n_days = st.slider(
        "Campaign horizon (days)",
        min_value=14,
        max_value=90,
        step=1,
        key="n_days",
        on_change=_sync_scenario_from_controls,
    )
    sparsity = st.slider(
        "Funnel sparsity",
        min_value=1.0,
        max_value=5.0,
        step=0.5,
        format="%.1fx",
        key="sparsity",
        on_change=_sync_scenario_from_controls,
        help="Divides each channel's mean click-to-call CVR by this factor (higher = rarer booked calls).",
    )

    with st.expander("Advanced"):
        spend_threshold = st.slider(
            "Heuristic kill threshold ($)",
            min_value=20,
            max_value=150,
            step=10,
            key="spend_threshold",
            on_change=_sync_scenario_from_controls,
        )
        ctr_boost_weight = st.slider(
            "Upper-funnel CTR boost",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            key="ctr_boost_weight",
            on_change=_sync_scenario_from_controls,
        )
        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=9999,
            step=1,
            key="seed",
            on_change=_sync_scenario_from_controls,
        )

    st.button("Reset to defaults", width="stretch", on_click=_reset_defaults)

ads, results, summary = run_cached_experiment(
    n_ads=int(n_ads),
    daily_budget=float(daily_budget),
    n_days=int(n_days),
    sparsity=float(sparsity),
    spend_threshold=float(spend_threshold),
    ctr_boost_weight=float(ctr_boost_weight),
    seed=int(seed),
)
bandit = results["bayesian bandit"]


@st.fragment
def render_hero_section(ads, results) -> None:
    with st.container(border=True):
        with st.container(
            horizontal=True,
            vertical_alignment="center",
            horizontal_alignment="distribute",
        ):
            metric_choice = st.session_state.get("hero_metric", "Booked calls")
            if metric_choice == "Booked calls":
                st.subheader(
                    "Cumulative booked calls",
                    help="Running total of booked calls captured by each strategy across the campaign.",
                )
            else:
                st.subheader(
                    "Wasted spend saved vs. Naive A/B",
                    help="Cumulative oracle waste avoided in dollars relative to an equal-split Naive A/B baseline.",
                )
            metric_choice = st.segmented_control(
                "Hero chart",
                options=["Booked calls", "Spend saved"],
                default="Booked calls",
                required=True,
                label_visibility="collapsed",
                key="hero_metric",
            )
        st.caption(build_hero_takeaway(ads, results))
        if metric_choice == "Booked calls":
            st.plotly_chart(
                build_calls_chart(results),
                config=PLOTLY_CONFIG,
                alt="Cumulative booked calls over time comparing Bayesian Bandit, Heuristic Rules, and Naive A/B",
            )
        else:
            st.plotly_chart(
                build_saved_spend_chart(results),
                config=PLOTLY_CONFIG,
                alt="Cumulative wasted ad spend saved in dollars relative to Naive A/B",
            )


with st.container(key="hero_stage", gap=None):
    with st.container(key="hero_header", gap="xxsmall"):
        st.title("Ad budget allocator")
        st.caption("Hierarchical Thompson Sampling · Beta-Binomial · CPC + CPM Channels ")

    with st.container(key="hero_content"):
        kpis = compute_kpis(
            ads,
            results,
            daily_budget=float(daily_budget),
            n_days=int(n_days),
            spend_threshold=float(spend_threshold),
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Booked calls",
            kpis["calls_value"],
            delta=kpis["calls_delta"],
            delta_description="vs. Heuristic Rules",
            border=True,
            height="stretch",
        )
        c2.metric(
            "Cost per booked call",
            kpis["cac_value"],
            delta=kpis["cac_delta"],
            delta_color=kpis["cac_delta_color"],
            delta_arrow=kpis["cac_delta_arrow"],
            delta_description=kpis["cac_delta_desc"],
            help=kpis["cac_help"],
            border=True,
            height="stretch",
        )
        c3.metric(
            "Wasted spend saved",
            kpis["saved_value"],
            delta=kpis["saved_delta"],
            delta_description="vs. Heuristic Rules",
            border=True,
            height="stretch",
        )
        c4.metric(
            "Winners killed by rules",
            kpis["killed_value"],
            delta=kpis["killed_delta"],
            delta_color="normal" if kpis["winners_killed"] > 0 else "off",
            delta_arrow="off",
            help=(
                f"How many of the top {kpis['top_k']} true ads Heuristic Rules permanently paused after spending "
                f"${spend_threshold} with zero booked calls."
            ),
            border=True,
            height="stretch",
        )

        render_hero_section(ads, results)

    with st.container(key="how_slot"):
        st.html(_how_it_works_html())


@st.fragment
def render_allocation_tab(
    ads, bandit, active_scenario: str | None, seed: int
) -> None:
    with st.container(border=True):
        with st.container(
            horizontal=True,
            vertical_alignment="center",
            horizontal_alignment="distribute",
        ):
            with st.container(
                horizontal=True,
                vertical_alignment="center",
                gap="small",
                width="content",
            ):
                st.subheader(
                    "Bandit budget allocation over time",
                    help="Daily budget split across ad variants. Ranks on the left reflect hidden ground-truth calls per dollar.",
                    width="content",
                )
                if active_scenario:
                    st.badge(f"{active_scenario} · Seed {seed}", color="blue")
                else:
                    st.badge(f"Custom · Seed {seed}", color="gray")
            scope = st.segmented_control(
                "Ads shown",
                options=["Top 15", "All ads"],
                default="Top 15",
                required=True,
                label_visibility="collapsed",
                key="heatmap_scope",
            )
        top_n = 15 if scope == "Top 15" else None
        fig, note = build_allocation_heatmap(ads, bandit, top_n=top_n)
        if note:
            st.caption(note)
        st.plotly_chart(
            fig,
            config=PLOTLY_CONFIG,
            alt="Heatmap of daily Bayesian Bandit budget allocation across ad variants",
        )


@st.fragment
def render_posteriors_tab(ads, bandit) -> None:
    if st.session_state.get("posterior_stage") not in (
        "CVR",
        "CTR",
        "Calls / $100",
    ):
        st.session_state["posterior_stage"] = "CVR"
    with st.container(border=True):
        with st.container(
            horizontal=True,
            vertical_alignment="center",
            horizontal_alignment="distribute",
        ):
            stage = st.session_state.get("posterior_stage", "CVR")
            if stage == "Calls / $100":
                st.subheader(
                    "Posterior expected calls per $100 (final day)",
                    help="Posterior mean and 90% credible interval from Monte Carlo funnel draws vs. hidden ground-truth rates (diamonds).",
                )
            else:
                st.subheader(
                    "Beta posterior evolution",
                    help="Top 5 ads by hidden true calls per dollar. Dotted lines show ground truth; press ▶ or drag the Day slider.",
                )
            stage = st.segmented_control(
                "Posterior view",
                options=["CVR", "CTR", "Calls / $100"],
                required=True,
                label_visibility="collapsed",
                key="posterior_stage",
            )
        if stage == "Calls / $100":
            st.plotly_chart(
                build_cpd_interval_chart(ads, bandit),
                config=PLOTLY_CONFIG,
                alt="Final-day 90% credible intervals for expected booked calls per $100 across the top 5 ad variants",
            )
        else:
            st.plotly_chart(
                build_posterior_chart(ads, bandit, stage=stage),
                config=PLOTLY_CONFIG,
                alt="Animated Beta posterior density curves for the top five ad variants across the campaign",
            )


def render_comparison_tab(summary) -> None:
    with st.container(border=True):
        st.subheader(
            "Strategy comparison",
            help="Full-campaign totals across all three allocation strategies.",
        )
        df = format_comparison_table(summary)
        st.dataframe(
            style_comparison_table(df),
            hide_index=True,
            placeholder="—",
            column_config={
                "Booked calls": st.column_config.NumberColumn(format="%d"),
                "Total spend": st.column_config.NumberColumn(format="$%.2f"),
                "Cost per call": st.column_config.NumberColumn(format="$%.2f"),
                "Cumulative regret": st.column_config.NumberColumn(
                    format="%.1f calls",
                    help="Expected booked calls lost vs. an oracle that puts 100% of budget on the best ad from Day 1.",
                ),
                "Wasted spend": st.column_config.NumberColumn(
                    format="$%.2f",
                    help="Dollar equivalent of cumulative regret (regret divided by the oracle's calls per dollar).",
                ),
            },
            alt="Full comparison table of booked calls, spend, cost per call, cumulative regret, and wasted spend across allocators",
        )


active_scenario = _current_scenario()
with st.container(gap="xxsmall"):
    st.markdown("**Seeds**", help=SEED_HELP, width="content")
    st.pills(
        "Seeds",
        options=list(SCENARIOS),
        key="scenario_pills",
        on_change=_apply_scenario,
        label_visibility="collapsed",
    )
    if active_scenario:
        st.caption(SCENARIOS[active_scenario]["note"])
    else:
        st.caption(
            f"Custom settings · {n_ads} ads · ${daily_budget}/day · {n_days} days · {sparsity:.1f}x sparsity · Seed {seed}"
        )

tab_alloc, tab_post, tab_table = st.tabs(
    ["Budget allocation", "Beta posteriors", "Strategy comparison"]
)
with tab_alloc:
    render_allocation_tab(
        ads, bandit, active_scenario=active_scenario, seed=int(seed)
    )
with tab_post:
    render_posteriors_tab(ads, bandit)
with tab_table:
    render_comparison_tab(summary)
