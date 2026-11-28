import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import beta as beta_dist

PLOTLY_CONFIG: dict = {
    "displayModeBar": False,
    "scrollZoom": False,
    "doubleClick": False,
}

STRATEGY_ORDER: tuple[str, ...] = (
    "bayesian bandit",
    "heuristic rules",
    "naive A/B",
)

STRATEGY_STYLE: dict[str, dict] = {
    "bayesian bandit": {
        "label": "Bayesian Bandit",
        "color": "#3B82F6",
        "dash": "solid",
        "width": 3,
    },
    "heuristic rules": {
        "label": "Heuristic Rules",
        "color": "#F59E0B",
        "dash": "solid",
        "width": 2,
    },
    "naive A/B": {
        "label": "Naive A/B",
        "color": "#71717A",
        "dash": "dash",
        "width": 2,
    },
}

ARM_COLORS: list[str] = ["#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]

# Alpha-transparent blue composites cleanly over Light/Dark plot_bgcolor without rerun
HEATMAP_COLORSCALE: list = [
    [0.0, "rgba(59, 130, 246, 0.0)"],
    [0.15, "rgba(59, 130, 246, 0.22)"],
    [0.45, "rgba(59, 130, 246, 0.55)"],
    [0.75, "rgba(59, 130, 246, 0.82)"],
    [1.0, "rgba(59, 130, 246, 1.0)"],
]


def format_ad_label(rank: int, arm: int, ad) -> str:
    """Return compact human-readable label preserving true rank and billing model."""
    return f"#{rank} · Ad {arm} · {ad.channel} ({ad.cost_model})"


def _top_arm_indices(ads, k: int | None = None) -> np.ndarray:
    """Return arm indices sorted descending by hidden ground-truth calls per dollar."""
    order = np.argsort([ad.calls_per_dollar for ad in ads])[::-1]
    return order[:k] if k is not None else order


def _deoverlap_y(
    ys: list[float], y_min: float, y_max: float, min_frac: float = 0.085
) -> list[float]:
    """Spread vertical annotation positions apart so direct line labels never collide."""
    if len(ys) <= 1:
        return list(ys)
    span = max(y_max - y_min, 1e-6)
    min_gap = span * min_frac
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = [max(float(ys[i]), y_min) for i in order]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + min_gap)
    if placed[-1] > y_max:
        placed[-1] = y_max
        for i in range(len(placed) - 2, -1, -1):
            placed[i] = min(placed[i], placed[i + 1] - min_gap)
        if placed[0] < y_min:
            placed[0] = y_min
    result = [0.0] * len(ys)
    for idx, val in zip(order, placed):
        result[idx] = val
    return result


def _static_layout(height: int, *, margin: dict | None = None, **extra) -> dict:
    """Build consistent layout defaults for non-animated charts."""
    return {
        "height": height,
        "margin": margin or {"t": 18, "l": 12, "r": 12, "b": 12},
        "dragmode": False,
        **extra,
    }


def _animation_controls(
    labels: list[str],
    duration: int = 80,
    redraw: bool = False,
    transition_duration: int = 45,
) -> tuple[list[dict], list[dict]]:
    """Build Plotly Play/Pause controls and a live-drag Day slider."""
    play_args = [
        None,
        {
            "frame": {"duration": duration, "redraw": redraw},
            "transition": {
                "duration": 0 if redraw else transition_duration,
                "easing": "linear",
            },
            "fromcurrent": True,
            "mode": "immediate",
        },
    ]
    pause_args = [
        [None],
        {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"},
    ]
    step_frame_dur = 0 if redraw else 1
    sliders = [
        {
            "active": len(labels) - 1,
            "x": 0.25,
            "len": 0.75,
            "y": 0,
            "yanchor": "top",
            "pad": {"t": 54},
            "currentvalue": {"prefix": "Day ", "visible": True},
            "transition": {"duration": 0},
            "steps": [
                {
                    "label": lbl,
                    "method": "animate",
                    "args": [
                        [lbl],
                        {
                            "frame": {"duration": step_frame_dur, "redraw": redraw},
                            "transition": {"duration": step_frame_dur},
                            "mode": "immediate",
                        },
                    ],
                }
                for lbl in labels
            ],
        }
    ]
    updatemenus = [
        {
            "type": "buttons",
            "direction": "left",
            "active": -1,
            "x": 0.0,
            "y": 0,
            "xanchor": "left",
            "yanchor": "top",
            "pad": {"t": 68},
            "showactive": True,
            "buttons": [
                {"label": "▶", "method": "animate", "args": play_args},
                {
                    "label": "⏸",
                    "method": "animate",
                    "args": pause_args,
                    "args2": play_args,
                },
            ],
        }
    ]
    return sliders, updatemenus


def compute_kpis(
    ads,
    results: dict,
    daily_budget: float,
    n_days: int,
    spend_threshold: float,
) -> dict:
    """Compute top-row founder KPI values anchored against Heuristic Rules."""
    bandit = results["bayesian bandit"]
    heuristic = results["heuristic rules"]

    calls_delta = bandit.total_calls - heuristic.total_calls

    bandit_cac_finite = np.isfinite(bandit.cac)
    heur_cac_finite = np.isfinite(heuristic.cac)
    cac_value = f"${bandit.cac:,.2f}" if bandit_cac_finite else "—"
    if bandit_cac_finite and heur_cac_finite:
        cac_diff = bandit.cac - heuristic.cac
        if abs(round(cac_diff, 2)) == 0.0:
            cac_delta = "$0.00"
        elif cac_diff < 0:
            cac_delta = f"-${abs(cac_diff):,.2f}"
        else:
            cac_delta = f"+${cac_diff:,.2f}"
        cac_delta_color = "inverse"
        cac_delta_arrow = "auto"
        cac_delta_desc = "vs. Heuristic Rules"
    elif bandit_cac_finite:
        cac_delta = "Heuristic booked 0"
        cac_delta_color = "off"
        cac_delta_arrow = "off"
        cac_delta_desc = None
    else:
        cac_delta = None
        cac_delta_color = "off"
        cac_delta_arrow = "off"
        cac_delta_desc = None

    cac_help = (
        "Average total ad spend divided by booked calls for the Bayesian Bandit."
        if bandit_cac_finite
        else "No booked calls recorded yet under these settings."
    )

    saved = heuristic.wasted_spend - bandit.wasted_spend
    if round(saved) == 0:
        saved_value = "$0"
    elif saved > 0:
        saved_value = f"${saved:,.0f}"
    else:
        saved_value = f"-${abs(saved):,.0f}"

    total_budget = max(daily_budget * n_days, 1e-9)
    saved_pct = 100.0 * saved / total_budget
    saved_delta = (
        "0% of budget" if round(saved_pct) == 0 else f"{saved_pct:+.0f}% of budget"
    )

    top_k = min(5, len(ads))
    top_arms = _top_arm_indices(ads, top_k)
    heur_spend = heuristic.spend.sum(axis=0)
    heur_calls = heuristic.calls.sum(axis=0)
    killed_mask = (heur_spend[top_arms] >= spend_threshold) & (heur_calls[top_arms] == 0)
    winners_killed = int(killed_mask.sum())
    top1_killed = bool(killed_mask[0]) if top_k > 0 else False

    if top1_killed:
        killed_delta = "#1 arm killed · Bandit kept all"
    elif winners_killed > 0:
        killed_delta = f"Bandit kept all {top_k}"
    else:
        killed_delta = "None killed this run"

    return {
        "calls_value": f"{bandit.total_calls:,}",
        "calls_delta": f"{calls_delta:+d}",
        "cac_value": cac_value,
        "cac_delta": cac_delta,
        "cac_delta_color": cac_delta_color,
        "cac_delta_arrow": cac_delta_arrow,
        "cac_delta_desc": cac_delta_desc,
        "cac_help": cac_help,
        "saved_value": saved_value,
        "saved_delta": saved_delta,
        "top_k": top_k,
        "winners_killed": winners_killed,
        "top1_killed": top1_killed,
        "killed_value": f"{winners_killed} of {top_k}",
        "killed_delta": killed_delta,
    }


def build_hero_takeaway(ads, results: dict) -> str:
    """Build a dynamic 1-line narrative summary under the hero chart header."""
    bandit = results["bayesian bandit"]
    top_k = min(3, len(ads))
    top_arms = _top_arm_indices(ads, top_k)
    daily_totals = np.maximum(bandit.budgets.sum(axis=1), 1e-9)
    top_share = bandit.budgets[:, top_arms].sum(axis=1) / daily_totals
    locked_days = np.flatnonzero(top_share >= 0.60)
    lock_day = int(locked_days[0]) + 1 if locked_days.size > 0 else None

    saved = results["heuristic rules"].wasted_spend - bandit.wasted_spend
    if round(saved) >= 0:
        savings_phrase = (
            f"saving ${max(saved, 0.0):,.0f} in wasted spend vs. Heuristic Rules."
        )
    else:
        savings_phrase = (
            f"trailing Heuristic Rules by ${abs(saved):,.0f} in wasted spend."
        )

    if lock_day is not None:
        return f"Bandit put 60%+ of daily spend into the top {top_k} ads by Day {lock_day}, {savings_phrase}"
    return (
        f"By Day {len(top_share)}, the bandit put {100.0 * top_share[-1]:.0f}% of daily spend "
        f"into the top {top_k} ads, {savings_phrase}"
    )


def format_comparison_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Format strategy comparison table with clean display labels and sentence case."""
    ordered_keys = [k for k in STRATEGY_ORDER if k in summary.index]
    extra_keys = [k for k in summary.index if k not in STRATEGY_ORDER]
    ordered = summary.reindex(ordered_keys + extra_keys)

    return pd.DataFrame(
        {
            "Strategy": [
                STRATEGY_STYLE.get(str(k), {}).get("label", str(k))
                for k in ordered.index
            ],
            "Booked calls": ordered["Total Calls"].astype(int).to_numpy(),
            "Total spend": ordered["Total Spend ($)"].astype(float).to_numpy(),
            "Cost per call": ordered["CAC ($/Call)"]
            .replace([np.inf, -np.inf], np.nan)
            .to_numpy(),
            "Cumulative regret": ordered["Cumulative Regret"].astype(float).to_numpy(),
            "Wasted spend": ordered["Wasted Spend ($)"].astype(float).to_numpy(),
        }
    )


def style_comparison_table(df: pd.DataFrame):
    """Highlight the Bayesian Bandit row cleanly across Light and Dark themes."""

    def _highlight_bandit(row: pd.Series) -> list[str]:
        style = (
            "background-color: rgba(59, 130, 246, 0.12); font-weight: 600;"
            if row["Strategy"] == "Bayesian Bandit"
            else ""
        )
        return [style] * len(row)

    return df.style.apply(_highlight_bandit, axis=1)


def build_calls_chart(results: dict) -> go.Figure:
    """Build static cumulative booked calls line chart with direct end-of-line labels."""
    n_days = len(next(iter(results.values())).regret)
    days = np.arange(1, n_days + 1)
    cum = {key: np.cumsum(results[key].calls.sum(axis=1)) for key in STRATEGY_ORDER}
    y_max = max(max(float(s[-1]) for s in cum.values()) * 1.12, 1.0)

    fig = go.Figure(
        data=[
            go.Scatter(
                x=days,
                y=cum[key],
                mode="lines",
                name=style["label"],
                line={
                    "color": style["color"],
                    "dash": style["dash"],
                    "width": style["width"],
                },
            )
            for key, style in STRATEGY_STYLE.items()
        ]
    )

    end_ys = [float(cum[k][-1]) for k in STRATEGY_ORDER]
    label_ys = _deoverlap_y(end_ys, 0.0, y_max * 0.96)
    for key, end_y, label_y in zip(STRATEGY_ORDER, end_ys, label_ys):
        style = STRATEGY_STYLE[key]
        fig.add_annotation(
            x=n_days,
            y=label_y,
            text=f"<b>{style['label']}</b> · {int(end_y):,}",
            showarrow=False,
            xanchor="left",
            xshift=8,
            font={"color": style["color"], "size": 12},
        )

    x_range = [0.5, 1.5] if n_days == 1 else [1, n_days]
    fig.update_layout(
        **_static_layout(
            height=360,
            margin={"t": 16, "l": 12, "r": 165, "b": 12},
            showlegend=False,
            hovermode="x unified",
            xaxis={"title": "Day", "range": x_range, "fixedrange": True},
            yaxis={
                "title": "Cumulative booked calls",
                "range": [0, y_max],
                "fixedrange": True,
            },
        )
    )
    return fig


def build_saved_spend_chart(results: dict) -> go.Figure:
    """Build static wasted spend saved vs. Naive A/B chart with direct labels."""
    naive_wasted = results["naive A/B"].daily_wasted_spend
    n_days = len(naive_wasted)
    days = np.arange(1, n_days + 1)
    keys = ("bayesian bandit", "heuristic rules")
    cum_saved = {
        key: np.cumsum(naive_wasted - results[key].daily_wasted_spend) for key in keys
    }
    all_vals = np.concatenate(list(cum_saved.values()))
    y_min = min(0.0, float(all_vals.min()) * 1.12)
    y_max = max(float(all_vals.max()) * 1.12, 10.0)

    fig = go.Figure(
        data=[
            go.Scatter(
                x=days,
                y=cum_saved[key],
                mode="lines",
                name=STRATEGY_STYLE[key]["label"],
                fill="tozeroy" if key == "bayesian bandit" else None,
                fillcolor="rgba(59, 130, 246, 0.12)"
                if key == "bayesian bandit"
                else None,
                line={
                    "color": STRATEGY_STYLE[key]["color"],
                    "width": STRATEGY_STYLE[key]["width"],
                },
            )
            for key in keys
        ]
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#71717A", line_width=1)

    end_ys = [float(cum_saved[k][-1]) for k in keys]
    label_ys = _deoverlap_y(end_ys, y_min * 0.94, y_max * 0.94)
    for key, end_y, label_y in zip(keys, end_ys, label_ys):
        style = STRATEGY_STYLE[key]
        val_str = f"${abs(end_y):,.0f}" if round(end_y) >= 0 else f"-${abs(end_y):,.0f}"
        fig.add_annotation(
            x=n_days,
            y=label_y,
            text=f"<b>{style['label']}</b> · {val_str}",
            showarrow=False,
            xanchor="left",
            xshift=8,
            font={"color": style["color"], "size": 12},
        )

    x_range = [0.5, 1.5] if n_days == 1 else [1, n_days]
    fig.update_layout(
        **_static_layout(
            height=360,
            margin={"t": 16, "l": 12, "r": 185, "b": 12},
            showlegend=False,
            hovermode="x unified",
            xaxis={"title": "Day", "range": x_range, "fixedrange": True},
            yaxis={
                "title": "Wasted spend saved ($)",
                "tickprefix": "$",
                "range": [y_min, y_max],
                "fixedrange": True,
            },
        )
    )
    return fig


def build_allocation_heatmap(
    ads, bandit, top_n: int | None = 15
) -> tuple[go.Figure, str | None]:
    """Build static allocation heatmap across top/all ad variants."""
    n_days = bandit.budgets.shape[0]
    days = np.arange(1, n_days + 1)
    note: str | None = None

    desc = _top_arm_indices(ads)
    total_ads = len(ads)
    if top_n is not None and total_ads > top_n:
        shown = desc[:top_n]
        total_spend = float(bandit.budgets.sum())
        top_spend = float(bandit.budgets[:, shown].sum())
        share_pct = 100.0 * top_spend / total_spend if total_spend > 0 else 0.0
        note = (
            f"Showing top {top_n} of {total_ads} ads by hidden true calls/$ "
            f"({share_pct:.0f}% of total bandit spend)."
        )
    else:
        shown = desc

    plot_order = shown[::-1]
    rank_lookup = {int(arm): rank + 1 for rank, arm in enumerate(desc)}
    z = bandit.budgets[:, plot_order].T
    y_labels = [
        format_ad_label(rank_lookup[int(arm)], int(arm), ads[int(arm)])
        for arm in plot_order
    ]
    n_rows = len(shown)
    height = (
        max(340, 22 * n_rows + 70)
        if n_rows <= 15
        else max(380, 16 * n_rows + 70)
    )

    z = np.round(z, 2)
    z_max = max(float(z.max()), 1.0)

    fig = go.Figure(
        data=go.Heatmap(
            x=days,
            y=y_labels,
            z=z,
            zmin=0,
            zmax=z_max,
            zauto=False,
            colorscale=HEATMAP_COLORSCALE,
            colorbar={"title": "$ / day"},
            hovertemplate="Day %{x}<br>%{y}<br>Allocated: $%{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_static_layout(
            height=height,
            margin={"t": 12, "l": 12, "r": 12, "b": 12},
            xaxis={
                "title": "Day",
                "range": [0.5, n_days + 0.5],
                "showgrid": False,
                "zeroline": False,
                "fixedrange": True,
            },
            yaxis={
                "title": "True rank · Ad",
                "showgrid": False,
                "zeroline": False,
                "fixedrange": True,
            },
        )
    )
    return fig, note


def build_posterior_chart(ads, bandit, stage: str) -> go.Figure:
    """Build animated Beta posterior density curves for the top 5 true ads."""
    is_cvr = stage.startswith("CVR")
    posteriors = bandit.cvr_posteriors if is_cvr else bandit.ctr_posteriors
    max_day = len(posteriors) - 1

    top_arms = _top_arm_indices(ads, min(5, len(ads)))
    true_vals = [ads[int(i)].cvr if is_cvr else ads[int(i)].ctr for i in top_arms]
    labels = [
        format_ad_label(rank + 1, int(arm), ads[int(arm)])
        for rank, arm in enumerate(top_arms)
    ]

    a0, b0 = posteriors[0]
    x_max = min(
        1.0,
        max(float(beta_dist.ppf(0.98, a0[0], b0[0])), 1.5 * max(true_vals), 0.02),
    )
    x = np.linspace(1e-5, x_max, 200)

    a_arr = np.array(
        [[float(alphas[int(arm)]) for arm in top_arms] for alphas, _ in posteriors]
    )
    b_arr = np.array(
        [[float(betas[int(arm)]) for arm in top_arms] for _, betas in posteriors]
    )
    y_all = np.round(
        beta_dist.pdf(x[None, None, :], a_arr[:, :, None], b_arr[:, :, None]), 3
    )
    y_max = max(float(np.nanmax(y_all)) * 1.08, 1.0)

    fig = go.Figure(
        data=[
            go.Scatter(
                x=x,
                y=y_all[max_day, rank],
                mode="lines",
                name=labels[rank],
                line={"color": ARM_COLORS[rank % len(ARM_COLORS)], "width": 2.5},
            )
            for rank in range(len(top_arms))
        ],
        frames=[
            go.Frame(
                name=str(d),
                data=[go.Scatter(y=y_all[d, rank]) for rank in range(len(top_arms))],
            )
            for d in range(max_day + 1)
        ],
    )

    for rank, tv in enumerate(true_vals):
        fig.add_vline(
            x=tv,
            line_dash="dot",
            line_color=ARM_COLORS[rank % len(ARM_COLORS)],
            opacity=0.6,
        )

    sliders, updatemenus = _animation_controls(
        [str(d) for d in range(max_day + 1)],
        duration=80,
        redraw=False,
        transition_duration=45,
    )

    fig.update_layout(
        xaxis={
            "title": "Click-to-call CVR" if is_cvr else "Impression-to-click CTR",
            "tickformat": ".1%",
            "range": [0, x_max],
            "fixedrange": True,
        },
        yaxis={
            "title": "Posterior density",
            "range": [0, y_max],
            "fixedrange": True,
        },
        dragmode=False,
        hovermode="x unified",
        height=460,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        margin={"t": 40, "l": 12, "r": 12, "b": 125},
        sliders=sliders,
        updatemenus=updatemenus,
    )
    return fig


def build_cpd_interval_chart(ads, bandit, n_samples: int = 10_000) -> go.Figure:
    """Build static final-day 90% credible interval dot plot for expected calls per $100."""
    top_arms = _top_arm_indices(ads, min(5, len(ads)))
    labels = [
        format_ad_label(rank + 1, int(arm), ads[int(arm)])
        for rank, arm in enumerate(top_arms)
    ]

    alpha_ctr, beta_ctr = bandit.ctr_posteriors[-1]
    alpha_cvr, beta_cvr = bandit.cvr_posteriors[-1]
    arm_idx = np.asarray(top_arms, dtype=int)

    rng = np.random.default_rng(0)
    size = (n_samples, len(arm_idx))
    theta_ctr = rng.beta(alpha_ctr[arm_idx], beta_ctr[arm_idx], size=size)
    theta_cvr = rng.beta(alpha_cvr[arm_idx], beta_cvr[arm_idx], size=size)

    is_cpc = np.array([ads[i].cost_model == "CPC" for i in arm_idx], dtype=bool)
    unit_costs = np.array([ads[i].unit_cost for i in arm_idx], dtype=float)
    cpd_100 = 100.0 * np.where(
        is_cpc, theta_cvr / unit_costs, 1000.0 * theta_ctr * theta_cvr / unit_costs
    )

    means = cpd_100.mean(axis=0)
    p05 = np.percentile(cpd_100, 5, axis=0)
    p95 = np.percentile(cpd_100, 95, axis=0)
    true_vals = [100.0 * ads[i].calls_per_dollar for i in arm_idx]

    traces = []
    for rank in range(len(arm_idx)):
        mean = float(means[rank])
        lo = float(p05[rank])
        hi = float(p95[rank])
        tv = float(true_vals[rank])
        color = ARM_COLORS[rank % len(ARM_COLORS)]
        traces.append(
            go.Scatter(
                x=[mean],
                y=[labels[rank]],
                mode="markers",
                name=labels[rank],
                showlegend=False,
                marker={"color": color, "size": 10},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [hi - mean],
                    "arrayminus": [mean - lo],
                    "color": color,
                    "thickness": 2.5,
                    "width": 5,
                },
                customdata=[[lo, hi, tv]],
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Posterior mean: %{x:.2f} calls/$100<br>"
                    "90% CI: [%{customdata[0]:.2f}, %{customdata[1]:.2f}]<br>"
                    "Hidden true rate: %{customdata[2]:.2f} calls/$100"
                    "<extra></extra>"
                ),
            )
        )

    traces.append(
        go.Scatter(
            x=[float(v) for v in true_vals[::-1]],
            y=labels[::-1],
            mode="markers",
            name="Hidden true rate",
            marker={
                "symbol": "diamond-open",
                "size": 11,
                "color": "#71717A",
                "line": {"width": 2, "color": "#71717A"},
            },
            hovertemplate="<b>%{y}</b><br>Hidden true rate: %{x:.2f} calls/$100<extra></extra>",
        )
    )

    fig = go.Figure(data=traces)
    fig.update_layout(
        **_static_layout(
            height=360,
            margin={"t": 34, "l": 12, "r": 24, "b": 12},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
            xaxis={
                "title": "Expected booked calls per $100 spent",
                "rangemode": "tozero",
                "fixedrange": True,
            },
            yaxis={
                "title": "",
                "categoryorder": "array",
                "categoryarray": labels[::-1],
                "fixedrange": True,
            },
        )
    )
    return fig
