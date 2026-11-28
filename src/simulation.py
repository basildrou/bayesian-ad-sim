from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.allocators import HeuristicRuleAllocator, NaiveEqualAllocator
from src.bayesian_bandit import HierarchicalThompsonBandit


@dataclass
class SimulationResult:
    name: str
    budgets: np.ndarray  # (n_days, n_arms) daily dollars allocated
    impressions: np.ndarray  # (n_days, n_arms) daily impressions
    clicks: np.ndarray  # (n_days, n_arms) daily clicks
    calls: np.ndarray  # (n_days, n_arms) daily booked calls
    spend: np.ndarray  # (n_days, n_arms) daily actual spend ($)
    regret: np.ndarray  # (n_days,) daily expected missed calls
    ctr_posteriors: list | None = None  # [(alpha_ctr, beta_ctr), ...] for day 0..n_days
    cvr_posteriors: list | None = None  # [(alpha_cvr, beta_cvr), ...] for day 0..n_days
    best_cpd: float = 0.0

    @property
    def total_calls(self) -> int:
        return int(self.calls.sum())

    @property
    def total_spend(self) -> float:
        return float(self.spend.sum())

    @property
    def cumulative_regret(self) -> float:
        return float(self.regret.sum())

    @property
    def cac(self) -> float:
        return (self.total_spend / self.total_calls if self.total_calls > 0 else float("inf"))

    @property
    def daily_wasted_spend(self) -> np.ndarray:
        if self.best_cpd <= 0:
            return np.zeros_like(self.regret)
        return self.regret / self.best_cpd

    @property
    def wasted_spend(self) -> float:
        return float(self.daily_wasted_spend.sum())


def step_day(ads: list, budgets: np.ndarray, rng):
    """
    return simulated impressions, clicks, calls, and spend from one day of
    simulating ad arms in 'ads', each corresponding to a budget in 'budgets'
    """
    budgets = np.asarray(budgets, dtype=float)
    if np.any(budgets < 0):
        raise ValueError("budgets must all be non-negative")
    if budgets.shape != (len(ads),):
        raise ValueError("budgets must be a 1D array matching ads")

    is_cpc = np.array([ad.cost_model == "CPC" for ad in ads], dtype=bool)
    unit_costs = np.array([ad.unit_cost for ad in ads], dtype=float)
    ctrs = np.array([ad.ctr for ad in ads], dtype=float)
    cvrs = np.array([ad.cvr for ad in ads], dtype=float)

    cpc_imp = np.divide(
        budgets, ctrs * unit_costs, out=np.zeros_like(budgets), where=ctrs > 0
    )
    cpm_imp = 1000 * budgets / unit_costs
    expected_imp = np.where(is_cpc, cpc_imp, cpm_imp)

    impressions = rng.poisson(expected_imp)
    clicks = rng.binomial(impressions, ctrs)
    calls = rng.binomial(clicks, cvrs)
    spend = np.where(is_cpc, clicks * unit_costs, impressions * unit_costs / 1000)
    return impressions, clicks, calls, spend


def run_simulation(ads, allocator, daily_budget, n_days=60, rng=None, name=""):
    """
    run an allocator 'allocator' against 'ads' for n_days and record daily history
    """
    if len(ads) == 0:
        raise ValueError("ads must be non-empty")
    if len(ads) != allocator.n_arms:
        raise ValueError("ads must match allocator.n_arms")
    if daily_budget < 0:
        raise ValueError("daily_budget must be >= 0")
    if n_days <= 0:
        raise ValueError("n_days must be > 0")

    rng = rng if rng is not None else np.random.default_rng()
    cpd = np.array([ad.calls_per_dollar for ad in ads], dtype=float)
    best_cpd = float(cpd.max())

    track = hasattr(allocator, "ctr_posterior")
    ctr_hist = [allocator.ctr_posterior] if track else None
    cvr_hist = [allocator.cvr_posterior] if track else None

    history = []
    for _ in range(n_days):
        budgets = np.asarray(allocator.allocate(daily_budget), dtype=float)
        impressions, clicks, calls, spend = step_day(ads, budgets, rng)
        allocator.update(impressions, clicks, calls, spend)

        regret = max(0.0, daily_budget * best_cpd - float(np.dot(budgets, cpd)))
        history.append((budgets, impressions, clicks, calls, spend, regret))
        if track:
            ctr_hist.append(allocator.ctr_posterior)
            cvr_hist.append(allocator.cvr_posterior)

    # unpack history to create individual arrays containing past budgets, impressions, clicks, etc.
    budgets, impressions, clicks, calls, spend, regret = (
        np.array(col) for col in zip(*history)
    )

    return SimulationResult(
        name=name or type(allocator).__name__,
        budgets=budgets,
        impressions=impressions,
        clicks=clicks,
        calls=calls,
        spend=spend,
        regret=regret,
        ctr_posteriors=ctr_hist,
        cvr_posteriors=cvr_hist,
        best_cpd=best_cpd
    )


def compare_allocators(
    ads,
    daily_budget=100.0,
    n_days=60,
    spend_threshold=50.0,
    seed=0,
    n_samples=2000,
    ctr_boost_weight=0.25,
) -> dict[str, SimulationResult]:
    """
    run naive A/B, heuristic rules, and the bayesian bandit in parallel on the same set
    of ad arms. return a dictionary for comparisons.
    """
    n_arms = len(ads)
    cost_models = [ad.cost_model for ad in ads]
    unit_costs = [ad.unit_cost for ad in ads]

    strategies = {
        "naive A/B": NaiveEqualAllocator(n_arms),
        "heuristic rules": HeuristicRuleAllocator(
            n_arms, spend_threshold=spend_threshold
        ),
        "bayesian bandit": HierarchicalThompsonBandit(
            cost_models,
            unit_costs,
            rng=np.random.default_rng(seed + 1),
            n_samples=n_samples,
            ctr_boost_weight=ctr_boost_weight,
        ),
    }

    return {
        label: run_simulation(
            ads,
            allocator,
            daily_budget=daily_budget,
            n_days=n_days,
            rng=np.random.default_rng(seed),
            name=label,
        )
        for label, allocator in strategies.items()
    }

def summarize_results(results: dict[str, SimulationResult], baseline: str | None = None) -> pd.DataFrame:
    """
    compute founder KPI summary table across compared strategies
    """
    if not results:
        raise ValueError("results must be non-empty")
    base_key = baseline if baseline is not None else next(iter(results))
    if base_key not in results:
        raise KeyError(f"baseline {base_key!r} not found in results")
    base_wasted = results[base_key].wasted_spend

    rows = []
    for label, res in results.items():
        rows.append({
            "Strategy": label,
            "Total Calls": res.total_calls,
            "Total Spend ($)": round(res.total_spend, 2),
            "CAC ($/Call)": round(res.cac, 2) if np.isfinite(res.cac) else float("inf"),
            "Cumulative Regret": round(res.cumulative_regret, 2),
            "Wasted Spend ($)": round(res.wasted_spend, 2),
            "Wasted Spend Saved ($)": round(base_wasted - res.wasted_spend, 2),
        })
        
    return pd.DataFrame(rows).set_index("Strategy")