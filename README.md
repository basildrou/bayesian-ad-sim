# Bayesian Ad-Budgeting Algorithm

**Dashboard:** <https://bayesian-ad-sim.streamlit.app/>

An interactive **Hierarchical Thompson Sampling** simulator and dashboard built for constrained early-stage paid acquisition budgets (eg., \$50–\$200/day across Google, Linkedin, Reddit, and X).

---

## Why This Matters

Startup growth teams test dozens of ad variants in parallel across mixed **CPC** (cost per click on ad) and **CPM** (cost per 1000 impressions) channels while optimizing for **booked calls** — a sparse lower-funnel conversion signal:

- Naive A/B splits spread low daily budgets too thin (when splitting $100/day across 24 ads, an \$8 CPC LinkedIn ad at \$4/day and 3% CVR takes ~64 days just to expect *one* booked call).
- Heuristic kill rules (e.g., pause any ad after &#36;50 spent with 0 calls) fall prey to something called Poisson variance. Even a winning ad with &#36;33 CAC expects $`\lambda = 1.5`$ calls by &#36;50 spent, giving $`P(N = 0) = e^{-1.5} \approx 22.3\%`$, so strict thresholds permanently kill more than 1 in 5 true winners.

---

## Mathematical Formulation

We decouple each ad's funnel into two conditional Beta-Binomial conjugate stages:

1. **Upper funnel (`Impressions -> Clicks`):** $`\theta_{\text{ctr}, i} \sim \text{Beta}(\alpha_{\text{ctr}, 0} + \text{clicks}_i,\; \beta_{\text{ctr}, 0} + \text{impressions}_i - \text{clicks}_i)`$
2. **Lower funnel (`Clicks -> Booked Calls`):** $`\theta_{\text{cvr}, i} \sim \text{Beta}(\alpha_{\text{cvr}, 0} + \text{calls}_i,\; \beta_{\text{cvr}, 0} + \text{clicks}_i - \text{calls}_i)`$

Defaults use weakly informative priors `ctr_prior=(1, 99)` and `cvr_prior=(1, 24)` so CPC and CPM channels start without a Day-1 flat-prior distortion.

Each day, the allocator runs vectorized Monte Carlo probability matching ($`S = 2{,}000`$ posterior worlds) to allocate each ad's next-day budget $`B`$ proportionally to the probability each ad maximizes our expected CPD (calls per dollar):

```math
\text{CPD}_{s, i} = \begin{cases}
\dfrac{\theta_{\text{cvr}, s, i}}{\text{unit\_cost}_i} & \text{(CPC)} \\[10pt]
\dfrac{1000 \cdot \theta_{\text{ctr}, s, i} \cdot \theta_{\text{cvr}, s, i}}{\text{unit\_cost}_i} & \text{(CPM)}
\end{cases}
```

An asymptotically unbiased (decaying) upper-funnel signal boost protects promising high-CTR ads early on in simulation while click counts are small. It does so by multiplying each Monte Carlo draw of $\text{CPD}_{s, i}$ by a decaying relative-CTR factor, and anneals to zero as booking evidence accumulates, described as

```math
\text{decay}_i = \frac{1}{1 + \text{clicks}_i / c_0}, \quad \text{score}_{s, i} = \text{CPD}_{s, i} \cdot \left(1 + w \cdot \text{decay} \cdot \frac{\theta_{\text{ctr}, s, i}}{\bar{\theta}_{\text{ctr}, s} + \varepsilon}\right)
```

---

## 60-Day Benchmark Snapshot

24 ad variants across 4 channels, \$100/day budget (\$6,000 total), \$50 heuristic kill threshold (market seed = 0, sim seed = 42):

| Strategy | Total Calls | Total Spend (\$) | CAC (\$/Call) | Cumulative Regret | Wasted Spend (\$) | Wasted Spend Saved (\$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive A/B | 76 | \$5,838.97 | \$76.83 | 242.91 | \$4,436.16 | \$0.00 |
| Heuristic Rules | 148 | \$5,847.77 | \$39.51 | 178.74 | \$3,264.32 | \$1,171.84 |
| **Bayesian Bandit** | **241** | **\$6,011.43** | **\$24.94** | **50.08** | **\$914.54** | **\$3,521.62** |

---

## Repository Structure

```text
revnu-bandit-sim/
├── app.py                        # interactive streamlit + plotly dashboard
├── charts.py                     # plotly figures, KPI calculations, and styled comparison tables
├── .streamlit/
│   └── config.toml               # streamlit theme configuration
├── src/
│   ├── environment.py            # AdVariant, CHANNELS config, beta-floor make_ads, AdMarket
│   ├── allocators.py             # BudgetAllocator base class, NaiveEqualAllocator, HeuristicRuleAllocator
│   ├── bayesian_bandit.py        # HierarchicalThompsonBandit (Monte Carlo + decaying CTR boost)
│   └── simulation.py             # vectorized step_day, run_simulation, compare_allocators, summarize_results
├── tests/
│   ├── test_ad_variant.py
│   ├── test_ad_market.py
│   ├── test_budget_allocators.py
│   ├── test_bayesian_bandit.py
│   ├── test_simulation.py
│   └── test_charts.py
├── requirements.txt
└── pytest.ini
```

---

## Quickstart

```bash
git clone https://github.com/basildrou/revnu-bandit-sim.git

python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Launch the interactive dashboard
streamlit run app.py
```
