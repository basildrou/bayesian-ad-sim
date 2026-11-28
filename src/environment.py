from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AdVariant:
    channel: str
    ctr: float        # P(click | impression)
    cvr: float        # P(booked call | click)
    cost_model: str   #  "CPC" or "CPM"
    unit_cost: float  # $ per click (CPC) or per 1000 impressions (CPM)

    def __post_init__(self):
        if self.cost_model not in ("CPC", "CPM"):
            raise ValueError("cost model must be CPC or CPM")
        if not (0 <= self.ctr <= 1 and 0 <= self.cvr <= 1):
            raise ValueError("ctr and cvr must be probabilities (between 0 and 1)")
        if self.unit_cost <= 0:
            raise ValueError("unit cost must be positive")

    def cost(self, impressions, clicks):
        if self.cost_model == "CPC":
            return clicks * self.unit_cost
        return impressions * self.unit_cost / 1000

    @property
    def calls_per_dollar(self):          # calculate how many calls were secured per dollar spent on pushing a certain ad
        if self.cost_model == "CPC":
            return self.cvr / self.unit_cost
        return 1000 * self.ctr * self.cvr / self.unit_cost


CHANNELS = {
    "Google":   {"model": "CPC", "unit_cost": (1, 5),   "ctr_mean": 0.035, "cvr_mean": 0.05},
    "LinkedIn": {"model": "CPC", "unit_cost": (5, 12),  "ctr_mean": 0.006, "cvr_mean": 0.03},
    "Reddit":   {"model": "CPM", "unit_cost": (3, 10),  "ctr_mean": 0.005, "cvr_mean": 0.03},
    "X":        {"model": "CPM", "unit_cost": (4, 10),  "ctr_mean": 0.003, "cvr_mean": 0.03},
}

def _beta_params(mean, k):
    """
    calculate alpha and beta for Beta distribution based on 'mean' and a base concentration 'k'
    """
    if not 0 < mean < 1:
        raise ValueError(f"mean must be in (0, 1), got {mean}")
    k_eff = max(k, 1 / mean)
    return mean*k_eff, (1 - mean)*k_eff

def make_ads(n_ads, rng, k=100):
    """
    create a list of advertisements based on how many ads we have (n_ads), some set 
    of ad channels 'CHANNELS', and a beta dist seeded by 'rng' with concentration 'k'
    """
    names = list(CHANNELS)
    ads = []
    for i in range(n_ads):
        name = names[i % len(names)]
        ch = CHANNELS[name]
        ads.append(AdVariant(
            channel=name,
            ctr=rng.beta(*_beta_params(ch["ctr_mean"], k)),
            cvr=rng.beta(*_beta_params(ch["cvr_mean"], k)),
            cost_model=ch["model"],
            unit_cost=rng.uniform(*ch["unit_cost"])
        ))
    return ads

class AdMarket:
    def __init__(self, ads, rng):
        if len(ads) == 0:
            raise ValueError("ads must be a non-empty sequence")
        self.ads = list(ads)
        self.rng = rng
        self._cpd = np.array([ad.calls_per_dollar for ad in self.ads])

    @property
    def n_arms(self):
        return len(self.ads)

    @property
    def best_arm(self):
        return int(np.argmax(self._cpd))

    def pull(self, arm, impressions):
        if not 0 <= arm < self.n_arms:
            raise IndexError(f"arm must be in [0, {self.n_arms - 1}], got {arm}")
        if impressions < 0:
            raise ValueError("impressions must be non-negative")
        ad = self.ads[arm]
        clicks = self.rng.binomial(impressions, ad.ctr)
        calls = self.rng.binomial(clicks, ad.cvr)
        cost = ad.cost(impressions, clicks)
        return clicks, calls, cost