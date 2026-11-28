import numpy as np


class BudgetAllocator:
    def __init__(self, n_arms, rng=None):
        if n_arms <= 0:
            raise ValueError("n_arms must be positive")
        self.n_arms = int(n_arms)
        self.rng = rng
        self.impressions = np.zeros(self.n_arms, dtype=np.int64)
        self.clicks = np.zeros(self.n_arms, dtype=np.int64)
        self.calls = np.zeros(self.n_arms, dtype=np.int64)
        self.spend = np.zeros(self.n_arms, dtype=float)
        self.days = 0

    def allocate(self, daily_budget):
        raise NotImplementedError

    def update(self, impressions, clicks, calls, spend):
        """
        update the impressions, clicks, calls, spend, and days of simulation for each ad arm 
        """
        impressions = np.asarray(impressions, dtype=np.int64)
        clicks = np.asarray(clicks, dtype=np.int64)
        calls = np.asarray(calls, dtype=np.int64)
        spend = np.asarray(spend, dtype=float)
        expected = (self.n_arms,)
        if any(array.shape != expected for array in (impressions, clicks, calls, spend)):
            raise ValueError(f"all update arrays must have shape {expected}")
        if any(np.any(array < 0) for array in (impressions, clicks, calls, spend)):
            raise ValueError("update vals must be non-negative")
        if np.any(clicks > impressions) or np.any(calls > clicks):
            raise ValueError("must satisfy calls <= clicks <= impressions")
        self.impressions += impressions
        self.clicks += clicks
        self.calls += calls
        self.spend += spend
        self.days += 1


class NaiveEqualAllocator(BudgetAllocator):
    def allocate(self, daily_budget):
        """
        allocate the daily budget equally between each arm without any other information, 
        and return an array with the budget to be given to each arm
        """
        if daily_budget < 0:
            raise ValueError("daily_budget must be non-negative")
        return np.full(self.n_arms, daily_budget / self.n_arms, dtype=float)


class HeuristicRuleAllocator(BudgetAllocator):
    def __init__(self, n_arms, spend_threshold=50.0, rng=None):
        super().__init__(n_arms, rng=rng)
        if spend_threshold <= 0:
            raise ValueError("spend threshold must be positive")
        self.spend_threshold = float(spend_threshold)
        self.active = np.ones(self.n_arms, dtype=bool)

    def allocate(self, daily_budget):
        """
        allocate the daily budget equally between ad arms that we havent yet killed due to underperformance
        and allocate no budget to killed ad arms. return an array containing the new budgets for each
        ad arm
        """
        if daily_budget < 0:
            raise ValueError("daily_budget must be non-negative")
        n_active = int(self.active.sum())
        if n_active == 0:
            return np.zeros(self.n_arms, dtype=float)
        budgets = np.zeros(self.n_arms, dtype=float)
        budgets[self.active] = daily_budget / n_active
        return budgets

    def update(self, impressions, clicks, calls, spend):
        """
        update impressions, clicks, calls, and spend for each arm as default. update an ad arm as being
        'killed' if we've spent more than the threshold amount on it and haven't gotten a call from it. 
        keep each ad active iff it is already active and not killed today
        """
        super().update(impressions, clicks, calls, spend)
        killed = (self.spend >= self.spend_threshold) & (self.calls == 0)
        self.active &= ~killed
