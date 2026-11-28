import numpy as np

from src.allocators import BudgetAllocator


class HierarchicalThompsonBandit(BudgetAllocator):
    def __init__(
        self,
        cost_models,
        unit_costs,
        rng=None,

        ### weakly informative priors to aid in day 1 behavior
        ctr_prior=(1.0, 99.0),
        cvr_prior=(1.0, 24.0),
        
        n_samples=2000,    # for monte carlo trials, sufficiently accurate and quick, but a real simulation may prefer more samples when speed doesn't much matter

        # prior-shaping decay parameter to acommodate for a lack of call data early
        ctr_boost_weight=0.25,
        boost_half_life=20.0
    ):

        cost_models=tuple(cost_models)
        unit_costs = np.asarray(unit_costs, dtype=float)
        if len(cost_models) == 0:
            raise ValueError("cost_models must be non-empty")
        if any(m not in ("CPC", "CPM") for m in cost_models):
            raise ValueError("each cost_model must be 'CPC' or 'CPM'")
        if unit_costs.shape != (len(cost_models),):
            raise ValueError("unit_costs must be a 1-D array matching cost_models")
        if np.any(unit_costs <= 0):
            raise ValueError("unit_costs must be positive")
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if ctr_boost_weight < 0:
            raise ValueError("ctr_boost_weight must be non-negative")
        if boost_half_life <= 0:
            raise ValueError("boost_half_life must be positive")
        
        alpha_ctr, beta_ctr = ctr_prior
        alpha_cvr, beta_cvr = cvr_prior
        if min(alpha_ctr, beta_ctr, alpha_cvr, beta_cvr) <= 0:
            raise ValueError("prior alpha and beta parameters must be positive")
        
        super().__init__(
            len(cost_models),
            rng=rng if rng is not None else np.random.default_rng()
        )
        self.unit_costs = unit_costs
        self.cost_models = cost_models
        self.n_samples = int(n_samples)
        self.boost_half_life = float(boost_half_life)
        self.ctr_boost_weight = float(ctr_boost_weight)
        self.ctr_prior = (float(alpha_ctr), float(beta_ctr))
        self.cvr_prior = (float(alpha_cvr), float(beta_cvr))
        self.is_cpc = np.array([m == "CPC" for m in cost_models], dtype=bool)  # boolean array telling whether an arm is CPC (True) or CPM (False)

    @property
    def ctr_posterior(self):
        """
        return CTR posteriors for each advertisement arm
        """
        alpha = self.ctr_prior[0] + self.clicks
        beta = self.ctr_prior[1] + (self.impressions - self.clicks)
        return alpha, beta

    @property
    def cvr_posterior(self):
        """
        return CVR posteriors for each advertisement arm
        """
        alpha = self.cvr_prior[0] + self.calls                  # alpha + successes
        beta = self.cvr_prior[1] + (self.clicks - self.calls)   # beta + failures (aka clicks - calls)
        return alpha, beta

    def _sample_score(self, n_samples):
        """
        return calls per dollar for an ad (CPC-CPD if self.is_cpc==True, CPM-CPD if ==False) based
        on its score in a monte carlo sample iteration
        """
        alpha_ctr, beta_ctr = self.ctr_posterior
        alpha_cvr, beta_cvr = self.cvr_posterior
        size = (n_samples, self.n_arms)
        theta_ctr = self.rng.beta(alpha_ctr, beta_ctr, size=size)
        theta_cvr = self.rng.beta(alpha_cvr, beta_cvr, size=size)
        cpd = np.where(                                           # calls per dollar for an ad (CPC-CPD if self.is_cpc==True, CPM-CPD if ==False)
            self.is_cpc,                                       
            theta_cvr / self.unit_costs,                       
            1000.0 * theta_ctr * theta_cvr / self.unit_costs,  
        )
        if self.ctr_boost_weight > 0:                                
            decay = 1.0 / (1.0 + self.clicks / self.boost_half_life)
            ctr_mean = theta_ctr.mean(axis=1, keepdims=True)
            rel_ctr = theta_ctr / (ctr_mean + 1e-12)
            cpd *= (1.0 + self.ctr_boost_weight * decay * rel_ctr)
        return cpd

    def win_probabilities(self, n_samples=None):
        """
        find the arm with the highest CTR/CVR for each iteration of the monte carlo simulation.
        count how many times each arm wins, and return an array with elements with dimensions
        of wins / samples
        """
        n = self.n_samples if n_samples is None else int(n_samples)
        if n <= 0:
            raise ValueError("n_samples must be positive")
        scores = self._sample_score(n)
        winners = np.argmax(scores, axis=1)
        counts = np.bincount(winners, minlength=self.n_arms)
        return counts / n

    def allocate(self, daily_budget):
        """
        return the amount of our daily budget to be allocated to each ad arm based on the probability it is a winning ad
        """
        if daily_budget < 0:
            raise ValueError("daily_budget must be non-negative")
        if daily_budget == 0:
            return np.zeros(self.n_arms, dtype=float)
        return daily_budget * self.win_probabilities()