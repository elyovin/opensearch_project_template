from __future__ import annotations

import numpy as np


class BootstrapCI:
    """
    Bootstrap confidence interval estimator for per-query metric scores.

    Resamples the per-query scores with replacement and computes
    percentile-based confidence intervals.

    Args:
        n_bootstrap (int): number of bootstrap iterations.
        confidence_level (float): confidence level (e.g. 0.95 for 95% CI).
        seed (int): random seed for reproducibility.
    """

    def __init__(
        self, n_bootstrap: int = 1000, confidence_level: float = 0.95, seed: int = 42
    ):
        self.n_bootstrap = n_bootstrap
        self.confidence_level = confidence_level
        self.rng = np.random.default_rng(seed)

    def compute(self, per_query_scores: list[float]) -> dict:
        """
        Compute bootstrap confidence interval.

        Args:
            per_query_scores: list of metric values, one per query.

        Returns:
            dict with keys: mean, std, ci_lower, ci_upper.
        """
        scores = np.array(per_query_scores)
        n = len(scores)

        if n == 0:
            return {"mean": 0.0, "std": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}

        bootstrap_means = np.empty(self.n_bootstrap)
        for i in range(self.n_bootstrap):
            sample = self.rng.choice(scores, size=n, replace=True)
            bootstrap_means[i] = sample.mean()

        alpha = 1 - self.confidence_level
        ci_lower = float(np.percentile(bootstrap_means, 100 * alpha / 2))
        ci_upper = float(np.percentile(bootstrap_means, 100 * (1 - alpha / 2)))

        return {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
        }
