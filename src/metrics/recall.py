from __future__ import annotations

from src.metrics.base_metric import BaseMetric


class Recall(BaseMetric):
    """
    Recall at k.

    R@k = (number of relevant documents in top k) / total_relevant

    Requires total_relevant as a keyword argument.
    """

    def compute(self, relevance_labels: list[int], **kwargs) -> float:
        total_relevant = kwargs.get("total_relevant", 0)
        if total_relevant == 0:
            return 0.0
        labels = relevance_labels[: self.k]
        relevant_count = sum(1 for rel in labels if rel > 0)

        return relevant_count / total_relevant
