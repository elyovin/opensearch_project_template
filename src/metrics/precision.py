from __future__ import annotations

from src.metrics.base_metric import BaseMetric


class Precision(BaseMetric):
    """
    Precision at k.

    P@k = (number of relevant documents in top k) / k
    """

    def compute(self, relevance_labels: list[int], **kwargs) -> float:
        labels = relevance_labels[: self.k]
        relevant_count = sum(1 for rel in labels if rel > 0)

        return relevant_count / self.k
