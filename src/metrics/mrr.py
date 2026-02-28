from __future__ import annotations

from src.metrics.base_metric import BaseMetric


class MRR(BaseMetric):
    """
    Mean Reciprocal Rank at k.

    MRR@k = 1 / rank of the first relevant document within top k,
    or 0 if no relevant document is found.
    """

    def compute(self, relevance_labels: list[int], **kwargs) -> float:
        for i, rel in enumerate(relevance_labels[: self.k]):
            if rel > 0:
                return 1.0 / (i + 1)

        return 0.0
