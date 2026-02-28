from __future__ import annotations

import math

from src.metrics.base_metric import BaseMetric


class NDCG(BaseMetric):
    """
    Normalized Discounted Cumulative Gain at k.

    DCG@k = sum_{i=1}^{k} (2^{rel_i} - 1) / log2(i + 1)
    nDCG@k = DCG@k / IDCG@k
    """

    def compute(self, relevance_labels: list[int], **kwargs) -> float:
        labels = relevance_labels[: self.k]

        dcg = sum(
            (2**rel - 1) / math.log2(i + 2)
            for i, rel in enumerate(labels)
        )

        # ideal DCG: sort all known relevant docs descending
        ideal_labels = sorted(relevance_labels, reverse=True)[: self.k]
        idcg = sum(
            (2**rel - 1) / math.log2(i + 2)
            for i, rel in enumerate(ideal_labels)
        )

        if idcg == 0:
            return 0.0

        return dcg / idcg
