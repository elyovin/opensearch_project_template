from __future__ import annotations

from abc import ABC, abstractmethod


class BaseMetric(ABC):
    """
    Abstract base class for information retrieval metrics.

    Args:
        k (int): cutoff rank for the metric.
        name (str | None): display name. Defaults to ClassName@k.
    """

    def __init__(self, k: int, name: str | None = None):
        self.k = k
        self.name = name if name else f"{type(self).__name__}@{k}"

    @abstractmethod
    def compute(self, relevance_labels: list[int], **kwargs) -> float:
        """
        Compute the metric for a single query.

        Args:
            relevance_labels: relevance grades of retrieved documents
                sorted by retrieval rank. relevance_labels[i] is the
                relevance grade of the document at rank i+1.
            **kwargs: additional arguments (e.g. total_relevant for Recall).

        Returns:
            metric value (float).
        """
        raise NotImplementedError()
