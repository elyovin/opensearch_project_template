from __future__ import annotations

from abc import ABC, abstractmethod


class BaseReranker(ABC):
    """
    Abstract base class for result re-ranking.
    """

    @abstractmethod
    def rerank(self, query_text: str, results: list[dict]) -> list[dict]:
        """
        Re-rank retrieval results for a single query.

        Args:
            query_text: the query string.
            results: list of {"doc_id": str, "score": float}
                sorted by original retrieval score.

        Returns:
            re-ordered list of {"doc_id": str, "score": float}.
        """
        raise NotImplementedError()
