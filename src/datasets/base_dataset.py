from __future__ import annotations

from abc import ABC, abstractmethod


class BaseDataset(ABC):
    """
    Abstract base class for information retrieval datasets.

    Subclasses must implement methods to load corpus, queries, and
    relevance judgments (qrels).
    """

    @abstractmethod
    def load_corpus(self) -> dict[str, dict]:
        """
        Load document corpus.

        Returns:
            corpus: {doc_id: {"title": str, "text": str, ...}}
        """
        raise NotImplementedError()

    @abstractmethod
    def load_queries(self) -> dict[str, str]:
        """
        Load queries.

        Returns:
            queries: {query_id: query_text}
        """
        raise NotImplementedError()

    @abstractmethod
    def load_qrels(self) -> dict[str, dict[str, int]]:
        """
        Load relevance judgments.

        Returns:
            qrels: {query_id: {doc_id: relevance_grade}}
        """
        raise NotImplementedError()
