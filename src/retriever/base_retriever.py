from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from tqdm import tqdm

from src.client.opensearch_client import OpenSearchClient

logger = logging.getLogger(__name__)


class BaseRetriever(ABC):
    """
    Abstract base class for document retrieval.

    Args:
        client: OpenSearchClient instance.
        index_name (str): name of the index to search.
        top_k (int): number of documents to retrieve per query.
    """

    def __init__(self, client: OpenSearchClient, index_name: str, top_k: int = 100):
        self.client = client
        self.index_name = index_name
        self.top_k = top_k

    @abstractmethod
    def build_query(self, query_text: str) -> dict:
        """
        Build an OpenSearch query body from query text.

        Args:
            query_text: the query string.

        Returns:
            OpenSearch query body dict.
        """
        raise NotImplementedError()

    def retrieve(self, query_text: str) -> list[dict]:
        """
        Retrieve documents for a single query.

        Returns:
            list of {"doc_id": str, "score": float} sorted by score desc.
        """
        body = self.build_query(query_text)

        return self.client.search(self.index_name, body, size=self.top_k)

    def retrieve_batch(self, queries: dict[str, str]) -> dict[str, list[dict]]:
        """
        Retrieve documents for all queries.

        Args:
            queries: {query_id: query_text}

        Returns:
            {query_id: [{"doc_id": str, "score": float}, ...]}
        """
        results = {}
        for query_id, query_text in tqdm(
            queries.items(), desc="Retrieving", leave=False
        ):
            results[query_id] = self.retrieve(query_text)

        return results
