from __future__ import annotations

from src.retriever.base_retriever import BaseRetriever


class BM25Retriever(BaseRetriever):
    """
    BM25 retriever using OpenSearch multi_match query.

    Args:
        client: OpenSearchClient instance.
        index_name (str): name of the index to search.
        top_k (int): number of documents to retrieve.
        fields (list[str]): fields to search in.
        boost (dict[str, float] | None): per-field boost weights.
    """

    def __init__(
        self,
        client,
        index_name: str,
        top_k: int = 100,
        fields: list[str] | None = None,
        boost: dict[str, float] | None = None,
    ):
        super().__init__(client, index_name, top_k)
        self.fields = fields or ["title", "text"]
        self.boost = boost or {}

    def build_query(self, query_text: str) -> dict:
        boosted_fields = []
        for field in self.fields:
            if field in self.boost and self.boost[field] != 1.0:
                boosted_fields.append(f"{field}^{self.boost[field]}")
            else:
                boosted_fields.append(field)

        return {

            "query": {
                "multi_match": {
                    "query": query_text,
                    "fields": boosted_fields,
                    "type": "best_fields",
                }
            }
        }
