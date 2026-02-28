from __future__ import annotations

from src.indexer.base_indexer import BaseIndexer


class BM25Indexer(BaseIndexer):
    """
    Indexer for BM25 text retrieval.

    Indexes documents with title and text fields.
    Index settings (analyzer, BM25 params k1/b) come from config.
    """

    def prepare_document(self, doc_id: str, doc: dict) -> dict:
        return {
            "_id": doc_id,
            "title": doc.get("title", ""),
            "text": doc.get("text", ""),
        }
