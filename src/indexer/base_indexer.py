from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from src.client.opensearch_client import OpenSearchClient

logger = logging.getLogger(__name__)


class BaseIndexer(ABC):
    """
    Abstract base class for document indexing.

    Args:
        client: OpenSearchClient instance.
        index_name (str): name of the target index.
        index_settings (dict): index settings and mappings.
    """

    def __init__(
        self,
        client: OpenSearchClient,
        index_name: str,
        index_settings: dict,
    ):
        self.client = client
        self.index_name = index_name
        if isinstance(index_settings, DictConfig):
            index_settings = OmegaConf.to_container(index_settings, resolve=True)
        self.index_settings = index_settings

    @abstractmethod
    def prepare_document(self, doc_id: str, doc: dict) -> dict:
        """
        Transform a corpus document into OpenSearch document format.

        Args:
            doc_id: document identifier.
            doc: document fields (e.g. title, text).

        Returns:
            dict ready for indexing, must include "_id" key.
        """
        raise NotImplementedError()

    def index(
        self,
        corpus: dict[str, dict],
        force_reindex: bool = False,
        chunk_size: int = 500,
    ) -> None:
        """
        Create index and bulk insert documents.

        Skips indexing if the index already exists and force_reindex is False.
        """
        if self.client.index_exists(self.index_name):
            if force_reindex:
                logger.info(f"Force reindex: deleting existing index '{self.index_name}'")
                self.client.delete_index(self.index_name)
            else:
                logger.info(
                    f"Index '{self.index_name}' already exists, skipping. "
                    "Set force_reindex=True to recreate."
                )
                return

        self.client.create_index(self.index_name, body=self.index_settings)

        documents = [
            self.prepare_document(doc_id, doc)
            for doc_id, doc in tqdm(corpus.items(), desc="Preparing documents")
        ]

        # bulk index in chunks
        total_indexed = 0
        for i in tqdm(range(0, len(documents), chunk_size), desc="Indexing"):
            chunk = documents[i : i + chunk_size]
            total_indexed += self.client.bulk_index(
                self.index_name, chunk, chunk_size=chunk_size
            )

        logger.info(
            f"Indexed {total_indexed}/{len(corpus)} documents into '{self.index_name}'"
        )
