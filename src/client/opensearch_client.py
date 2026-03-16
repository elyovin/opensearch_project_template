from __future__ import annotations

import logging
import urllib3
import warnings

from opensearchpy import OpenSearch, helpers

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.getLogger("opensearch").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


class OpenSearchClient:
    """
    Thin wrapper around the opensearch-py client.

    Encapsulates connection logic and provides convenience methods
    for index management, bulk indexing, and search.

    Args:
        host (str): OpenSearch host.
        port (int): OpenSearch port.
        auth_user (str): username for authentication.
        auth_password (str): password for authentication.
        use_ssl (bool): whether to use SSL.
        verify_certs (bool): whether to verify SSL certificates.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 9200,
        auth_user: str = "admin",
        auth_password: str = "admin",
        use_ssl: bool = True,
        verify_certs: bool = False,
        **kwargs,
    ):
        self.client = OpenSearch(
            hosts=[{"host": host, "port": port}],
            http_auth=(auth_user, auth_password),
            use_ssl=use_ssl,
            verify_certs=verify_certs,
            **kwargs,
        )
        logger.info(f"Connected to OpenSearch at {host}:{port}")

    def index_exists(self, index_name: str) -> bool:
        return self.client.indices.exists(index=index_name)

    def create_index(self, index_name: str, body: dict) -> None:
        self.client.indices.create(index=index_name, body=body)
        logger.info(f"Created index '{index_name}'")

    def delete_index(self, index_name: str) -> None:
        self.client.indices.delete(index=index_name)
        logger.info(f"Deleted index '{index_name}'")

    def bulk_index(
        self,
        index_name: str,
        documents: list[dict],
        chunk_size: int = 500,
    ) -> int:
        """
        Bulk index documents using opensearch-py helpers.

        Args:
            index_name: target index name.
            documents: list of dicts, each must have "_id" key.
            chunk_size: number of documents per bulk request.

        Returns:
            number of successfully indexed documents.
        """
        actions = (
            {
                "_index": index_name,
                "_id": doc.pop("_id"),
                "_source": doc,
            }
            for doc in documents
        )

        success, errors = helpers.bulk(
            self.client, actions, chunk_size=chunk_size, raise_on_error=False
        )

        if errors:
            logger.warning(f"Bulk indexing had {len(errors)} errors")

        return success


    def search(self, index_name: str, body: dict, size: int = 10) -> list[dict]:
        """
        Execute a search query.

        Returns:
            list of hits, each with "doc_id" and "score" keys.
        """
        response = self.client.search(index=index_name, body=body, size=size)

        return [
            {"doc_id": hit["_id"], "score": hit["_score"]}
            for hit in response["hits"]["hits"]
        ]
