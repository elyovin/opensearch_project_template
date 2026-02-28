from src.reranker.base_reranker import BaseReranker


class NoReranker(BaseReranker):
    """
    Passthrough reranker that returns results unchanged.
    """

    def rerank(self, query_text: str, results: list[dict]) -> list[dict]:
        return results
