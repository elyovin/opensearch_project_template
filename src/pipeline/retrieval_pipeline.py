from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.metrics.evaluator import Evaluator
from src.reranker.base_reranker import BaseReranker
from src.retriever.base_retriever import BaseRetriever

logger = logging.getLogger(__name__)


class RetrievalPipeline:
    """
    Orchestrates the retrieval pipeline: retrieve -> rerank -> evaluate -> log.

    Args:
        retriever: retriever instance.
        reranker: reranker instance.
        evaluator: evaluator instance with metrics and bootstrap.
        writer: WandBWriter or None.
        logger: logger instance.
        save_dir (str | Path): directory to save results and metrics.
    """

    def __init__(
        self,
        retriever: BaseRetriever,
        reranker: BaseReranker,
        evaluator: Evaluator,
        writer=None,
        save_dir: str | Path = "saved",
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.evaluator = evaluator
        self.writer = writer
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        queries: dict[str, str],
        qrels: dict[str, dict[str, int]],
    ) -> dict[str, dict]:
        """
        Run the full retrieval pipeline.

        Args:
            queries: {query_id: query_text}
            qrels: {query_id: {doc_id: relevance_grade}}

        Returns:
            metrics_dict: {metric_name: {mean, std, ci_lower, ci_upper}}
        """
        # 1. Retrieve
        logger.info(f"Retrieving for {len(queries)} queries...")
        results = {}
        for query_id, query_text in tqdm(queries.items(), desc="Retrieving"):
            results[query_id] = self.retriever.retrieve(query_text)

        # 2. Rerank
        logger.info("Re-ranking results...")
        for query_id in tqdm(results, desc="Re-ranking"):
            query_text = queries[query_id]
            results[query_id] = self.reranker.rerank(query_text, results[query_id])

        # 3. Evaluate
        logger.info("Evaluating metrics...")
        metrics_dict = self.evaluator.evaluate(qrels, results)

        # 4. Log
        self._log_metrics(metrics_dict)
        self._save_results(results, metrics_dict)

        return metrics_dict


    def _log_metrics(self, metrics_dict: dict[str, dict]) -> None:
        """Log metrics to console and optionally to WandB."""
        logger.info("=" * 60)
        logger.info("Evaluation Results:")
        logger.info("=" * 60)

        scalars = {}
        for metric_name, values in metrics_dict.items():
            mean = values["mean"]
            if "ci_lower" in values:
                logger.info(
                    f"  {metric_name:20s}: {mean:.4f} "
                    f"[{values['ci_lower']:.4f}, {values['ci_upper']:.4f}]"
                )
                scalars[f"{metric_name}_mean"] = mean
                scalars[f"{metric_name}_ci_lower"] = values["ci_lower"]
                scalars[f"{metric_name}_ci_upper"] = values["ci_upper"]
            else:
                logger.info(f"  {metric_name:20s}: {mean:.4f}")
                scalars[metric_name] = mean

        if self.writer is not None:
            self.writer.add_scalars(scalars)

            # log per-query breakdown as a table
            if self.evaluator.per_query_scores:
                df = pd.DataFrame(self.evaluator.per_query_scores)
                self.writer.add_table("per_query_metrics", df)

    def _save_results(
        self, results: dict[str, list[dict]], metrics_dict: dict[str, dict]
    ) -> None:
        """Save retrieval results and metrics to disk."""
        results_path = self.save_dir / "results.json"
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved retrieval results to {results_path}")

        metrics_path = self.save_dir / "metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics_dict, f, indent=2)
        logger.info(f"Saved metrics to {metrics_path}")
