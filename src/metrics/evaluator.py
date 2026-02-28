from __future__ import annotations

import logging

from src.metrics.base_metric import BaseMetric
from src.metrics.bootstrap import BootstrapCI

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Orchestrates IR metric computation across all queries.

    Creates metric instances for each (metric_class, k) combination,
    computes per-query scores, and aggregates with optional bootstrap CIs.

    Args:
        metric_classes: list of BaseMetric subclasses to evaluate.
        k_values: list of cutoff values.
        bootstrap: optional BootstrapCI instance for confidence intervals.
    """

    def __init__(
        self,
        metric_classes: list[type[BaseMetric]],
        k_values: list[int],
        bootstrap: BootstrapCI | None = None,
    ):
        self.metrics = []
        for metric_cls in metric_classes:
            for k in k_values:
                self.metrics.append(metric_cls(k=k))
        self.bootstrap = bootstrap
        self.per_query_scores: dict[str, list[float]] = {}

    def evaluate(
        self,
        qrels: dict[str, dict[str, int]],
        results: dict[str, list[dict]],
    ) -> dict[str, dict]:
        """
        Evaluate retrieval results against ground truth.

        Args:
            qrels: {query_id: {doc_id: relevance_grade}}
            results: {query_id: [{doc_id: str, score: float}, ...]}
                sorted by score descending.

        Returns:
            metrics_dict: {metric_name: {mean, std, ci_lower, ci_upper}}
                or {metric_name: {mean}} if no bootstrap.
        """
        # initialize per-query score storage
        for metric in self.metrics:
            self.per_query_scores[metric.name] = []

        # compute per-query scores
        query_ids = sorted(set(qrels.keys()) & set(results.keys()))
        if len(query_ids) < len(qrels):
            logger.warning(
                f"Only {len(query_ids)}/{len(qrels)} queries have results"
            )

        for query_id in query_ids:
            query_qrels = qrels[query_id]
            query_results = results[query_id]

            # build relevance labels in retrieval order
            relevance_labels = [
                query_qrels.get(doc["doc_id"], 0) for doc in query_results
            ]
            total_relevant = sum(1 for rel in query_qrels.values() if rel > 0)

            for metric in self.metrics:
                score = metric.compute(
                    relevance_labels, total_relevant=total_relevant
                )
                self.per_query_scores[metric.name].append(score)

        # aggregate
        metrics_dict = {}
        for metric in self.metrics:
            scores = self.per_query_scores[metric.name]
            if self.bootstrap is not None:
                metrics_dict[metric.name] = self.bootstrap.compute(scores)
            else:
                mean_score = sum(scores) / len(scores) if scores else 0.0
                metrics_dict[metric.name] = {"mean": mean_score}

        return metrics_dict

