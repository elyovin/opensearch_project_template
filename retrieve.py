from __future__ import annotations

import importlib
import warnings

import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.metrics.evaluator import Evaluator
from src.pipeline.retrieval_pipeline import RetrievalPipeline
from src.utils.init_utils import set_random_seed, setup_saving_and_logging
from src.utils.io_utils import ROOT_PATH

warnings.filterwarnings("ignore", category=UserWarning)


def _resolve_metric_classes(class_paths: list[str]) -> list[type]:
    """Resolve dotted class paths to actual classes."""
    classes = []
    for path in class_paths:
        module_path, class_name = path.rsplit(".", 1)
        module = importlib.import_module(module_path)
        classes.append(getattr(module, class_name))

    return classes


@hydra.main(version_base=None, config_path="src/configs", config_name="retrieve")
def main(config):
    """
    Run retrieval pipeline: retrieve, rerank, evaluate.

    Loads queries and qrels from the configured dataset, retrieves
    documents from OpenSearch, optionally re-ranks, and evaluates
    using configured IR metrics with bootstrap confidence intervals.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.pipeline.seed)

    project_config = OmegaConf.to_container(config)
    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, project_config)

    client = instantiate(config.opensearch)
    dataset = instantiate(config.dataset)

    queries = dataset.load_queries()
    qrels = dataset.load_qrels()
    logger.info(f"Loaded {len(queries)} queries, {len(qrels)} qrels")

    retriever = instantiate(
        config.retriever,
        client=client,
        index_name=config.pipeline.index_name,
    )
    reranker = instantiate(config.reranker)

    # build evaluator from metric classes and k_values
    metric_classes = _resolve_metric_classes(config.metrics.metric_classes)
    bootstrap = instantiate(config.metrics.bootstrap)
    evaluator = Evaluator(
        metric_classes=metric_classes,
        k_values=list(config.metrics.k_values),
        bootstrap=bootstrap,
    )

    save_dir = ROOT_PATH / config.pipeline.save_dir / config.writer.run_name

    pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
        evaluator=evaluator,
        writer=writer,
        save_dir=save_dir,
    )

    metrics = pipeline.run(queries, qrels)

    # print summary
    print("\nResults:")
    for metric_name, values in metrics.items():
        mean = values["mean"]
        if "ci_lower" in values:
            print(
                f"  {metric_name:20s}: {mean:.4f} "
                f"[{values['ci_lower']:.4f}, {values['ci_upper']:.4f}]"
            )
        else:
            print(f"  {metric_name:20s}: {mean:.4f}")


if __name__ == "__main__":
    main()
