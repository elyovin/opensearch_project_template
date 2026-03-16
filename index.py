import warnings

import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict

from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="index")
def main(config):
    """
    Index documents into OpenSearch.

    Loads the corpus from the configured dataset and indexes it
    using the configured indexer. Skips if the index already exists
    (set force_reindex=True to recreate).

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.pipeline.seed)

    logger = setup_saving_and_logging(config)

    client = instantiate(config.opensearch)
    dataset = instantiate(config.dataset)

    corpus = dataset.load_corpus()
    logger.info(f"Loaded corpus with {len(corpus)} documents")

    force_reindex = config.indexer.get("force_reindex", False)
    with open_dict(config.indexer):
        del config.indexer["force_reindex"]
    indexer = instantiate(
        config.indexer,
        client=client,
        index_settings=OmegaConf.to_container(config.index_settings, resolve=True),
    )
    indexer.index(corpus, force_reindex=force_reindex)

    logger.info("Indexing complete.")


if __name__ == "__main__":
    main()
