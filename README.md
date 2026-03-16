# OpenSearch Retrieval Pipeline Template

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#project-structure">Project Structure</a> •
  <a href="#license">License</a>
</p>

## Installation

0. (Optional) Create and activate new environment using [`conda`](https://conda.io/projects/conda/en/latest/user-guide/getting-started.html) or `venv` ([`+pyenv`](https://github.com/pyenv/pyenv)).

   ```bash
   conda create -n retrieval_env python=3.11
   conda activate retrieval_env
   ```

1. Install all required packages

   ```bash
   pip install -r requirements.txt
   ```

2. Install `pre-commit`:
   ```bash
   pre-commit install
   ```

3. Start an OpenSearch instance via Docker:

   ```bash
   docker run -d --name opensearch -p 9200:9200 -p 9600:9600 \
       -e "discovery.type=single-node" \
       -e "OPENSEARCH_INITIAL_ADMIN_PASSWORD=<YourPassword>" \
       opensearchproject/opensearch:latest
   ```

   Then update `src/configs/opensearch/default.yaml` with the matching `auth_password`.

   See [OpenSearch docs](https://opensearch.org/docs/latest/install-and-configure/install-opensearch/index/) for other installation methods.

## How To Use

### 1. Prepare your dataset

Place your dataset in BEIR format under `data/`:

```
data/your_dataset/
    corpus.jsonl        # {"_id": "doc1", "title": "...", "text": "..."}
    queries.jsonl       # {"_id": "q1", "text": "..."}
    qrels/
        test.tsv        # query-id    corpus-id    score
```

### 2. Index documents

```bash
python3 index.py
```

Override config values via CLI:
```bash
python3 index.py indexer.index_name=my_custom_index dataset.data_dir=data/my_dataset
```

### 3. Retrieve and evaluate

```bash
python3 retrieve.py
```

With custom config overrides:
```bash
python3 retrieve.py \
    pipeline.index_name=my_custom_index \
    dataset.data_dir=data/my_dataset \
    retriever.top_k=50 \
    writer.run_name=bm25_top50
```

### Evaluation Metrics

All metrics are computed at configurable @k cutoffs (default: 1, 3, 5, 10, 20, 100):

- **nDCG@k** - Normalized Discounted Cumulative Gain
- **MRR@k** - Mean Reciprocal Rank
- **Precision@k** - Precision at k
- **Recall@k** - Recall at k

All metrics include bootstrap confidence intervals (95% CI, 1000 iterations).

## Project Structure

```
index.py                    # Index documents into OpenSearch
retrieve.py                 # Retrieve + rerank + evaluate
src/
  client/                   # OpenSearch client wrapper
  indexer/                  # Document indexing (BM25Indexer, ...)
  retriever/                # Query retrieval (BM25Retriever, ...)
  reranker/                 # Re-ranking (NoReranker, ...)
  datasets/                 # Dataset loaders (BeirDataset, ...)
  metrics/                  # IR metrics (nDCG, MRR, P, R) + bootstrap CI
  pipeline/                 # RetrievalPipeline orchestrator
  logger/                   # WandB experiment tracking
  utils/                    # Utilities (I/O, seeding, saving)
  configs/                  # Hydra YAML configs
```

## Adding a Custom Dataset

1. Create a new class extending `BaseDataset` in `src/datasets/`
2. Implement `load_corpus()`, `load_queries()`, and `load_qrels()`
3. Add a YAML config in `src/configs/dataset/`
4. Run with `python3 index.py dataset=your_config`

## Adding a Custom Retriever

1. Create a new class extending `BaseRetriever` in `src/retriever/`
2. Implement `build_query(query_text) -> dict`
3. Add a YAML config in `src/configs/retriever/`
4. Run with `python3 retrieve.py retriever=your_config`

## Adding a Custom Reranker

1. Create a new class extending `BaseReranker` in `src/reranker/`
2. Implement `rerank(query_text, results) -> list[dict]`
3. Add a YAML config in `src/configs/reranker/`
4. Run with `python3 retrieve.py reranker=your_config`

## Credits

This repository is based on a modified fork of [ml_project_template](https://github.com/Blinorot/pytorch_project_template).

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
