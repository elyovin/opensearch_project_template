from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from src.datasets.base_dataset import BaseDataset

logger = logging.getLogger(__name__)


class BeirDataset(BaseDataset):
    """
    Dataset loader for BEIR-format data.

    Expected directory structure:
        data_dir/
            corpus.jsonl        # {"_id": str, "title": str, "text": str}
            queries.jsonl       # {"_id": str, "text": str}
            qrels/
                test.tsv        # query-id  corpus-id  score
                dev.tsv         # (optional)

    Args:
        data_dir (str): path to the dataset directory.
        split (str): which qrels split to load (e.g. "test", "dev").
    """

    def __init__(self, data_dir: str, split: str = "test"):
        self.data_dir = Path(data_dir)
        self.split = split

    def load_corpus(self) -> dict[str, dict]:
        corpus_path = self.data_dir / "corpus.jsonl"
        corpus = {}
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line.strip())
                doc_id = str(doc["_id"])
                corpus[doc_id] = {
                    "title": doc.get("title", ""),
                    "text": doc.get("text", ""),
                }
        logger.info(f"Loaded corpus with {len(corpus)} documents from {corpus_path}")

        return corpus

    def load_queries(self) -> dict[str, str]:
        queries_path = self.data_dir / "queries.jsonl"
        queries = {}
        with open(queries_path, "r", encoding="utf-8") as f:
            for line in f:
                query = json.loads(line.strip())
                query_id = str(query["_id"])
                queries[query_id] = query["text"]
        logger.info(f"Loaded {len(queries)} queries from {queries_path}")

        return queries

    def load_qrels(self) -> dict[str, dict[str, int]]:
        qrels_path = self.data_dir / "qrels" / f"{self.split}.tsv"
        qrels = {}
        with open(qrels_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            header = next(reader)  # skip header
            for row in reader:
                query_id, doc_id, score = str(row[0]), str(row[1]), int(row[2])
                if query_id not in qrels:
                    qrels[query_id] = {}
                qrels[query_id][doc_id] = score
        logger.info(
            f"Loaded qrels for {len(qrels)} queries from {qrels_path}"
        )

        return qrels
