import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Doc:
    id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.text}" if self.title else self.text


def load_beir(path: str | Path, split: str = "test"):
    """Loads a dataset in BEIR format (corpus.jsonl, queries.jsonl, qrels/<split>.tsv)."""
    path = Path(path)

    corpus = {}
    with open(path / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            corpus[str(row["_id"])] = Doc(str(row["_id"]), row.get("title", ""), row["text"])

    queries = {}
    with open(path / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]

    qrels: dict[str, dict[str, int]] = {}
    with open(path / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, did, score in reader:
            if int(score) > 0:
                qrels.setdefault(qid, {})[did] = int(score)

    # only keep queries that have judgments for this split
    queries = {qid: q for qid, q in queries.items() if qid in qrels}
    return corpus, queries, qrels
