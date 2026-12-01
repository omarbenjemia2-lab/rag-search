from collections import defaultdict

from .bm25 import BM25
from .chunking import Chunk
from .index import DenseIndex


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion. k=60 is the value from the original paper, haven't tuned it."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def to_doc_ranking(chunk_hits: list[tuple[str, float]], chunk_to_doc: dict[str, str]) -> list[str]:
    # a doc gets the rank of its best chunk
    seen = set()
    docs = []
    for cid, _ in chunk_hits:
        did = chunk_to_doc[cid]
        if did not in seen:
            seen.add(did)
            docs.append(did)
    return docs


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder=None, reranker=None):
        self.chunks = {c.id: c for c in chunks}
        self.chunk_to_doc = {c.id: c.doc_id for c in chunks}
        ids = [c.id for c in chunks]
        texts = [c.text for c in chunks]

        self.bm25 = BM25(texts, ids)
        self.embedder = embedder
        self.dense = DenseIndex(embedder.encode_docs(texts), ids) if embedder else None
        self.reranker = reranker

    def search_chunks(self, query: str, mode: str = "hybrid", k: int = 10, candidates: int = 50):
        if mode == "bm25":
            return self.bm25.search(query, k)

        if self.dense is None:
            raise ValueError(f"mode={mode} needs an embedder")

        dense_hits = self.dense.search(self.embedder.encode_queries([query]), candidates)[0]
        if mode == "dense":
            return dense_hits[:k]

        bm25_hits = self.bm25.search(query, candidates)
        fused = rrf([[c for c, _ in bm25_hits], [c for c, _ in dense_hits]])

        if mode == "hybrid":
            return fused[:k]
        if mode == "hybrid+rerank":
            if self.reranker is None:
                raise ValueError("mode=hybrid+rerank needs a reranker")
            pool = [(cid, self.chunks[cid].text) for cid, _ in fused[:candidates]]
            return self.reranker.rerank(query, pool, k)

        raise ValueError(f"unknown mode: {mode}")

    def search(self, query: str, mode: str = "hybrid", k: int = 10, candidates: int = 50) -> list[str]:
        # fetch more chunks than k since several chunks can map to the same doc
        hits = self.search_chunks(query, mode, k=k * 3, candidates=candidates)
        return to_doc_ranking(hits, self.chunk_to_doc)[:k]
