import math

Run = dict[str, list[str]]           # qid -> ranked doc ids
Qrels = dict[str, dict[str, int]]    # qid -> {doc_id: relevance}


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for d in ranked[:k] if d in relevant)
    return hits / len(relevant)


def mrr_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(run: Run, qrels: Qrels, ks=(1, 5, 10)) -> dict[str, float]:
    qids = [q for q in qrels if q in run]
    if not qids:
        raise ValueError("no overlap between run and qrels")

    out = {}
    for k in ks:
        out[f"recall@{k}"] = sum(recall_at_k(run[q], qrels[q], k) for q in qids) / len(qids)
        out[f"ndcg@{k}"] = sum(ndcg_at_k(run[q], qrels[q], k) for q in qids) / len(qids)
    kmax = max(ks)
    out[f"mrr@{kmax}"] = sum(mrr_at_k(run[q], qrels[q], kmax) for q in qids) / len(qids)
    return out


def per_query_misses(run: Run, qrels: Qrels, k: int = 10) -> list[str]:
    """Queries where nothing relevant shows up in the top k. Useful for looking at failures by hand."""
    return [q for q in qrels if q in run and recall_at_k(run[q], qrels[q], k) == 0]
