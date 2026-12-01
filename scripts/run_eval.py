"""
Compare retrieval setups on a BEIR dataset.

    python scripts/run_eval.py --data data/scifact
    python scripts/run_eval.py --data data/scifact --modes bm25 dense --no-rerank
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragkit.chunking import chunk_corpus
from ragkit.data import load_beir
from ragkit.metrics import evaluate, per_query_misses
from ragkit.retriever import Retriever

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/scifact")
p.add_argument("--split", default="test")
p.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
p.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
p.add_argument("--embedder", choices=["st", "tfidf"], default="st")
p.add_argument("--modes", nargs="+", default=["bm25", "dense", "hybrid", "hybrid+rerank"])
p.add_argument("--no-rerank", action="store_true")
p.add_argument("--chunk-size", type=int, default=200)
p.add_argument("--overlap", type=int, default=40)
p.add_argument("--candidates", type=int, default=50)
p.add_argument("--limit", type=int, default=None, help="only run the first N queries")
p.add_argument("--out", default="results")
args = p.parse_args()

corpus, queries, qrels = load_beir(args.data, args.split)
if args.limit:
    queries = dict(list(queries.items())[: args.limit])
print(f"{len(corpus)} docs, {len(queries)} queries")

chunks = chunk_corpus(corpus, args.chunk_size, args.overlap)
print(f"{len(chunks)} chunks")

if args.embedder == "st":
    from ragkit.embed import SentenceTransformerEmbedder
    embedder = SentenceTransformerEmbedder(args.embed_model)
else:
    from ragkit.embed import TfidfEmbedder
    embedder = TfidfEmbedder([c.text for c in chunks])

reranker = None
modes = args.modes
if args.no_rerank:
    modes = [m for m in modes if "rerank" not in m]
elif any("rerank" in m for m in modes):
    from ragkit.rerank import CrossEncoderReranker
    reranker = CrossEncoderReranker(args.rerank_model)

t0 = time.time()
retriever = Retriever(chunks, embedder=embedder, reranker=reranker)
print(f"indexed in {time.time() - t0:.1f}s\n")

results = {}
for mode in modes:
    t0 = time.time()
    run = {qid: retriever.search(q, mode=mode, k=10, candidates=args.candidates) for qid, q in queries.items()}
    elapsed = time.time() - t0
    scores = evaluate(run, qrels)
    scores["ms/query"] = 1000 * elapsed / len(queries)
    scores["misses@10"] = len(per_query_misses(run, qrels, 10))
    results[mode] = {"scores": scores, "run": run}

cols = ["recall@1", "recall@5", "recall@10", "ndcg@10", "mrr@10", "misses@10", "ms/query"]
print("| mode | " + " | ".join(cols) + " |")
print("|---" * (len(cols) + 1) + "|")
for mode, r in results.items():
    s = r["scores"]
    cells = [f"{s[c]:.0f}" if c in ("misses@10", "ms/query") else f"{s[c]:.3f}" for c in cols]
    print(f"| {mode} | " + " | ".join(cells) + " |")

out = Path(args.out)
out.mkdir(exist_ok=True)
name = f"{Path(args.data).name}_{args.split}_{args.embedder}.json"
with open(out / name, "w") as f:
    json.dump({"args": vars(args), "results": results}, f, indent=1)
print(f"\nsaved runs to {out / name}")
