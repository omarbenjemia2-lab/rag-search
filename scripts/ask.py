"""
    python scripts/ask.py "Does vitamin D supplementation reduce fracture risk?"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragkit.answer import answer
from ragkit.chunking import chunk_corpus
from ragkit.data import load_beir
from ragkit.embed import SentenceTransformerEmbedder
from ragkit.rerank import CrossEncoderReranker
from ragkit.retriever import Retriever

p = argparse.ArgumentParser()
p.add_argument("question")
p.add_argument("--data", default="data/scifact")
p.add_argument("-k", type=int, default=5)
p.add_argument("--model", default=None)
args = p.parse_args()

corpus, _, _ = load_beir(args.data)
chunks = chunk_corpus(corpus)
retriever = Retriever(chunks, SentenceTransformerEmbedder(), CrossEncoderReranker())

hits = retriever.search_chunks(args.question, mode="hybrid+rerank", k=args.k)
top = [retriever.chunks[cid] for cid, _ in hits]

res = answer(args.question, top, model=args.model)
print(res["answer"])
print("\nsources:", ", ".join(res["sources"]) or "(none cited)")
