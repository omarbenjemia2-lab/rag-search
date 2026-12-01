# rag-search

Retrieval pipeline for question answering over scientific abstracts, with an eval harness to measure what each piece actually adds.

Dataset: [SciFact](https://github.com/allenai/scifact) (BEIR version), 5k abstracts and 300 test claims with relevance judgments.

## What's in it

- **Chunking**: word windows with overlap (`ragkit/chunking.py`)
- **BM25**: implemented from scratch, inverted index (`ragkit/bm25.py`)
- **Dense retrieval**: `bge-small-en-v1.5` embeddings, brute force inner product (`ragkit/index.py`)
- **Hybrid**: BM25 + dense fused with reciprocal rank fusion
- **Reranking**: cross-encoder (`ms-marco-MiniLM-L-6-v2`) over the top 50 hybrid candidates
- **Evals**: recall@k, nDCG@10, MRR, plus the list of queries where nothing relevant is in the top 10
- **Answering**: LLM answer restricted to retrieved chunks, with inline citations that are parsed and mapped back to doc ids

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_scifact.py
```

## Running the evals

```bash
python scripts/run_eval.py --data data/scifact
```

Prints a table comparing `bm25`, `dense`, `hybrid` and `hybrid+rerank`, and saves the full runs to `results/` so individual queries can be inspected.

Some useful variations:

```bash
python scripts/run_eval.py --chunk-size 100 --overlap 20       # smaller chunks
python scripts/run_eval.py --embed-model BAAI/bge-base-en-v1.5  # bigger embedder
python scripts/run_eval.py --candidates 100                    # bigger rerank pool
python scripts/run_eval.py --embedder tfidf --no-rerank        # no model download
```

## Results

SciFact test split, 300 queries.

| mode | recall@1 | recall@5 | recall@10 | ndcg@10 | mrr@10 | misses@10 | ms/query |
|---|---|---|---|---|---|---|---|

<!-- paste the table printed by run_eval.py here -->

## Asking questions

```bash
export OPENAI_API_KEY=...
python scripts/ask.py "Does vitamin D supplementation reduce fracture risk?"
```

Any OpenAI-compatible endpoint works. For a local model with Ollama:

```bash
export OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama RAG_MODEL=llama3.1
```

## Design notes

- Retrieval is evaluated at the document level. Chunks are mapped back to their doc and a doc takes the rank of its best chunk, since that's what the qrels judge.
- No vector DB. At 5k docs a numpy matmul is a few ms per query, and it keeps the comparison between methods clean. FAISS or pgvector would be the next step for a bigger corpus.
- RRF instead of a weighted score sum because BM25 and cosine scores live on different scales and RRF only needs ranks.
- The reranker only sees the top 50 candidates, so it can't fix recall, only ordering. `--candidates` controls that tradeoff against latency.

## Tests

```bash
pytest
```

Tests run on a 5-doc fixture with the TF-IDF embedder, no model download needed.
