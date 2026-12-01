from pathlib import Path

import numpy as np
import pytest

from ragkit.answer import extract_citations
from ragkit.bm25 import BM25
from ragkit.chunking import chunk_corpus, chunk_doc
from ragkit.data import Doc, load_beir
from ragkit.embed import TfidfEmbedder
from ragkit.index import DenseIndex
from ragkit.retriever import Retriever, rrf

FIXTURE = Path(__file__).parent / "fixtures" / "mini"


@pytest.fixture(scope="module")
def mini():
    return load_beir(FIXTURE)


def test_load_drops_unjudged_queries(mini):
    corpus, queries, qrels = mini
    assert len(corpus) == 5
    assert "q4" not in queries
    assert qrels["q1"] == {"d1": 1, "d5": 1}


def test_chunk_short_doc_is_one_chunk():
    chunks = chunk_doc(Doc("x", "", "one two three"), size=10, overlap=2)
    assert [c.id for c in chunks] == ["x#0"]


def test_chunk_overlap_covers_everything():
    words = [f"w{i}" for i in range(25)]
    chunks = chunk_doc(Doc("x", "", " ".join(words)), size=10, overlap=3)
    seen = set()
    for c in chunks:
        seen.update(c.text.split())
    assert seen == set(words)
    # consecutive chunks share exactly `overlap` words
    assert chunks[0].text.split()[-3:] == chunks[1].text.split()[:3]


def test_chunk_bad_overlap():
    with pytest.raises(ValueError):
        chunk_doc(Doc("x", "", "a b c"), size=5, overlap=5)


def test_bm25_ranks_obvious_match_first():
    bm = BM25(["the cat sat", "dogs bark loudly", "a cat and a dog"], ["a", "b", "c"])
    assert bm.search("cat", 3)[0][0] in {"a", "c"}
    assert bm.search("bark", 1)[0][0] == "b"
    assert bm.search("zebra") == []


def test_dense_index_order_and_roundtrip(tmp_path):
    vecs = np.eye(3, dtype=np.float32)
    idx = DenseIndex(vecs, ["a", "b", "c"])
    q = np.array([[0.1, 0.9, 0.3]], dtype=np.float32)
    assert [i for i, _ in idx.search(q, 3)[0]] == ["b", "c", "a"]

    idx.save(tmp_path / "idx.npz")
    again = DenseIndex.load(tmp_path / "idx.npz")
    assert again.ids == ["a", "b", "c"]


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert {fused[0][0], fused[1][0]} == {"a", "b"}
    assert fused[-1][0] in {"c", "d"}


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_retriever_end_to_end(mini, mode):
    corpus, queries, qrels = mini
    chunks = chunk_corpus(corpus)
    r = Retriever(chunks, embedder=TfidfEmbedder([c.text for c in chunks]))
    top = r.search(queries["q3"], mode=mode, k=3)
    assert top[0] == "d3"
    assert len(top) == len(set(top))  # no duplicate docs


def test_rerank_mode_without_reranker(mini):
    corpus, _, _ = mini
    chunks = chunk_corpus(corpus)
    r = Retriever(chunks, embedder=TfidfEmbedder([c.text for c in chunks]))
    with pytest.raises(ValueError):
        r.search("x", mode="hybrid+rerank")


def test_extract_citations():
    assert extract_citations("Yes [1], see also [3][2] and [9].", 3) == [1, 2, 3]
    assert extract_citations("I don't know.", 3) == []
