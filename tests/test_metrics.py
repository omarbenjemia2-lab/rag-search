import math

import pytest

from ragkit.metrics import evaluate, mrr_at_k, ndcg_at_k, per_query_misses, recall_at_k


def test_recall():
    rel = {"a": 1, "b": 1}
    assert recall_at_k(["a", "x", "b"], rel, 1) == 0.5
    assert recall_at_k(["a", "x", "b"], rel, 3) == 1.0
    assert recall_at_k(["x", "y"], rel, 2) == 0.0


def test_mrr():
    assert mrr_at_k(["x", "a"], {"a": 1}, 10) == 0.5
    assert mrr_at_k(["x", "a"], {"a": 1}, 1) == 0.0


def test_ndcg_perfect_and_partial():
    rel = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b"], rel, 2) == pytest.approx(1.0)
    # one relevant doc at rank 2 out of 2 relevant
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["x", "a"], rel, 2) == pytest.approx(expected)


def test_evaluate_ignores_queries_without_run():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    run = {"q1": ["a"]}
    assert evaluate(run, qrels, ks=(1,))["recall@1"] == 1.0


def test_misses():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    run = {"q1": ["a"], "q2": ["c"]}
    assert per_query_misses(run, qrels) == ["q2"]
