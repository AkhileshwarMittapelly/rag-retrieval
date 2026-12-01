import pytest

from retrieval.bm25 import BM25
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.pipeline import HybridRetriever
from evals.metrics import hit_at_k, recall_at_k, reciprocal_rank
from evals.eval_retrieval import evaluate

DOCS = {
    "a": "Our refund policy allows returns within thirty days of purchase.",
    "b": "Error code E4012 means the upload token has expired.",
    "c": "Shipping usually takes five business days for domestic orders.",
    "d": "Customers can reset their password from the account settings page.",
}


def test_bm25_finds_exact_identifier():
    assert BM25(DOCS).search("E4012", k=3)[0][0] == "b"


def test_bm25_returns_nothing_without_term_overlap():
    assert BM25(DOCS).search("zzzzz", k=3) == []


def test_rrf_prefers_documents_ranked_well_by_both_lists():
    fused = reciprocal_rank_fusion([["x", "shared", "y"], ["z", "shared", "w"]])
    assert fused[0][0] == "shared"


def test_rrf_is_deterministic_on_ties():
    assert reciprocal_rank_fusion([["a"], ["b"]]) == reciprocal_rank_fusion([["a"], ["b"]])


def test_metrics():
    ranked = ["x", "r1", "y", "r2"]
    rel = {"r1", "r2"}
    assert hit_at_k(ranked, rel, 1) == 0.0 and hit_at_k(ranked, rel, 2) == 1.0
    assert recall_at_k(ranked, rel, 2) == 0.5 and recall_at_k(ranked, rel, 4) == 1.0
    assert reciprocal_rank(ranked, rel) == 0.5 and reciprocal_rank(["x"], rel) == 0.0


def weak_dense(query, k):  # stand-in embedder that misses exact identifiers
    return [("d", -0.1), ("c", -0.2), ("a", -0.3)][:k]


def test_hybrid_recovers_what_dense_misses():
    r = HybridRetriever(DOCS, weak_dense)
    assert "b" not in [i for i, _ in r.search("E4012", k=3, mode="dense")]
    assert "b" in [i for i, _ in r.search("E4012", k=3, mode="hybrid")]


def test_reranker_reorders_candidates_and_respects_k():
    prefer_a = lambda q, pairs: [1.0 if i == "a" else 0.0 for i, _ in pairs]
    r = HybridRetriever(DOCS, weak_dense, reranker=prefer_a)
    out = r.search("refund", k=2, mode="hybrid_rerank")
    assert out[0][0] == "a" and len(out) == 2


def test_mode_validation():
    r = HybridRetriever(DOCS, weak_dense)
    with pytest.raises(ValueError):
        r.search("q", mode="nope")
    with pytest.raises(ValueError):
        r.search("q", mode="hybrid_rerank")  # no reranker supplied


def test_evaluate_reports_hybrid_above_dense_on_identifier_question():
    r = HybridRetriever(DOCS, weak_dense)
    res = evaluate(r, [{"question": "E4012", "relevant_ids": ["b"]}], ["dense", "hybrid"], k=3)
    assert res["dense"]["recall@3"] == 0.0 and res["hybrid"]["recall@3"] == 1.0
