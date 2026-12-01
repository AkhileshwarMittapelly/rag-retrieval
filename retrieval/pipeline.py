from typing import Callable

from .bm25 import BM25
from .fusion import reciprocal_rank_fusion

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")
DenseFn = Callable[[str, int], list[tuple[str, float]]]
Reranker = Callable[[str, list[tuple[str, str]]], list[float]]


class HybridRetriever:
    def __init__(self, docs: dict[str, str], dense_fn: DenseFn, reranker: Reranker | None = None, pool: int = 30):
        self.docs, self.dense_fn, self.reranker, self.pool = docs, dense_fn, reranker, pool
        self.bm25 = BM25(docs)

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank") -> list[tuple[str, float]]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "dense":
            return self.dense_fn(query, k)
        if mode == "bm25":
            return self.bm25.search(query, k)
        fused = reciprocal_rank_fusion(
            [[i for i, _ in self.dense_fn(query, self.pool)], [i for i, _ in self.bm25.search(query, self.pool)]]
        )
        if mode == "hybrid":
            return fused[:k]
        if self.reranker is None:
            raise ValueError("mode 'hybrid_rerank' needs a reranker")
        candidates = [(i, self.docs[i]) for i, _ in fused[: self.pool]]
        scores = self.reranker(query, candidates)
        ranked = sorted(zip((i for i, _ in candidates), scores), key=lambda x: (-x[1], x[0]))
        return ranked[:k]
