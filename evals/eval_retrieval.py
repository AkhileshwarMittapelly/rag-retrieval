"""Compare dense vs BM25 vs hybrid vs hybrid+rerank on YOUR eval set and YOUR Chroma store.

Eval set (JSONL), one per line: {"question": "...", "relevant_ids": ["chunk-id", ...]}
  python -m evals.eval_retrieval --eval evals/eval_set.jsonl --chroma-path ./chroma_db --collection <name> --rerank
"""
import argparse
import json
import time

from retrieval.pipeline import HybridRetriever, MODES
from .metrics import hit_at_k, recall_at_k, reciprocal_rank


def evaluate(retriever: HybridRetriever, examples: list[dict], modes, k: int) -> dict[str, dict[str, float]]:
    results = {}
    for mode in modes:
        hits, recalls, rrs, t0 = [], [], [], time.perf_counter()
        for ex in examples:
            rel = set(ex["relevant_ids"])
            ranked = [i for i, _ in retriever.search(ex["question"], k=k, mode=mode)]
            hits.append(hit_at_k(ranked, rel, k))
            recalls.append(recall_at_k(ranked, rel, k))
            rrs.append(reciprocal_rank(ranked, rel))
        n = len(examples)
        results[mode] = {
            f"hit@{k}": sum(hits) / n,
            f"recall@{k}": sum(recalls) / n,
            "mrr": sum(rrs) / n,
            "ms/query": (time.perf_counter() - t0) * 1000 / n,
        }
    return results


def print_table(results: dict[str, dict[str, float]]) -> None:
    cols = list(next(iter(results.values())))
    print(f"{'mode':<15}" + "".join(f"{c:>12}" for c in cols))
    for mode, r in results.items():
        print(f"{mode:<15}" + "".join(f"{r[c]:>12.3f}" for c in cols))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--chroma-path", required=True)
    ap.add_argument("--collection", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--rerank", action="store_true", help="include hybrid_rerank (downloads a cross-encoder)")
    a = ap.parse_args()

    import chromadb
    from retrieval.chroma_adapter import from_chroma
    from retrieval.rerank import CrossEncoderReranker

    docs, dense_fn = from_chroma(chromadb.PersistentClient(path=a.chroma_path).get_collection(a.collection))
    retriever = HybridRetriever(docs, dense_fn, CrossEncoderReranker() if a.rerank else None)
    examples = [json.loads(line) for line in open(a.eval, encoding="utf-8") if line.strip()]
    print(f"{len(examples)} questions, {len(docs)} chunks\n")
    print_table(evaluate(retriever, examples, [m for m in MODES if a.rerank or m != "hybrid_rerank"], a.k))
