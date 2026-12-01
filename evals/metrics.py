def hit_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return float(any(i in relevant for i in ranked[:k]))


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for rank, i in enumerate(ranked, start=1):
        if i in relevant:
            return 1.0 / rank
    return 0.0
