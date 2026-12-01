class CrossEncoderReranker:
    """Scores (query, chunk) pairs jointly. Slower than vector search, so run it on a small candidate pool only."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder  # lazy: only needed if you rerank

        self.model = CrossEncoder(model_name)

    def __call__(self, query: str, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, text) for _, text in pairs])]
