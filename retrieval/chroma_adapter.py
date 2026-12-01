def from_chroma(collection, embed_query=None):
    """Build (docs, dense_fn) from an existing Chroma collection (your RAG Assistant's store).
    embed_query: optional fn(str) -> list[float], needed if you embedded chunks yourself instead of using Chroma's embedder."""
    data = collection.get()
    docs = dict(zip(data["ids"], data["documents"]))

    def dense_fn(query: str, k: int):
        kwargs = {"query_embeddings": [embed_query(query)]} if embed_query else {"query_texts": [query]}
        res = collection.query(n_results=min(k, len(docs)), **kwargs)
        return [(i, -d) for i, d in zip(res["ids"][0], res["distances"][0])]  # higher = better

    return docs, dense_fn
