# rag-retrieval: hybrid search + reranking + retrieval evals

Drop-in upgrade for the RAG Assistant's retrieval step.

Pipeline: dense (Chroma) + BM25 -> reciprocal rank fusion -> optional cross-encoder rerank on the top 30 candidates.

## Use in the RAG Assistant (FastAPI)
  from retrieval.chroma_adapter import from_chroma
  from retrieval.pipeline import HybridRetriever
  from retrieval.rerank import CrossEncoderReranker

  docs, dense_fn = from_chroma(collection)                 # your existing Chroma collection
  retriever = HybridRetriever(docs, dense_fn, CrossEncoderReranker())
  top = retriever.search(question, k=5, mode="hybrid_rerank")   # [(chunk_id, score)]
  context = "\n\n".join(docs[i] for i, _ in top)           # replaces the old collection.query(...) step

Rebuild the retriever after /upload and /clear (the BM25 index is built from the chunks at construction).

## Measure it (before/after)
1. Draft the eval set from your own chunks (needs ANTHROPIC_API_KEY, pip install anthropic):
   python -m evals.make_eval_set --chroma-path <your chroma dir> --collection <name> --n 40
   It samples chunks, asks the model for a question plus a verbatim evidence sentence, and marks every chunk containing
   that sentence as relevant (so chunk overlap doesn't count as a miss). About a third are exact-term questions.
   Then REVIEW the file by hand: delete vague or ambiguous questions, fix wrong IDs. Hand-checked is the point.
   Format: {"question": "...", "relevant_ids": ["<chunk id>"]} per line.
2. pip install -r requirements.txt
3. python -m evals.eval_retrieval --eval evals/eval_set.jsonl --chroma-path <your chroma dir> --collection <name> --rerank
   Prints hit@5, recall@5, MRR and ms/query for dense, bm25, hybrid and hybrid_rerank.

Only quote numbers you measured on your own eval set. Report latency too: reranking adds cost per query.

## Tests
  pip install pytest && pytest

## Sample data (format reference)
sample/sample_chunks.jsonl: 16 chunks of a made-up company handbook. sample/eval_set.sample.jsonl: 36 questions
(26 paraphrased, 10 exact-term) with relevant chunk ids. Some questions list 2 chunks, because the chunks overlap.
Tests check that every id exists and contains the evidence. It is a format example only: replace it with questions
drafted from your own documents (make_eval_set.py) and quote numbers only from your own set.
