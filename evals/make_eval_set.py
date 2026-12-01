"""Draft an eval set from YOUR Chroma store with an LLM, then review it by hand.
  pip install anthropic
  ANTHROPIC_API_KEY=... python -m evals.make_eval_set --chroma-path ./chroma_db --collection <name> --n 40

For each sampled chunk the model writes one question plus a verbatim evidence sentence. The script then marks EVERY chunk
containing that sentence as relevant, so overlapping chunks (from chunk overlap) don't count as false misses.
"""
import argparse
import json
import os
import random
import re

PROMPT = """You are writing test questions for a document search system.
Chunk:
\"\"\"{chunk}\"\"\"

Write ONE question that this chunk answers and that a reader could not answer without it.
{style}
Also return "evidence": one exact sentence or phrase copied character for character from the chunk that answers the question (max 200 characters).
Reply with JSON only: {{"question": "...", "evidence": "..."}}"""

STYLES = {
    "semantic": "Paraphrase: do NOT reuse distinctive wording from the chunk. Ask the way someone who has not read it would.",
    "exact": "Include one specific term from the chunk (a name, number, code, acronym or technical term) exactly as written.",
}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def copies_wording(question: str, chunk: str, n: int = 6) -> bool:
    """True if the question reuses n consecutive words of the chunk (too easy for keyword search)."""
    words = lambda s: re.findall(r"[a-z0-9]+", s.lower())  # ignore punctuation, so "days," still matches "days"
    q, c = words(question), " " + " ".join(words(chunk)) + " "
    return any(" " + " ".join(q[i:i + n]) + " " in c for i in range(len(q) - n + 1))


def draft(docs: dict[str, str], ask_fn, n: int = 40, seed: int = 0, exact_share: float = 0.35, min_chars: int = 200) -> list[dict]:
    rng = random.Random(seed)
    ids = sorted(i for i, t in docs.items() if len(t) >= min_chars)
    rng.shuffle(ids)
    normed = {i: norm(t) for i, t in docs.items()}
    out, seen = [], set()
    for cid in ids:
        if len(out) >= n:
            break
        kind = "exact" if rng.random() < exact_share else "semantic"
        try:
            r = ask_fn(docs[cid], kind)
            q, ev = r["question"].strip(), norm(r["evidence"])
        except Exception:
            continue  # malformed model output: skip this chunk
        if not q or q.lower() in seen or not ev or ev not in normed[cid]:
            continue  # empty, duplicate, or evidence is not verbatim from the chunk
        if kind == "semantic" and copies_wording(q, docs[cid]):
            continue
        seen.add(q.lower())
        out.append({"question": q, "type": kind, "evidence": r["evidence"].strip(),
                    "source_chunk": cid, "relevant_ids": sorted(i for i, t in normed.items() if ev in t)})
    return out


def claude_ask_fn(model: str):
    import anthropic

    client = anthropic.Anthropic()

    def ask(chunk: str, kind: str) -> dict:
        msg = client.messages.create(model=model, max_tokens=300,
                                     messages=[{"role": "user", "content": PROMPT.format(chunk=chunk, style=STYLES[kind])}])
        text = "".join(b.text for b in msg.content if b.type == "text")
        return json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip()).strip())

    return ask


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroma-path", required=True)
    ap.add_argument("--collection", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=os.getenv("EVAL_MODEL", "claude-sonnet-5-5"))
    ap.add_argument("--out", default="evals/eval_set.jsonl")
    a = ap.parse_args()

    import chromadb

    data = chromadb.PersistentClient(path=a.chroma_path).get_collection(a.collection).get()
    docs = dict(zip(data["ids"], data["documents"]))
    rows = draft(docs, claude_ask_fn(a.model), a.n, a.seed)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} questions to {a.out}. Review every line: delete bad questions, fix unclear ones.")
    for r in rows:
        print(f"[{r['type']:8}] {r['question']}  -> {len(r['relevant_ids'])} relevant chunk(s)")
