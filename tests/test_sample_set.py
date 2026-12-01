import json
from evals.make_eval_set import norm, copies_wording

chunks = {r["id"]: r["text"] for r in map(json.loads, open("sample/sample_chunks.jsonl"))}
rows = [json.loads(l) for l in open("sample/eval_set.sample.jsonl")]


def test_sample_has_30_to_50_questions_with_both_types():
    assert 30 <= len(rows) <= 50
    assert {r["type"] for r in rows} == {"semantic", "exact"}


def test_every_relevant_id_exists_and_contains_the_evidence():
    for r in rows:
        assert r["relevant_ids"] and r["source_chunk"] in r["relevant_ids"]
        for cid in r["relevant_ids"]:
            assert norm(r["evidence"]) in norm(chunks[cid]), (r["question"], cid)


def test_every_chunk_containing_the_evidence_is_listed():
    for r in rows:
        found = sorted(i for i, t in chunks.items() if norm(r["evidence"]) in norm(t))
        assert r["relevant_ids"] == found, r["question"]


def test_semantic_questions_do_not_copy_chunk_wording():
    for r in rows:
        if r["type"] == "semantic":
            assert not copies_wording(r["question"], chunks[r["source_chunk"]]), r["question"]


def test_some_questions_have_more_than_one_relevant_chunk():
    assert any(len(r["relevant_ids"]) > 1 for r in rows)
