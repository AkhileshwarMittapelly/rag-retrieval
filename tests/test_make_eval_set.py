from evals.make_eval_set import draft, copies_wording, norm

S1 = "The retention period for audit logs is ninety days, after which logs are archived to cold storage."
S2 = "Employees must complete the security training module every twelve months without exception."
DOCS = {
    "c1": "Intro text about the policy overview and scope of this document. " + S1 + " Further detail follows here in the text.",
    "c2": S1 + " Further detail follows here in the text, including who approves archival requests for the team.",  # overlaps c1
    "c3": "Another section. " + S2 + " More context on enforcement, reporting channels, and the escalation process for managers.",
    "tiny": "Too short.",
}


def good_ask(chunk, kind):
    s = S1 if S1 in chunk else S2
    return {"question": "How long are audit logs kept before archiving?" if s == S1 else "How often is training required?",
            "evidence": s}


def test_overlapping_chunks_are_all_marked_relevant():
    rows = draft(DOCS, good_ask, n=10, seed=1)
    audit = next(r for r in rows if "audit" in r["question"])
    assert set(audit["relevant_ids"]) == {"c1", "c2"}


def test_short_chunks_are_skipped_and_n_is_respected():
    rows = draft(DOCS, good_ask, n=2, seed=1)
    assert len(rows) <= 2 and all(r["source_chunk"] != "tiny" for r in rows)


def test_rejects_evidence_that_is_not_in_the_chunk():
    bad = lambda chunk, kind: {"question": "What is this?", "evidence": "text the model made up"}
    assert draft(DOCS, bad, n=5) == []


def test_rejects_malformed_model_output():
    def broken(chunk, kind):
        raise ValueError("not json")
    assert draft(DOCS, broken, n=5) == []


def test_semantic_question_that_copies_wording_is_rejected():
    copy = lambda chunk, kind: {"question": "Is it true that audit logs is ninety days after which logs", "evidence": S1}
    rows = draft({"c1": DOCS["c1"]}, copy, n=1, exact_share=0.0)
    assert rows == []


def test_duplicates_are_dropped_and_seed_is_deterministic():
    same = lambda chunk, kind: {"question": "Same question?", "evidence": S1 if S1 in chunk else S2}
    assert len(draft(DOCS, same, n=5)) == 1
    assert draft(DOCS, good_ask, n=5, seed=3) == draft(DOCS, good_ask, n=5, seed=3)


def test_copies_wording_detects_window():
    assert copies_wording("what is the retention period for audit logs", DOCS["c1"])
    assert not copies_wording("how long do you keep logs", DOCS["c1"])
