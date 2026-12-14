from clause_trap.segmenter import segment_contract_into_clauses
from clause_trap.quote_verifier import verify_quote_in_source, filter_verified_flags
from clause_trap.schemas import DetectedTrapFlag


def test_segments_keep_exact_offsets_and_short_clauses():
    doc = "  Terms.\n\nNo refunds. We may suspend accounts.\n\nEnd.  "
    segments = segment_contract_into_clauses(doc)
    assert len(segments) == 4
    assert [s.text for s in segments] == ["Terms.", "No refunds.", "We may suspend accounts.", "End."]
    assert all(doc[s.start_char:s.end_char] == s.text for s in segments)


def test_numbered_clauses_keep_their_list_markers():
    doc = "1. Notice is required\n2. Fees may change. Keep your receipt."
    segments = segment_contract_into_clauses(doc)
    assert [s.text for s in segments] == [
        "1. Notice is required", "2. Fees may change.", "Keep your receipt.",
    ]
    assert all(doc[s.start_char:s.end_char] == s.text for s in segments)


def test_verification_rejects_wrong_offsets_even_if_quote_exists_elsewhere():
    doc = "Same clause. Same clause."
    assert verify_quote_in_source(doc, "Same clause.", 0, 12)
    assert not verify_quote_in_source(doc, "Same clause.", 1, 13)
    assert not verify_quote_in_source(doc, "Same clause.", -1, 11)
    assert not verify_quote_in_source(doc, "Invented text", 0, 13)
    assert not verify_quote_in_source(doc, "", 0, 0)


def test_filter_marks_only_valid_quotes():
    doc = "No refunds."
    flag = DetectedTrapFlag(clause_index=0, label_id=0, trap_code="test", trap_name="Test",
        severity=8, badge_color="#fff", confidence=.8, exact_quote=doc, start_char=0,
        end_char=len(doc), plain_english_warning="Review clause", pushback_question="Can this change?")
    invalid = flag.model_copy(update={"start_char": 1})
    verified = filter_verified_flags(doc, [flag, invalid])
    assert len(verified) == 1 and verified[0].quote_verified_in_source
