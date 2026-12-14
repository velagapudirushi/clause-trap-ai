import numpy as np
import pytest
from clause_trap.auditor import ContractTrapAuditor


def make_auditor():
    auditor = ContractTrapAuditor.__new__(ContractTrapAuditor)
    auditor.thresholds = np.full(8, .5)
    auditor.cfg = {"trap_categories": {i: {"code": str(i), "name": f"Category {i}",
        "severity": 8, "badge_color": "#f00", "plain_english": "Review this clause",
        "pushback_question": "Could we change this?"} for i in range(8)}}
    return auditor


def test_auditor_multilabel_and_no_grade():
    auditor = make_auditor()
    auditor.predict_clause_probabilities = lambda texts: np.array([[.9, .8, 0, 0, 0, 0, 0, 0], [0]*8])
    text = "We may terminate accounts. Users retain rights."
    result = auditor.audit_contract(text)
    assert result.total_clauses_scanned == 2
    assert result.flagged_clause_count == 1
    assert result.total_trap_hits == 2
    assert result.verified_quote_rate_pct == 100
    assert "safety_grade" not in result.model_dump()
    assert "risk_score_0_to_100" not in result.model_dump()
    assert auditor.render_highlighted_document_html(text, result).count("<mark") == 1


def test_live_ensemble_calls_semantic_branch(monkeypatch):
    auditor = make_auditor()
    auditor.model = object()
    auditor.tokenizer = object()
    auditor.max_length = 256
    auditor.weight = .35
    class Vec:
        def transform(self, texts): return texts
    class Clf:
        def predict_proba(self, texts): return np.full((len(texts), 8), .2)
    auditor.vec, auditor.clf = Vec(), Clf()
    monkeypatch.setattr("clause_trap.auditor.predict_probabilities", lambda *args: np.full((1, 8), .8))
    assert np.allclose(auditor.predict_clause_probabilities(["example"]), .35*.8 + .65*.2)


def test_missing_bundle_raises_instead_of_loading_legacy_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="metadata.json"):
        ContractTrapAuditor(tmp_path)


def test_html_escapes_user_text():
    auditor = make_auditor()
    auditor.predict_clause_probabilities = lambda texts: np.zeros((len(texts),8))
    text = "<script>alert(1)</script>"
    assert "<script>" not in auditor.render_highlighted_document_html(text, auditor.audit_contract(text))
