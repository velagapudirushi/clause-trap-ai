"""Mocked UI smoke test: no downloads or training in tests."""
from pathlib import Path
import numpy as np
from clause_trap.auditor import ContractTrapAuditor


def test_ui_no_contract_grade(monkeypatch):
    import pytest
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from clause_trap.schemas import ContractAuditResult
    class Demo:
        mode = "test"
        model = None
        metrics = None
        def audit_contract(self, text):
            return ContractAuditResult(total_clauses_scanned=1, flagged_clause_count=0,
                total_trap_hits=0, candidate_flag_count=0, verified_quote_rate_pct=100, flags=[])
        def render_highlighted_document_html(self, text, audit): return "<div>Sample</div>"
    monkeypatch.setattr("clause_trap.auditor.ContractTrapAuditor", lambda: Demo())
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app"/"streamlit_app.py"))
    at.run()
    at.text_area[0].set_value("Sample contract text.")
    at.button[0].click().run()
    assert not at.exception
    assert len(at.metric) == 4
    assert all("grade" not in m.label.lower() for m in at.metric)
