"""Exercise Streamlit with both simulated and deployed model predictions."""
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_ui_no_contract_grade(monkeypatch):
    from clause_trap.schemas import ContractAuditResult

    class Demo:
        metrics = {"final_ensemble": {"binary": {"f1": 1}, "macro_f1": 1, "micro_f1": 1}}

        def audit_contract(self, text):
            return ContractAuditResult(total_clauses_scanned=1, flagged_clause_count=0,
                total_trap_hits=0, candidate_flag_count=0, verified_quote_rate_pct=100, flags=[])
        def render_highlighted_document_html(self, text, audit): return "<div>Sample</div>"
    monkeypatch.setattr("clause_trap.auditor.ContractTrapAuditor", lambda: Demo())
    at = AppTest.from_file(str(APP_PATH))
    at.run()
    at.text_area[0].set_value("Sample contract text.")
    at.button[0].click().run()
    assert not at.exception
    assert len(at.metric) == 4
    assert [m.label for m in at.metric] == [
        "Clauses analyzed", "Flagged clauses", "Risk categories", "Verified quotes",
    ]
    assert all("grade" not in option.lower() for option in at.selectbox[0].options)
    assert "Review the full agreement" in at.info[0].value


def test_ui_runs_the_committed_bundle():
    st.cache_resource.clear()
    at = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not at.exception
    assert not at.error
    at.selectbox[0].select("Ride-share and delivery app terms").run()
    at.button[0].click().run()
    assert not at.exception
    assert int(at.metric[1].value) > 0
    assert any("<mark" in block.value for block in at.markdown)
    assert at.text
    assert all(quote.value in at.text_area[0].value for quote in at.text)
