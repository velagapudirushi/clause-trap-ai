"""Streamlit interface for clause-level contract review."""
import hashlib
import logging
import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clause_trap.auditor import ContractTrapAuditor
from clause_trap.config import load_taxonomy_config


@st.cache_resource
def load_auditor():
    import torch

    # Keep CPU inference within a small thread budget on shared hosts.
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    return ContractTrapAuditor()


def main():
    st.set_page_config(page_title="ClauseTrap AI | Contract Review", layout="wide")
    st.title("ClauseTrap AI")
    st.caption("Identify potentially unfair clauses and inspect the original evidence. Not legal advice.")
    try:
        auditor = load_auditor()
    except Exception:
        logging.exception("Could not load the ClauseTrap model bundle")
        st.error("Could not load the model. Check the deployment logs for details.")
        st.stop()
    st.sidebar.write("DistilBERT PEFT + TF-IDF ensemble")
    with st.sidebar.expander("Held-out model evaluation"):
        metrics = auditor.metrics["final_ensemble"]
        st.write(f"Binary F1 · {metrics['binary']['f1']:.3f}")
        st.write(f"Macro F1 · {metrics['macro_f1']:.3f}")
        st.write(f"Micro F1 · {metrics['micro_f1']:.3f}")
    samples = load_taxonomy_config()["sample_contracts"]
    preset = st.selectbox("Example contract", ["Paste your own", *samples])
    upload = st.file_uploader("Or upload a text contract", type=["txt", "md"])
    default = upload.getvalue().decode("utf-8", errors="replace") if upload else samples.get(preset, "")
    input_key = hashlib.sha256(default.encode()).hexdigest()[:16]
    text = st.text_area("Contract text", value=default, height=220, key=f"contract_{input_key}")
    if not st.button("Analyze contract", type="primary"):
        return
    if not text.strip():
        st.info("Paste or upload a contract to analyze.")
        return
    audit = auditor.audit_contract(text)
    a, b, c, d = st.columns(4)
    a.metric("Clauses analyzed", audit.total_clauses_scanned)
    b.metric("Flagged clauses", audit.flagged_clause_count)
    c.metric("Risk categories", len({f.label_id for f in audit.flags}))
    d.metric("Verified quotes", f"{len(audit.flags)}/{audit.candidate_flag_count}")
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Original contract")
        st.markdown(auditor.render_highlighted_document_html(text, audit), unsafe_allow_html=True)
    with right:
        st.subheader("Potential issues")
        if not audit.flags:
            st.info("No flags passed the category thresholds and source checks. Review the full agreement for other risks.")
        for flag in audit.flags:
            with st.container(border=True):
                st.write(f"**{flag.trap_name}** · Taxonomy severity {flag.severity}/10")
                st.caption(f"Model score: {flag.confidence:.1%} · Verified source characters {flag.start_char}–{flag.end_char}")
                st.text(flag.exact_quote)
                st.write(flag.plain_english_warning)
                st.write(f"**Suggested question** · {flag.pushback_question}")
    st.caption("Model scores reflect the strength of a category prediction. Legal enforceability depends on the agreement and applicable law.")


if __name__ == "__main__":
    main()
