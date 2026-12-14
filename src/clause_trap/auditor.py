"""Load the PEFT ensemble for inference; explicitly identify legacy demo mode."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
from clause_trap.config import ARTIFACTS_DIR, LORA_CHECKPOINT_PATH, load_taxonomy_config
from clause_trap.model import NUM_CLASSES, load_model, predict_probabilities, fuse_probabilities
from clause_trap.schemas import ContractAuditResult, DetectedTrapFlag
from clause_trap.segmenter import segment_contract_into_clauses
from clause_trap.quote_verifier import filter_verified_flags


class ContractTrapAuditor:
    def __init__(self, checkpoint_path: Path | None = None):
        self.cfg = load_taxonomy_config()
        path = Path(checkpoint_path or ARTIFACTS_DIR / "peft_bundle")
        self.metrics = None
        self.model = None
        if path.is_dir():
            import joblib
            metadata = json.loads((path / "metadata.json").read_text())
            if metadata.get("version") != 1:
                raise ValueError("Unsupported PEFT bundle version")
            lexical = joblib.load(path / "lexical.joblib")  # trusted locally trained artifact only
            self.vec, self.clf = lexical["vectorizer"], lexical["classifier"]
            self.tokenizer, self.model = load_model(path / "adapter", metadata["model_id"])
            self.thresholds = np.asarray(metadata["thresholds"], dtype=np.float32)
            self.max_length = int(metadata["max_length"])
            self.weight = float(metadata["fusion_lora_weight"])
            self.metrics = json.loads((path / "metrics.json").read_text())
            self.mode = "DistilBERT PEFT + TF-IDF ensemble"
        else:
            import torch
            legacy_path = path if path.is_file() else LORA_CHECKPOINT_PATH
            if not legacy_path.exists():
                raise FileNotFoundError("Train the PEFT bundle before running the app")
            # Historical committed artifact is trusted; never load user-uploaded checkpoints.
            legacy = torch.load(legacy_path, map_location="cpu", weights_only=False)
            self.vec, self.clf = legacy["tfidf_vectorizer"], legacy["aligned_ovr_classifier"]
            self.thresholds = np.full(NUM_CLASSES, 0.5, dtype=np.float32)
            self.mode = "Legacy lexical demo (uncalibrated thresholds; PEFT not trained)"
        if self.thresholds.shape != (NUM_CLASSES,) or not np.isfinite(self.thresholds).all() or not ((0 <= self.thresholds) & (self.thresholds <= 1)).all():
            raise ValueError("Invalid model thresholds")

    def predict_clause_probabilities(self, texts):
        if not texts:
            return np.empty((0, NUM_CLASSES), dtype=np.float32)
        lexical = np.asarray(self.clf.predict_proba(self.vec.transform(texts)))
        if self.model is None:
            return lexical
        semantic = predict_probabilities(self.model, self.tokenizer, texts, self.max_length)
        return fuse_probabilities(semantic, lexical, self.weight)

    def audit_contract(self, contract_text):
        clauses = segment_contract_into_clauses(contract_text)
        probs = self.predict_clause_probabilities([c.text for c in clauses])
        candidates = []
        for idx, clause in enumerate(clauses):
            for label in range(NUM_CLASSES):
                prob = float(probs[idx, label])
                if prob < self.thresholds[label]:
                    continue
                cat = self.cfg["trap_categories"][label]
                candidates.append(DetectedTrapFlag(clause_index=clause.clause_index, label_id=label,
                    trap_code=cat["code"], trap_name=cat["name"], severity=cat["severity"],
                    badge_color=cat["badge_color"], confidence=prob, exact_quote=clause.text,
                    start_char=clause.start_char, end_char=clause.end_char,
                    plain_english_warning=cat["plain_english"], pushback_question=cat["pushback_question"]))
        verified = filter_verified_flags(contract_text, candidates)
        verified.sort(key=lambda f: (f.severity, f.confidence), reverse=True)
        return ContractAuditResult(total_clauses_scanned=len(clauses),
            flagged_clause_count=len({f.clause_index for f in verified}), total_trap_hits=len(verified),
            candidate_flag_count=len(candidates),
            verified_quote_rate_pct=100 * len(verified) / len(candidates) if candidates else 100.0,
            flags=verified)

    @staticmethod
    def render_highlighted_document_html(contract_text, audit):
        spans = {}
        for flag in audit.flags:
            if flag.quote_verified_in_source and contract_text[flag.start_char:flag.end_char] == flag.exact_quote:
                spans.setdefault((flag.start_char, flag.end_char), []).append(flag)
        pieces, cursor = [], 0
        for (start, end), flags in sorted(spans.items()):
            if not cursor <= start < end <= len(contract_text):
                continue
            pieces.append(html.escape(contract_text[cursor:start]))
            title = html.escape(" / ".join(dict.fromkeys(f.trap_name for f in flags)), quote=True)
            bg = "#ffdddd" if max(f.severity for f in flags) >= 8 else "#ffebc9"
            pieces.append(f'<mark title="{title}" style="background:{bg};color:#222;">{html.escape(contract_text[start:end])}</mark>')
            cursor = end
        pieces.append(html.escape(contract_text[cursor:]))
        return '<div style="white-space:pre-wrap;line-height:1.8">' + "".join(pieces) + '</div>'
