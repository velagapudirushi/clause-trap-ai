# ClauseTrap AI — PEFT contract clause analysis

ClauseTrap AI detects eight categories of potentially unfair terms in contracts. It highlights exact source spans, provides taxonomy-based severity, explains the category and suggests a negotiation question. It does **not** assign an overall contract grade or legal safety score, and it is not legal advice.

## Architecture

- Dataset: [LexGLUE unfair_tos](https://huggingface.co/datasets/coastalcph/lex_glue), original train/validation/test splits (5,532 / 2,275 / 1,607 clauses). Each clause has eight multi-hot labels.
- Semantic model: `distilbert-base-uncased`, 8 independent sigmoid outputs, PEFT LoRA rank 8, alpha 16, dropout 0.05, attention projections, saved classification head.
- Training: Hugging Face Trainer, class-weighted BCE, then a second stage weighting high-error training examples by 2.5. No manual optimizer loop or custom LoRA layers in the active pipeline.
- Lexical model: word 1–3 gram TF-IDF and one-vs-rest balanced logistic regression, trained on the original training split.
- Ensemble: 35% semantic and 65% lexical probabilities; validation-only per-class F1 threshold selection. These weights are initial engineering choices, not proven optimal.
- Live inference: load the same trained ensemble, segment text, classify clauses, verify exact offsets, and highlight source text. No keyword probability boosting in the new pipeline.
- Quote verification guarantees that accepted quote text matches its stated offsets, not that the risk classification is accurate. Short clauses are retained; segmentation and 256-token truncation remain limitations.

## Setup and training

```bash
pip install -r requirements.txt
python scripts/train_and_generate_assets.py
pytest -v
streamlit run app/streamlit_app.py
```

The training script uses the original committed Parquet splits and refuses unexpected split sizes. It trains on the full training split by default. A quick experimental run can use `--max-train-samples 720 --epochs-sft 1 --epochs-aligned 1`; use a separate `--output-dir` for experiments. The script requires network access to download the pretrained backbone unless cached, and sufficient CPU/GPU time and storage.

New artifacts are written to `artifacts/peft_bundle/` (adapter/tokenizer, lexical.joblib, metadata.json, metrics.json). To deploy, put the complete trusted bundle at that path and restart Streamlit. Do not load pickle/joblib/torch files from untrusted sources. The app does not train on startup. Until the new bundle exists it explicitly runs the old lexical model as an uncalibrated demo, with a warning. It will not silently fall back if a new bundle exists but fails to load. If the old pickle is incompatible with installed dependencies, train the new model rather than bypassing loading errors.

## Evaluation status

Fresh DistilBERT/PEFT metrics have **not yet been generated**. The committed `artifacts/eval_metrics.json`, old checkpoint and chart images describe the previous CLIP-based experiment, not this model or the demo. Do not quote those results as new model performance. The new trainer records lexical baseline, LoRA SFT, hard-example LoRA and final ensemble binary precision/recall/F1, micro/macro F1 and per-category metrics. Thresholds are selected on validation data only. For final claims, independently validate data provenance and rerun the held-out evaluation.

## Implementation

- `src/clause_trap/model.py`: standard PEFT adapter setup, loading and probability fusion.
- `trainer.py`: Trainer-based fine-tuning, weighted loss, hard examples and artifact generation.
- `evaluator.py`: validation threshold tuning and metrics.
- `auditor.py`: ensemble inference and strict source highlighting.
- `segmenter.py`, `quote_verifier.py`, `schemas.py`: deterministic text processing and output checks.
- `app/streamlit_app.py`: clause-level UI, no contract-wide rating.

The historical from-scratch LoRA module remains for comparison and its old unit tests; it is not used by the active training or inference pipeline.
