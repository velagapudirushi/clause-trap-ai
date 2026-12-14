# ClauseTrap AI

ClauseTrap AI reviews English terms of service one clause at a time. It combines a DistilBERT classifier fine-tuned with Hugging Face PEFT and a TF-IDF classifier to flag eight kinds of potentially unfair terms. Each flag links to a verbatim source quotation and includes a category, severity, model score, plain-English explanation, and suggested negotiation question.

Consumer contracts can place terms about termination, liability, and disputes far apart in the same document. ClauseTrap AI helps a reviewer find and verify those passages, prioritize follow-up, and see the surrounding text. The project also demonstrates how to fine-tune a compact encoder, measure it against a strong lexical baseline, and deploy both models in a CPU application.

**Held-out LexGLUE test results** · 0.808 binary F1 · 0.756 micro F1 · 0.774 macro F1

## Streamlit review

- Paste a contract, upload a UTF-8 text or Markdown file, or choose a built-in example.
- See clauses analyzed, unique flagged clauses, detected categories, and verified label-and-quote pairs.
- Read highlighted source text alongside findings. A single clause can trigger multiple categories, with a separate prediction score and explanation for each.
- Use the suggested questions as prompts for review. Category severity comes from the project taxonomy and applies to the finding.

The existing [Streamlit Community Cloud URL](https://clause-trap-ai-td9znlf8ys5djnxeaxokp4.streamlit.app/) requires sign-in. The local quickstart below runs the migration directly.

## Architecture

### Training

```mermaid
flowchart LR
    A["LexGLUE train, validation, test"] --> B["Pandera validation and eight binary labels"]
    B --> T["Training split"]
    T --> N["DistilBERT + Hugging Face PEFT LoRA"]
    N --> S["Trainer pass 1: weighted BCE"]
    S --> H["Score train clauses and upweight hard examples"]
    H --> U["Trainer pass 2: weighted BCE"]
    T --> L["TF-IDF + one-vs-rest logistic regression"]
    U --> F["Fuse validation and test probabilities"]
    L --> F
    B --> V["Validation and test splits"]
    V --> F
    F --> C["Optimize eight decision thresholds on validation"]
    F --> E["Score fixed predictions on held-out test"]
    C --> E
    E --> O["Save adapter, tokenizer, lexical model, thresholds and metrics"]
```

### Inference

```mermaid
flowchart LR
    A["Pasted text, upload or example"] --> B["Segment text and retain character offsets"]
    B --> C["DistilBERT + trained PEFT adapter"]
    B --> D["TF-IDF + fitted logistic heads"]
    C --> E["35% transformer + 65% lexical"]
    D --> E
    E --> F["Apply one threshold per label"]
    F --> G["Verify quote against exact source slice"]
    G --> H["Streamlit findings and inline highlights"]
```

| Layer | Technologies |
| --- | --- |
| Transformer training and serving | PyTorch, Hugging Face Transformers, PEFT, Accelerate, safetensors |
| Lexical classification and evaluation | scikit-learn, NumPy, joblib |
| Datasets and validation | pandas, PyArrow Parquet, Pandera, Pydantic, PyYAML |
| Application and verification | Streamlit, pytest, GitHub Actions |
| Reporting | Matplotlib and Mermaid |

## Data and label taxonomy

The LexGLUE `unfair_tos` task contains clause-level annotations drawn from 50 online terms-of-service agreements in the CLAUDETTE corpus. The repository preserves the processed official splits as Parquet. Labels are stored as eight binary columns. A clause may have several positive labels or an empty label set, so the model uses independent sigmoid scores for each category. [LexGLUE paper](https://aclanthology.org/2022.acl-long.297/) · [Dataset card and label IDs](https://huggingface.co/datasets/coastalcph/lex_glue) · [CLAUDETTE paper](https://arxiv.org/abs/1805.01217)

| Split | Clauses | At least one label | No annotated label | Positive share |
| --- | ---: | ---: | ---: | ---: |
| Train | 5,532 | 630 | 4,902 | 11.4% |
| Validation | 2,275 | 230 | 2,045 | 10.1% |
| Test | 1,607 | 172 | 1,435 | 10.7% |
| **Total** | **9,414** | **1,032** | **8,382** | **11.0%** |

| ID | Legal risk category | Taxonomy severity | Train | Validation | Test |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Limitation of liability | 8 | 191 | 67 | 38 |
| 1 | Unilateral termination | 8 | 139 | 59 | 38 |
| 2 | Unilateral change of terms | 7 | 122 | 28 | 38 |
| 3 | Content removal | 6 | 73 | 32 | 13 |
| 4 | Acceptance by use | 6 | 76 | 18 | 23 |
| 5 | Choice of law | 7 | 39 | 18 | 13 |
| 6 | Court jurisdiction | 8 | 34 | 18 | 16 |
| 7 | Arbitration | 10 | 28 | 9 | 7 |

Category counts can exceed the number of clauses with a positive label because the annotations can overlap. In the training split the most frequent category has 191 examples and the rarest has 28. Positive class weights, hard-example reweighting and category-specific thresholds address different parts of that imbalance.

## Model and training

### DistilBERT and PEFT

DistilBERT is a six-layer, distilled BERT encoder. Its size makes contextual clause classification practical on CPU, and the adapter keeps repository artifacts small. The training run updated **891,656 of 67,851,280 parameters (1.314%)**, including the attached classification layers. The pretrained encoder is pinned to a specific Hugging Face revision. [DistilBERT paper](https://arxiv.org/abs/1910.01108) · [Backbone revision](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be)

For a frozen projection $W_0$, LoRA learns $A$ and $B$ with inner dimension $r$, giving the effective weight

$$
W = W_0 + \frac{\alpha}{r}BA,
\quad A \in \mathbb{R}^{r \times d_{\mathrm{in}}},\quad B \in \mathbb{R}^{d_{\mathrm{out}} \times r}.
$$

PEFT inserts the low-rank update and saves the trained adapter along with the task head. The active inference path loads those weights with `PeftModel.from_pretrained`. [LoRA paper](https://arxiv.org/abs/2106.09685)

| Setting | Value |
| --- | --- |
| Rank, alpha, adapter dropout | 8, 16, 0.05 |
| Attention projections | `q_lin`, `k_lin`, `v_lin`, `out_lin` |
| Trainable task layers | `pre_classifier`, `classifier` |
| Sequence length | 256 tokens |
| Batch size and seed | 16 and 42 |
| Initial / reweighted pass | 3 epochs at $2 \times 10^{-4}$ / 2 epochs at $5 \times 10^{-5}$ |

### Weighted loss and hard examples

Hugging Face `Trainer` manages the optimizer, learning-rate schedule, and training steps. `WeightedTrainer.compute_loss` uses `BCEWithLogitsLoss` with positive weight $\operatorname{clip}(N_{\mathrm{negative}} / \max(N_{\mathrm{positive}},1),1.5,12)$ per label. All eight ratios reach the cap of 12 on the saved training split. The loss averages the eight terms per clause, applies the clause weight, then averages across the batch.

After the initial pass, the model scores the training clauses. A clause receives weight **2.5** in the second pass when its largest absolute error $\max_c |p_c-y_c|$ exceeds **0.45**. All other clauses retain weight **1.0**. The saved run upweighted **726** of the **5,532** training clauses.

### Lexical model, fusion and thresholds

The lexical branch uses sublinear TF-IDF on word unigrams through trigrams, a minimum document frequency of two, and a cap of 12,000 features. A one-vs-rest logistic regression uses balanced class weights and `C=4.0`. It provides a standalone baseline and the lexical scores used by the ensemble.

For each category, the final probability score is $0.35p_{\mathrm{PEFT}} + 0.65p_{\mathrm{TF\text{-}IDF}}$. The fusion weight is fixed in code. The evaluator searches thresholds from 0.22 through 0.72 in increments of 0.02, maximizing validation F1 for each label and preferring values closer to 0.5 on ties. The selected thresholds are applied to the test scores and saved in deployment metadata.

### Source quotation verification

The segmenter records each clause as a half-open span `[start_char, end_char)` in the exact input string. The auditor creates candidate findings above their label thresholds. It emits a finding only when the offsets are in bounds and `source_text[start_char:end_char] == exact_quote`. This verifies where the evidence came from. Classification accuracy depends on the model and context, and a correct quotation can still receive a wrong label.

## Held-out evaluation

The test split contains **1,607 clauses**. Each row uses thresholds selected on validation. Binary metrics reduce the eight labels to “any positive label” for each clause. Micro F1 pools all clause-label pairs, while macro F1 averages the eight category F1 scores. Values below are rounded from [the saved run](artifacts/peft_bundle/metrics.json).

| Model | Binary precision | Binary recall | Binary F1 | Micro F1 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 0.8103 | 0.8198 | 0.8150 | 0.7355 | 0.7545 |
| DistilBERT PEFT, initial | 0.6622 | 0.8547 | 0.7462 | 0.6787 | 0.6986 |
| DistilBERT PEFT, reweighted | 0.7085 | 0.8198 | 0.7601 | 0.7056 | 0.7139 |
| **Final ensemble** | 0.8204 | 0.7965 | 0.8083 | 0.7559 | 0.7744 |

The ensemble improves micro F1 by **2.04 percentage points** and macro F1 by **1.99 points** over the lexical baseline. Binary precision rises by **1.00 point**, while binary recall falls by **2.33 points** and binary F1 falls by **0.68 points**.

![Held-out aggregate and per-category F1 for the PEFT pipeline and lexical baseline](assets/peft_evaluation.png)

### Final ensemble by category

| Category | Test support | Threshold | Precision | Recall | F1 | Lexical F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Limitation of Liability | 38 | 0.52 | 0.6596 | 0.8158 | 0.7294 | 0.7733 |
| Unilateral Termination | 38 | 0.54 | 0.6667 | 0.8421 | 0.7442 | 0.6889 |
| Unilateral Change of Terms | 38 | 0.72 | 0.8125 | 0.6842 | 0.7429 | 0.7123 |
| Content Removal | 13 | 0.68 | 0.6111 | 0.8462 | 0.7097 | 0.6316 |
| Acceptance by Use | 23 | 0.68 | 0.9375 | 0.6522 | 0.7692 | 0.7660 |
| Choice of Law | 13 | 0.50 | 0.8000 | 0.9231 | 0.8571 | 0.8571 |
| Court Jurisdiction | 16 | 0.60 | 0.9167 | 0.6875 | 0.7857 | 0.7500 |
| Arbitration | 7 | 0.64 | 0.8571 | 0.8571 | 0.8571 | 0.8571 |

The [historical benchmark](docs/legacy-clip-readme.md) describes the earlier implementation.

## Repository layout

```text
.
├── app/streamlit_app.py           Streamlit entry point
├── artifacts/peft_bundle/
│   ├── adapter/                   Trained adapter, classification head and tokenizer
│   ├── lexical.joblib             Fitted vectorizer and logistic heads
│   ├── metadata.json              Fusion settings and class thresholds
│   └── metrics.json               Held-out results and training logs
├── assets/peft_evaluation.png     Evaluation figure
├── configs/trap_taxonomy.yaml     Category descriptions, severity, questions and examples
├── data/processed/                Original LexGLUE splits as Parquet
├── docs/                         Historical benchmark archive
├── scripts/                      Dataset refresh, training and evaluation plots
├── src/clause_trap/               Model, trainer, evaluator, auditor and validators
├── tests/                         Unit, model and Streamlit tests
└── .github/workflows/ci.yml       Linux CI
```

## Install and run

Use Python **3.11 or 3.12**. The deployment requirements select a CPU PyTorch wheel on Linux x86-64 and the native PyTorch wheel on Apple Silicon. The pinned NumPy and SciPy Apple Silicon wheels require macOS 14 or later.

```bash
git clone https://github.com/velagapudirushi/clause-trap-ai.git
cd clause-trap-ai
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Open the local URL reported by Streamlit and select an example contract. The app loads the committed bundle and caches the model for reuse. The first run on a machine without the pinned DistilBERT backbone cached needs internet access to download it from Hugging Face. Only trusted repository code and artifacts load at startup. Uploaded files are treated as contract text.

For Community Cloud, use branch `main`, entry point `app/streamlit_app.py`, and Python 3.12 in Advanced settings. Streamlit installs the root `requirements.txt` and starts inference. Model training runs only when the training script is invoked. [Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

### Train or refresh the benchmark

Training is optional. The command below uses the committed Parquet splits and writes a new bundle to a separate directory. To re-download the official splits, first run `python scripts/download_dataset_only.py`.

```bash
python scripts/train_peft.py --output-dir artifacts/experiments/peft-run
```

The output directory must be new. The published run used the full training split and the default epoch and batch settings. A repeat run uses the same seed and split policy, with possible numerical differences across hardware. Compare the new `metrics.json` against the committed run before replacing a deployment bundle.

### Test and regenerate the chart

```bash
python -m pip install -e '.[dev]'
python -m compileall -q app src scripts tests
python -m pytest -v
python scripts/plot_evaluation.py
```

The suite covers exact offsets, quote rejection, escaped HTML highlighting, multi-label inference and probability fusion, Pandera validation, a PEFT reload with weighted loss, and Streamlit rendering with the deployed bundle. The real-bundle test loads the same pinned backbone as the app. Run with `HF_HUB_OFFLINE=1` once that backbone is cached to verify without network access.

## Limitations and next steps

- The benchmark covers English consumer terms of service. Performance on enterprise, employment, multilingual, or jurisdiction-specific contracts needs separate evaluation.
- The segmenter uses punctuation and line structure. Abbreviations and numbered sections can produce imperfect clause boundaries, and DistilBERT truncates inputs at 256 tokens. Document cross-references require human review.
- Some categories have few positive test examples. The arbitration test set has seven, so one changed prediction can meaningfully change its reported F1.
- Severity and suggested questions come from category templates. Scores rank model predictions, and legal consequences depend on the agreement and applicable law. Review the full agreement even when the app reports zero flags.
- Future work includes document-aware segmentation, evaluation on independent contracts, confidence calibration, and precision-recall reporting with uncertainty for rare labels.

## Author

Rushi Velagapudi · [GitHub profile](https://github.com/velagapudirushi)
