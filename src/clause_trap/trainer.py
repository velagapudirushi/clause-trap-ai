"""Hugging Face Trainer: weighted BCE, hard-example reweighting and ensemble."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from transformers import Trainer, TrainingArguments, default_data_collator, set_seed

from clause_trap.config import ARTIFACTS_DIR
from clause_trap.model import (MODEL_ID, MAX_LENGTH, LORA_WEIGHT, NUM_CLASSES, build_model,
                               predict_probabilities, fuse_probabilities)
from clause_trap.evaluator import tune_thresholds, evaluate
from clause_trap.schemas import validate_clause_df

LABEL_COLS = [f"label_{i}" for i in range(NUM_CLASSES)]


class ClauseDataset(Dataset):
    def __init__(self, tokenizer, texts, labels, weights=None):
        self.inputs = tokenizer(texts, truncation=True, padding="max_length", max_length=MAX_LENGTH,
                                return_tensors="pt")
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.weights = torch.ones(len(labels)) if weights is None else torch.as_tensor(weights, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {**{k: v[idx] for k, v in self.inputs.items()},
                "labels": self.labels[idx], "sample_weight": self.weights[idx]}


class WeightedTrainer(Trainer):
    """Use the standard HF training loop, customizing only the loss."""
    def __init__(self, *args, pos_weight, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32)
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        weights = inputs.pop("sample_weight", None)
        outputs = model(**inputs)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight.to(outputs.logits.device), reduction="none")
        loss = loss_fn(outputs.logits.float(), labels.float()).mean(dim=1)
        if weights is not None:
            loss = loss * weights.to(loss.device)
        loss = loss.mean()
        return (loss, outputs) if return_outputs else loss


def hard_example_weights(probs, labels, cutoff=0.45):
    error = np.abs(probs - labels).max(axis=1)
    return np.where(error > cutoff, 2.5, 1.0).astype(np.float32)


def train_and_evaluate_lora_pipeline(splits, max_train_samples=None, epochs_sft=3,
                                     epochs_aligned=2, batch_size=16, output_dir=None):
    """Train on train only; tune on validation only; report test once per fixed pipeline."""
    set_seed(42)
    train, val, test = (validate_clause_df(splits[k]) for k in ("train", "val", "test"))
    # Prevent the old synthetic CI fallback from being reported as real LexGLUE.
    if tuple(map(len, (train, val, test))) != (5532, 2275, 1607):
        raise ValueError("Expected original LexGLUE split sizes. Refusing benchmark on fallback/unknown data.")
    if max_train_samples is not None and max_train_samples < len(train):
        if max_train_samples < 16:
            raise ValueError("max_train_samples must be at least 16")
        # Preserve the original split; optional small runs are explicitly reported.
        pos = train[train.is_unfair == 1]
        neg = train[train.is_unfair == 0]
        n_pos = min(len(pos), max_train_samples // 2)
        import pandas as pd
        subset = pd.concat([pos.sample(n=n_pos, random_state=42),
                            neg.sample(n=max_train_samples - n_pos, random_state=42)]).sample(frac=1, random_state=42)
    else:
        subset = train
    texts = lambda frame: frame["text"].tolist()
    labels = lambda frame: frame[LABEL_COLS].to_numpy(dtype=np.float32)
    y_train, y_val, y_test = labels(subset), labels(val), labels(test)
    y_full = labels(train)
    pos = np.maximum(y_train.sum(axis=0), 1)
    pos_weight = np.clip((len(y_train) - pos) / pos, 1.5, 12)
    tokenizer, model = build_model()
    model.print_trainable_parameters()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    output = Path(output_dir or ARTIFACTS_DIR / "peft_bundle")
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a fresh output directory")
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output.parent, prefix="peft-training-") as tmp:
        work = Path(tmp)
        def fit(stage, epochs, lr, weights=None):
            args = TrainingArguments(output_dir=str(work / stage), num_train_epochs=epochs,
                per_device_train_batch_size=batch_size, learning_rate=lr, weight_decay=0.01,
                max_grad_norm=1.0, report_to="none", save_strategy="no", logging_steps=25,
                remove_unused_columns=False, label_names=["labels"], seed=42,
                optim="adamw_torch", dataloader_pin_memory=False)
            trainer = WeightedTrainer(model=model, args=args, pos_weight=pos_weight,
                train_dataset=ClauseDataset(tokenizer, texts(subset), y_train, weights),
                data_collator=default_data_collator)
            trainer.train()
            return trainer.state.log_history

        # Lexical baseline, fitted only on the full original training split.
        vec = TfidfVectorizer(ngram_range=(1, 3), max_features=12000, min_df=2, sublinear_tf=True)
        classifier = OneVsRestClassifier(LogisticRegression(C=4.0, class_weight="balanced", max_iter=600, random_state=42))
        classifier.fit(vec.fit_transform(texts(train)), y_full.astype(int))
        lex_val = classifier.predict_proba(vec.transform(texts(val)))
        lex_test = classifier.predict_proba(vec.transform(texts(test)))
        baseline_thresholds = tune_thresholds(y_val, lex_val)

        history_sft = fit("sft", epochs_sft, 2e-4)
        sft_val = predict_probabilities(model, tokenizer, texts(val))
        sft_test = predict_probabilities(model, tokenizer, texts(test))
        sft_thresholds = tune_thresholds(y_val, sft_val)
        train_probs = predict_probabilities(model, tokenizer, texts(subset))
        weights = hard_example_weights(train_probs, y_train)
        history_aligned = fit("aligned", epochs_aligned, 5e-5, weights)
        semantic_val = predict_probabilities(model, tokenizer, texts(val))
        semantic_test = predict_probabilities(model, tokenizer, texts(test))
        aligned_thresholds = tune_thresholds(y_val, semantic_val)
        fused_val = fuse_probabilities(semantic_val, lex_val)
        fused_test = fuse_probabilities(semantic_test, lex_test)
        thresholds = tune_thresholds(y_val, fused_val)

        metrics = {"dataset": "coastalcph/lex_glue (unfair_tos)", "model_id": MODEL_ID,
                   "train_clauses_total": len(train), "neural_train_clauses": len(subset),
                   "val_clauses_total": len(val), "test_clauses_total": len(test),
                   "trainable_parameters": trainable, "total_parameters": total,
                   "trainable_pct": 100 * trainable / total,
                   "hard_examples": int((weights > 1).sum()),
                   "lexical_baseline": evaluate(y_test, lex_test, baseline_thresholds),
                   "peft_sft": evaluate(y_test, sft_test, sft_thresholds),
                   "peft_aligned": evaluate(y_test, semantic_test, aligned_thresholds),
                   "final_ensemble": evaluate(y_test, fused_test, thresholds),
                   "thresholds": thresholds.tolist(), "lexical_thresholds": baseline_thresholds.tolist(),
                   "fusion_lora_weight": LORA_WEIGHT, "training_history": {"sft": history_sft, "aligned": history_aligned}}
        bundle = work / "bundle"
        bundle.mkdir()
        model.save_pretrained(bundle / "adapter", safe_serialization=True)
        tokenizer.save_pretrained(bundle / "adapter")
        joblib.dump({"vectorizer": vec, "classifier": classifier}, bundle / "lexical.joblib")
        (bundle / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (bundle / "metadata.json").write_text(json.dumps({"version": 1, "model_id": MODEL_ID,
            "max_length": MAX_LENGTH, "fusion_lora_weight": LORA_WEIGHT,
            "thresholds": thresholds.tolist(), "lexical_thresholds": baseline_thresholds.tolist()}, indent=2), encoding="utf-8")
        bundle.rename(output)
    return metrics
