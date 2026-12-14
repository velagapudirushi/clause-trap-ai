"""PEFT sequence classifier and shared semantic/lexical inference helpers."""
from __future__ import annotations

import numpy as np

MODEL_ID = "distilbert-base-uncased"
NUM_CLASSES = 8
MAX_LENGTH = 256
LORA_WEIGHT = 0.35


def build_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from peft import LoraConfig, TaskType, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=NUM_CLASSES, problem_type="multi_label_classification"
    )
    config = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_lin", "k_lin", "v_lin", "out_lin"],
        modules_to_save=["pre_classifier", "classifier"], bias="none",
    )
    return tokenizer, get_peft_model(base, config)


def load_model(adapter_dir, model_id=MODEL_ID):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    base = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=NUM_CLASSES, problem_type="multi_label_classification"
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    return tokenizer, model.eval()


def predict_probabilities(model, tokenizer, texts, max_length=MAX_LENGTH, batch_size=32):
    import torch

    if not texts:
        return np.empty((0, NUM_CLASSES), dtype=np.float32)
    model.eval()
    device = next(model.parameters()).device
    batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(texts[start:start + batch_size], padding=True,
                               truncation=True, max_length=max_length, return_tensors="pt")
            logits = model(**{key: val.to(device) for key, val in inputs.items()}).logits
            batches.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(batches, axis=0)


def fuse_probabilities(semantic, lexical, weight=LORA_WEIGHT):
    semantic, lexical = np.asarray(semantic), np.asarray(lexical)
    if semantic.shape != lexical.shape or not 0 <= weight <= 1:
        raise ValueError("Probability shapes or fusion weight are invalid")
    return weight * semantic + (1 - weight) * lexical
