"""Validation-only decision threshold tuning and held-out metrics."""
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def tune_thresholds(y_val, probs):
    thresholds = []
    for c in range(y_val.shape[1]):
        if not y_val[:, c].any():
            thresholds.append(0.5)
            continue
        candidates = np.linspace(0.22, 0.72, 26)
        best = max(candidates, key=lambda t: (f1_score(y_val[:, c], probs[:, c] >= t,
                                                       zero_division=0), -abs(t - 0.5)))
        thresholds.append(round(float(best), 3))
    return np.asarray(thresholds, dtype=np.float32)


def evaluate(y_true, probs, thresholds):
    pred = (probs >= thresholds).astype(int)
    true_binary, pred_binary = y_true.any(axis=1), pred.any(axis=1)
    def scores(y, p):
        return {"precision": float(precision_score(y, p, zero_division=0)),
                "recall": float(recall_score(y, p, zero_division=0)),
                "f1": float(f1_score(y, p, zero_division=0))}
    return {"binary": scores(true_binary, pred_binary),
            "micro_f1": float(f1_score(y_true, pred, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
            "per_category": [{"label_id": c, "support": int(y_true[:, c].sum()),
                              **scores(y_true[:, c], pred[:, c])}
                             for c in range(y_true.shape[1])]}
