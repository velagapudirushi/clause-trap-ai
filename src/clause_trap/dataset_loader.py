"""Loader and normalizer for the real Hugging Face `coastalcph/lex_glue` (`unfair_tos`) dataset."""

from __future__ import annotations

from io import BytesIO
import logging
from typing import Any

import numpy as np
import pandas as pd
import requests

from clause_trap.config import (
    PROCESSED_DATA_DIR,
    TEST_PARQUET_PATH,
    TRAIN_PARQUET_PATH,
    VAL_PARQUET_PATH,
)
from clause_trap.schemas import validate_clause_df

logger = logging.getLogger(__name__)

HF_PARQUET_URLS = {
    "train": "https://huggingface.co/datasets/coastalcph/lex_glue/resolve/main/unfair_tos/train-00000-of-00001.parquet",
    "val": "https://huggingface.co/datasets/coastalcph/lex_glue/resolve/main/unfair_tos/validation-00000-of-00001.parquet",
    "test": "https://huggingface.co/datasets/coastalcph/lex_glue/resolve/main/unfair_tos/test-00000-of-00001.parquet",
}

NUM_TRAP_CLASSES = 8


def _normalize_raw_split(raw_df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Convert raw `labels` list column (0..7 indices) into binary `label_0..label_7` + `is_unfair`."""
    records: list[dict[str, Any]] = []
    for row in raw_df.itertuples():
        text = str(getattr(row, "text", "")).strip()
        if len(text) < 8:
            continue
        raw_labels = getattr(row, "labels", [])
        if isinstance(raw_labels, np.ndarray):
            lbl_set = {int(x) for x in raw_labels.tolist()}
        elif isinstance(raw_labels, (list, tuple, set)):
            lbl_set = {int(x) for x in raw_labels}
        else:
            lbl_set = set()

        rec: dict[str, Any] = {
            "split": split_name,
            "text": text,
            "is_unfair": int(len(lbl_set) > 0),
        }
        for i in range(NUM_TRAP_CLASSES):
            rec[f"label_{i}"] = int(i in lbl_set)
        records.append(rec)

    out_df = pd.DataFrame(records)
    return validate_clause_df(out_df)


def download_or_load_unfair_tos(force_download: bool = False) -> dict[str, pd.DataFrame]:
    """Load cached `unfair_tos` Parquet splits or download them from Hugging Face."""
    paths = {
        "train": TRAIN_PARQUET_PATH,
        "val": VAL_PARQUET_PATH,
        "test": TEST_PARQUET_PATH,
    }
    if not force_download and all(p.exists() for p in paths.values()):
        return {k: pd.read_parquet(p) for k, p in paths.items()}

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    splits: dict[str, pd.DataFrame] = {}

    try:
        for split_name, url in HF_PARQUET_URLS.items():
            logger.info("Downloading real LexGLUE unfair_tos [%s] from %s", split_name, url)
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            raw_df = pd.read_parquet(BytesIO(resp.content))
            norm_df = _normalize_raw_split(raw_df, split_name)
            norm_df.to_parquet(paths[split_name], index=False)
            splits[split_name] = norm_df
            logger.info(
                "Saved %s split: %d clauses (%d unfair)",
                split_name,
                len(norm_df),
                int(norm_df["is_unfair"].sum()),
            )
        return splits
    except Exception as exc:
        logger.warning(
            "Direct Hugging Face download unavailable (%s); refusing synthetic fallback.",
            exc,
        )
        raise RuntimeError("LexGLUE download failed; refusing synthetic benchmark fallback") from exc
