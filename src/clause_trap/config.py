"""Canonical repository paths and YAML configuration loader."""
from pathlib import Path
from typing import Any
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "trap_taxonomy.yaml"
PROCESSED_DATA_DIR = REPO_ROOT / "data" / "processed"
TRAIN_PARQUET_PATH = PROCESSED_DATA_DIR / "unfair_tos_train.parquet"
VAL_PARQUET_PATH = PROCESSED_DATA_DIR / "unfair_tos_val.parquet"
TEST_PARQUET_PATH = PROCESSED_DATA_DIR / "unfair_tos_test.parquet"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
LORA_CHECKPOINT_PATH = ARTIFACTS_DIR / "lora_clause_trap_bundle.pt"  # historical
EVAL_METRICS_PATH = ARTIFACTS_DIR / "eval_metrics.json"  # historical
PEFT_BUNDLE_PATH = ARTIFACTS_DIR / "peft_bundle"
ASSETS_DIR = REPO_ROOT / "assets"


def load_taxonomy_config(path: Path | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)
