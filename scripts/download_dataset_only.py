"""Refresh the three official LexGLUE unfair_tos splits."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clause_trap.dataset_loader import download_or_load_unfair_tos


if __name__ == "__main__":
    for split, frame in download_or_load_unfair_tos(force_download=True).items():
        print(f"{split}: {len(frame):,} clauses, {frame['is_unfair'].sum():,} with labels")
