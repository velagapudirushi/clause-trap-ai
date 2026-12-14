"""Train the new PEFT bundle; historical chart assets remain historical."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clause_trap.dataset_loader import download_or_load_unfair_tos
from clause_trap.trainer import train_and_evaluate_lora_pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "peft_bundle")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs-sft", type=int, default=3)
    parser.add_argument("--epochs-aligned", type=int, default=2)
    args = parser.parse_args()
    report = train_and_evaluate_lora_pipeline(download_or_load_unfair_tos(),
        max_train_samples=args.max_train_samples, epochs_sft=args.epochs_sft,
        epochs_aligned=args.epochs_aligned, batch_size=args.batch_size, output_dir=args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
