"""Render the README evaluation figure from the committed metrics."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clause_trap.config import PEFT_BUNDLE_PATH, load_taxonomy_config


def main():
    metrics = json.loads((PEFT_BUNDLE_PATH / "metrics.json").read_text(encoding="utf-8"))
    stages = {
        "TF-IDF baseline": "lexical_baseline",
        "PEFT initial": "peft_sft",
        "PEFT reweighted": "peft_aligned",
        "Final ensemble": "final_ensemble",
    }
    colors = ["#77879a", "#bfc9d5", "#8781b8", "#087a75"]
    fig, (overall, categories) = plt.subplots(
        1, 2, figsize=(13, 5.4), layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.3]},
    )
    x = np.arange(3)
    width = 0.19
    for index, (label, key) in enumerate(stages.items()):
        scores = metrics[key]
        values = [scores["binary"]["f1"], scores["micro_f1"], scores["macro_f1"]]
        overall.bar(x + (index - 1.5) * width, values, width, label=label, color=colors[index])
    overall.set_xticks(x, ["Binary F1", "Micro F1", "Macro F1"])
    overall.set(ylim=(0, 1), title="Aggregate performance")
    overall.legend(loc="lower center", bbox_to_anchor=(0.5, -0.20), ncols=2, fontsize=9)

    taxonomy = load_taxonomy_config()["trap_categories"]
    baseline = metrics["lexical_baseline"]["per_category"]
    final = metrics["final_ensemble"]["per_category"]
    y = np.arange(len(final))
    names = [f"{taxonomy[score['label_id']]['name']} ({score['support']})" for score in final]
    categories.barh(y - 0.18, [s["f1"] for s in baseline], 0.34,
                    label="TF-IDF baseline", color=colors[0])
    categories.barh(y + 0.18, [s["f1"] for s in final], 0.34,
                    label="Final ensemble", color=colors[-1])
    categories.set_yticks(y, names)
    categories.invert_yaxis()
    categories.set(xlim=(0, 1), xlabel="F1", title="Category performance (test support)")
    categories.legend(loc="lower left", bbox_to_anchor=(0, -0.20), ncols=2, fontsize=9)

    for ax, axis in ((overall, "y"), (categories, "x")):
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#e1e6ea", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"LexGLUE unfair_tos held-out test · {metrics['test_clauses_total']:,} clauses",
                 fontsize=15, weight="bold")
    output = ROOT / "assets" / "peft_evaluation.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
