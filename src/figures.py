"""Make the project figures from a completed evaluation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    root = parser.parse_args().results
    metrics = json.loads((root / "metrics.json").read_text())
    modes = [("original", "Original training", "#26557d"), ("augmented", "Noise training", "#008162")]
    conditions = ["original", "20", "10", "0"]
    x = np.arange(len(conditions))

    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    for j, (name, title, color) in enumerate(modes):
        scores = [metrics[name]["test"][c]["macro_f1"] for c in conditions]
        bars = ax.bar(x + (j - 0.5) * 0.32, scores, 0.32, color=color, label=title)
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(xticks=x, xticklabels=["Original", "20 dB", "10 dB", "0 dB"],
           xlabel="Noise added to the same held-out recordings", ylabel="Macro F1", ylim=(0, 1.04))
    ax.legend(loc="upper right")
    fig.savefig(root / "test_macro_f1.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5), layout="constrained")
    birds = [row["name"] for row in metrics["dataset"]["species"]]
    y = np.arange(len(birds))
    for j, (name, title, color) in enumerate(modes):
        classes = metrics[name]["test"]["10"]["per_species"]
        ax.barh(y + (j - 0.5) * 0.33, [row["f1"] for row in classes],
                0.33, color=color, label=title)
    ax.set(yticks=y, yticklabels=birds, xlim=(0, 1), xlabel="F1 at 10 dB")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    fig.savefig(root / "species_f1_10db.png", dpi=180)
    plt.close(fig)

    if not all((root / f"{name}_history.json").is_file() for name, _, _ in modes):
        print("Skipping validation curves. Train both models to generate the histories.")
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    for name, title, color in modes:
        history = json.loads((root / f"{name}_history.json").read_text())
        ax.plot([row["epoch"] for row in history], [row["val_macro_f1"] for row in history],
                color=color, label=title)
    ax.set(xlabel="Epoch", ylabel="Validation macro F1", ylim=(0, 1))
    ax.legend(loc="lower right")
    fig.savefig(root / "validation_curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
