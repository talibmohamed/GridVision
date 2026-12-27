"""Plot the saved full-pilot cleaning comparison, using the existing artifact runtime."""

import json
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / ".cache/plotting"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    evidence = root / "results/caption-quality-final/62e1d06b50f79bb4a4dc311b"
    data = json.loads((evidence / "quality-summary.json").read_text())
    labels = ["v5", "Deletion draft", "Visual-focused v6"]
    x = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for offset, key, label, color in [
        (-0.18, "accuracy_mean", "Accuracy", "#3276a8"),
        (0.18, "supported_detail_mean", "Supported detail", "#da8740"),
    ]:
        bars = axes[0].bar(
            x + offset, [r[key] for r in data.values()], 0.35, label=label, color=color
        )
        axes[0].bar_label(bars, fmt="%.2f", padding=2)
    axes[0].set(
        xticks=x,
        xticklabels=labels,
        ylim=(0, 3.2),
        ylabel="Mean agent rubric (0–3)",
        title="Same 100 development images",
    )
    axes[0].legend(loc="upper left", ncols=2)
    for offset, key, label, color in [
        (-0.18, "unsupported_captions", "Unsupported assertion", "#b95b59"),
        (0.18, "detail_zero", "Zero supported detail", "#777777"),
    ]:
        bars = axes[1].bar(
            x + offset, [r[key] for r in data.values()], 0.35, label=label, color=color
        )
        axes[1].bar_label(bars, padding=2)
    axes[1].set(
        xticks=x,
        xticklabels=labels,
        ylim=(0, 120),
        ylabel="Captions / 100",
        title="Quality remains insufficient for full generation",
    )
    axes[1].legend(loc="upper right", fontsize=8)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(evidence / "images" / f"cleaning-comparison.{extension}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
