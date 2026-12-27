"""Plot preserved measured evidence; plotting runtime is separate from inference."""

import json
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    # Explicit optional artifact runtime; never imported by the GridVision package.
    sys.path.insert(0, str(root / ".cache/plotting"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    evidence = root / "results/caption-benchmark/62e1d06b50f79bb4a4dc311b"
    quality = json.loads((evidence / "matched-quality.json").read_text())
    performance = json.loads((evidence / "performance.json").read_text())
    names = ["BLIP Base", "Florence Base", "Florence Large", "Large: richer/160"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 12), layout="constrained")
    x = np.arange(4)
    for offset, key, label, color in (
        (-0.18, "mean_accuracy", "Cleaned accuracy", "#3276a8"),
        (0.18, "mean_detail", "Supported visual detail", "#da8740"),
    ):
        bars = axes[0].bar(
            x + offset, [r[key] for r in quality.values()], 0.35, label=label, color=color
        )
        axes[0].bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
    axes[0].set(xticks=x, xticklabels=names, ylim=(0, 3.35), ylabel="Mean rubric score (0–3)")
    axes[0].set_title("A. Agent visual judgments on the same 20 development images")
    axes[0].legend(loc="upper left", ncols=2, fontsize=9)
    labels = [
        "BLIP/96 (b4)",
        "Base detailed/96 (b1)",
        "Large detailed/96 (b4)",
        "Large richer/96 (b4)",
        "Large richer/160 (b4)",
    ]
    x = np.arange(5)
    bars = axes[1].bar(x, [r["images_per_second"] for r in performance], color="#3276a8")
    axes[1].bar_label(bars, fmt="%.2f", padding=3)
    axes[1].set(xticks=x, xticklabels=labels, ylabel="Images / second", ylim=(0, 13))
    axes[1].tick_params(axis="x", labelrotation=15, labelsize=8)
    axes[1].set_title("B. Actual uncached 100-image runs; includes preprocessing/IO")
    for offset, key, label, color in (
        (-0.18, "peak_allocated_mib", "Allocated peak", "#3276a8"),
        (0.18, "peak_reserved_mib", "Reserved peak", "#7b9d47"),
    ):
        bars = axes[2].bar(
            x + offset, [r[key] / 1024 for r in performance], 0.35, label=label, color=color
        )
        axes[2].bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
    axes[2].set(xticks=x, xticklabels=labels, ylabel="GPU memory (GiB)", ylim=(0, 3.7))
    axes[2].tick_params(axis="x", labelrotation=15, labelsize=8)
    axes[2].set_title("C. PyTorch allocator peaks; driver/display memory is additional")
    axes[2].legend(loc="upper left", ncols=2, fontsize=9)
    for axis in axes:
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=0.15)
        axis.set_axisbelow(True)
    fig.suptitle("GridVision development caption benchmark — RTX 3070 Laptop (8 GiB)", fontsize=13)
    destination = evidence / "images"
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(destination / f"benchmark-summary.{suffix}", dpi=220)
    (evidence / "figure-runtime.json").write_text(
        json.dumps(
            {
                "python": sys.version,
                "matplotlib": matplotlib.__version__,
                "numpy": np.__version__,
                "source": "scripts/plot_caption_benchmark.py",
                "note": "Isolated .cache/plotting runtime; inference lock/environment unchanged.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
