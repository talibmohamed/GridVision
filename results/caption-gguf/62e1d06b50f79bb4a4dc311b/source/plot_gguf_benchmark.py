"""Create publication figures from saved measurements; performs no inference."""

import json
import sys
import textwrap
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / ".cache/plotting"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    result = root / "results/caption-gguf/62e1d06b50f79bb4a4dc311b"
    summary = json.loads((result / "summary.json").read_text())
    names = ["qwen3", "qwen25", "smol"]
    quality = [summary["models"][n]["quality"] for n in names]
    labels = ["Qwen3 4B", "Qwen2.5 3B", "SmolVLM2 2.2B"]
    for baseline, label in (("v5", "Florence v5"), ("v6", "Florence v6")):
        quality.append(
            json.loads((result / "comparisons" / f"florence-{baseline}-screen.json").read_text())
        )
        labels.append(label)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    x = np.arange(len(quality))
    for offset, key, label, color in (
        (-0.18, "mean_accuracy_assessable", "Accuracy", "#3276a8"),
        (0.18, "mean_detail_assessable", "Supported detail", "#da8740"),
    ):
        axes[0].bar(x + offset, [q[key] for q in quality], 0.35, label=label, color=color)
    axes[0].set(ylim=(0, 3.2), ylabel="Mean rubric score (0–3)")
    axes[0].set_xticks(x, labels, rotation=22, ha="right")
    axes[0].legend()
    axes[0].set_title("Same 14 assessable development images")
    axes[1].bar(
        x,
        [100 * q["unsupported_assertion_captions"] / 20 for q in quality],
        color="#bc554c",
    )
    axes[1].axhline(20, color="black", linestyle="--", label="Frozen maximum")
    axes[1].set(ylim=(0, 105), ylabel="Captions with unsupported assertions (%)")
    axes[1].set_xticks(x, labels, rotation=22, ha="right")
    axes[1].legend()
    axes[1].set_title("All 20 failure-enriched screen images")
    fig.suptitle("Bounded GGUF screen: no candidate passed every quality gate")
    target = result / "figures"
    target.mkdir(exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(target / f"screen-quality.{extension}", dpi=180)
    plt.close(fig)
    # A compact paired visual for the report, using only two already screened dev crops.
    from PIL import Image, ImageDraw, ImageFont

    from gridvision.data.common import read_rows

    protocol = json.loads((result / "protocol.json").read_text())
    screen = read_rows(result / "screen.jsonl")
    outputs = {
        n: {
            r["sample_id"]: r["cleaned_caption"]
            for r in read_rows(result / n / "screen/captions.jsonl")
        }
        for n in names
    }
    baseline = {
        r["sample_id"]: r["policies"]["visual"]["cleaned_caption"]
        for r in read_rows(
            root / "results/caption-quality-final" / result.name / "comparison.jsonl"
        )
    }
    sheet = Image.new("RGB", (1400, 880), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    for i, number in enumerate((31, 71)):
        y = i * 440 + 8
        row = screen[protocol["screen_numbers"].index(number)]
        draw.text((8, y), f"Development pilot #{number}", fill="black", font=font)
        with Image.open(
            root / "data/processed" / protocol["source_release"] / row["crop_file"]
        ) as im:
            image = im.convert("RGB")
        image.thumbnail((325, 385))
        sheet.paste(image, (8, y + 30))
        cy = y
        values = [(n, outputs[n][row["sample_id"]]) for n in names]
        values.append(("Saved Florence v6", baseline[row["sample_id"]]))
        for label, caption in values:
            draw.text((350, cy), label, fill="navy", font=font)
            wrapped = textwrap.fill(caption, 105)
            draw.multiline_text((350, cy + 22), wrapped, fill="black", font=font, spacing=3)
            cy += 28 + 23 * len(wrapped.splitlines())
        draw.line((0, y + 425, 1400, y + 425), fill="gray")
    image_dir = result / "images"
    image_dir.mkdir(exist_ok=True)
    sheet.save(image_dir / "representative-comparison.jpg", quality=95)
    print(target)


if __name__ == "__main__":
    main()
