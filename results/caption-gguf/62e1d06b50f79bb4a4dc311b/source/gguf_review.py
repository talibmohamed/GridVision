"""Saved development comparisons and gates driven by actual visual review records."""

import json
import math
import re
import statistics
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.gguf import sanitize
from gridvision.captions.gguf_assets import settings
from gridvision.captions.gguf_pilot import sample_rows
from gridvision.captions.pilot import load_pixels, source_data
from gridvision.config import load_config
from gridvision.data.common import read_rows, write_json


def captions(cfg, root, model, stage):
    if model.startswith("florence-"):
        comparison = read_rows(
            Path(root) / "results/caption-quality-final/62e1d06b50f79bb4a4dc311b/comparison.jsonl"
        )
        policy = "v5" if model == "florence-v5" else "visual"
        lookup = {r["sample_id"]: {**r, **r["policies"][policy]} for r in comparison}
        result = [lookup[r["sample_id"]] for r in sample_rows(cfg, stage)]
        cleaner = Cleaner.load(Path(root) / "configs/caption-identifiers.yaml")
        for row in result:
            flags = sanitize(row["cleaned_caption"], cleaner)["quality_flags"]
            row["quality_flags"] = sorted(set(row["quality_flags"] + flags))
        return result
    return read_rows(cfg["result_root"] / model / stage / "captions.jsonl")


def sheets(cfg, root, model, stage):
    config = load_config(root, "configs/captions-more-detailed-160.yaml")
    record, _ = source_data(config)
    rows = captions(cfg, root, model, stage)
    baselines = (
        {}
        if stage == "confirmation"
        else {
            key: {r["sample_id"]: r for r in captions(cfg, root, key, stage)}
            for key in ("florence-v5", "florence-v6")
        }
    )
    pilot = {r["sample_id"]: i + 1 for i, r in enumerate(sample_rows(cfg, "pilot"))}
    target = cfg["result_root"] / "images" / f"{model}-{stage}"
    target.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    for start in range(0, len(rows), 5):
        sheet = Image.new("RGB", (1900, 1700), "white")
        draw = ImageDraw.Draw(sheet)
        for j, row in enumerate(rows[start : start + 5]):
            y = j * 340 + 5
            pixels = load_pixels(config, record, row)
            pixels.thumbnail((340, 280))
            sheet.paste(pixels, (5, y + 28))
            number = pilot.get(row["sample_id"], f"C{start + j + 1}")
            draw.text((5, y), f"{number} | {row['sample_id']}", font=font, fill="black")
            values = [(model, row["cleaned_caption"])] + [
                (name, lookup[row["sample_id"]]["cleaned_caption"])
                for name, lookup in baselines.items()
            ]
            for col, (name, text) in enumerate(values):
                x = 355 + col * 510
                draw.text((x, y), name, fill="navy", font=font)
                width = 40 if max(map(len, text.split()), default=0) > 50 else 64
                draw.multiline_text(
                    (x, y + 25), textwrap.fill(text, width), fill="black", font=font, spacing=2
                )
            draw.line((0, y + 332, 1900, y + 332), fill="gray")
        sheet.save(target / f"{start // 5 + 1:02}.jpg", quality=95)
    return target


def summarize(cfg, root, model, stage):
    rows = captions(cfg, root, model, stage)
    review_file = cfg["result_root"] / "reviews" / f"{model}-{stage}.jsonl"
    reviews = read_rows(review_file)
    expected = {r["sample_id"] for r in sample_rows(cfg, stage)}
    if {r["sample_id"] for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("Caption coverage differs from stage manifest")
    if len(reviews) != len(rows) or len({r["sample_id"] for r in reviews}) != len(rows):
        raise ValueError("Every stage caption requires one actual review")
    if any(r.get("reviewer_type") not in ("agent", "human") or not r.get("notes") for r in reviews):
        raise ValueError("Truthful review origin and notes required")
    assess_file = (
        "confirmation-assessability.jsonl" if stage == "confirmation" else "assessability.jsonl"
    )
    assess = {r["sample_id"]: r for r in read_rows(cfg["result_root"] / assess_file)}
    lookup = {r["sample_id"]: r for r in rows}
    eligible = [r for r in reviews if assess[r["sample_id"]]["assessable"]]
    useful = [
        r
        for r in reviews
        if r["accuracy"] >= 2
        and r["detail"] >= 1
        and not r["major"]
        and not lookup[r["sample_id"]]["quality_flags"]
        and not r.get("identifier_leakage", False)
    ]
    useful_ids = {r["sample_id"] for r in useful}
    major = sum(r["major"] for r in reviews)
    unsupported = sum(r["unsupported"] for r in reviews)
    quality = {
        "model": model,
        "stage": stage,
        "reviewed": len(reviews),
        "assessable": len(eligible),
        "useful_total": len(useful),
        "useful_assessable": sum(r["sample_id"] in useful_ids for r in eligible),
        "mean_accuracy_all": statistics.mean(r["accuracy"] for r in reviews),
        "mean_detail_all": statistics.mean(r["detail"] for r in reviews),
        "mean_accuracy_assessable": statistics.mean(r["accuracy"] for r in eligible),
        "mean_detail_assessable": statistics.mean(r["detail"] for r in eligible),
        "major_errors": major,
        "unsupported_assertion_captions": unsupported,
        "raw_identifier_or_number_flags": sum(bool(r["quality_flags"]) for r in rows),
        "manual_identifier_captions": sum(r.get("identifier_leakage", False) for r in reviews),
        "abstentions": sum(r.get("abstention", False) for r in reviews),
        "empty": sum(not r["cleaned_caption"] for r in rows),
        "mean_words": statistics.mean(
            len(re.findall(r"[A-Za-z]+", r["cleaned_caption"])) for r in rows
        ),
        "unique_captions": len({r["cleaned_caption"] for r in rows}),
        "production_accepted": False,
    }
    if model.startswith("florence-"):
        write_json(cfg["result_root"] / "comparisons" / f"{model}-{stage}.json", quality)
        return quality
    performance = json.loads((cfg["result_root"] / model / stage / "benchmark.json").read_text())
    gates = json.loads((cfg["result_root"] / "protocol.json").read_text())["gates"]
    checks = {
        "generation_coverage": performance["inference_success"] == len(expected),
        "useful_assessable": quality["useful_assessable"] >= math.ceil(0.9 * len(eligible)),
        "accuracy": quality["mean_accuracy_assessable"] >= gates["accuracy"],
        "detail": quality["mean_detail_assessable"] >= gates["detail"],
        "major_errors": major <= math.floor(len(rows) * gates["major_rate"]),
        "unsupported": unsupported <= math.floor(len(rows) * gates["unsupported_rate"]),
        "resource_headroom": performance["headroom_passed"],
    }
    if stage != "confirmation":
        baseline_path = cfg["result_root"] / "comparisons" / f"florence-v6-{stage}.json"
        baseline = json.loads(baseline_path.read_text())
        checks["detail_not_below_v6"] = (
            quality["mean_detail_assessable"] >= baseline["mean_detail_assessable"]
        )
    quality["checks"] = checks
    quality["passed"] = all(checks.values())
    write_json(cfg["result_root"] / model / stage / "gate.json", quality)
    return quality


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sheets", "summarize"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--stage", choices=("screen", "pilot", "confirmation"), default="screen")
    args = parser.parse_args()
    cfg = settings(Path.cwd())
    value = (
        sheets(cfg, Path.cwd(), args.model, args.stage)
        if args.action == "sheets"
        else summarize(cfg, Path.cwd(), args.model, args.stage)
    )
    print(json.dumps(value, indent=2, default=str))
