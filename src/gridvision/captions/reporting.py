"""Measured benchmark tables, review contact sheets and auditable quality summaries."""

import json
import re
import textwrap
from collections import Counter, defaultdict

from PIL import Image, ImageDraw, ImageFont

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.pilot import load_pixels, read_pilot, source_data
from gridvision.captions.settings import paths
from gridvision.data.common import identity, read_rows, write_json, write_rows

MODELS = ("blip-base", "florence-base", "florence-large")


def load_outputs(config):
    root = paths(config)["work_dir"]
    cleaner = Cleaner.load(config.project_root / config.captioning.rules_file)
    outputs = {}
    for model in MODELS:
        path = root / model / "captions.jsonl"
        rows = read_rows(path)
        original_raw = [(r["sample_id"], r["raw_caption"], r["raw_model_output"]) for r in rows]
        for row in rows:
            if row["status"] == "success":
                row.update(cleaner.clean(row["raw_caption"]))
        assert original_raw == [
            (r["sample_id"], r["raw_caption"], r["raw_model_output"]) for r in rows
        ]
        # Preserve evidence of previous cleaning policy before refreshing derived rows.
        if path.read_text() != "":
            old = read_rows(path)
            old_id = identity(old)
            history = root / model / "cleaning-history" / f"{old_id}.jsonl"
            if old != rows and not history.exists():
                write_rows(history, old)
        write_rows(path, rows)
        outputs[model] = rows
    return outputs


def comparisons(config, outputs):
    record, pilot, _ = read_pilot(config)
    root = paths(config)["work_dir"] / "comparisons"
    root.mkdir(parents=True, exist_ok=True)
    lookups = {m: {r["sample_id"]: r for r in rows} for m, rows in outputs.items()}
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    for start in range(0, len(pilot), 5):
        sheet = Image.new("RGB", (1800, 1640), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (8, 5),
            "DEVELOPMENT ONLY | image + raw and cleaned captions | agent QA evidence",
            fill="black",
            font=font,
        )
        for j, row in enumerate(pilot[start : start + 5]):
            y = 40 + j * 320
            image = load_pixels(config, record, row)
            image.thumbnail((360, 245))
            sheet.paste(image, (0, y + 22))
            draw.text(
                (5, y),
                f"{start + j + 1}: {row['team']} / "
                f"{'folder' if 'folder' in row['source'] else 'detection'}",
                fill="black",
                font=small,
            )
            draw.text((5, y + 275), row["sample_id"], fill="black", font=small)
            for col, model in enumerate(MODELS):
                caption = lookups[model][row["sample_id"]]
                x = 370 + col * 475
                draw.text((x, y), model, fill="navy", font=font)
                raw = textwrap.fill("RAW: " + caption["raw_caption"], width=57)
                cleaned = textwrap.fill("CLEAN: " + caption["cleaned_caption"], width=57)
                draw.multiline_text(
                    (x, y + 24), raw + "\n\n" + cleaned, fill="black", font=small, spacing=2
                )
            draw.line((0, y + 316, 1800, y + 316), fill="#999999")
        sheet.save(root / f"{start // 5 + 1:02}.jpg", quality=94)
    write_json(
        root / "index.json",
        [
            {"number": i + 1, "sample_id": r["sample_id"], "page": f"{i // 5 + 1:02}.jpg"}
            for i, r in enumerate(pilot)
        ],
    )


def repetition(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["cleaned_caption"].casefold()].append(row)
    repeated = [v for v in buckets.values() if len(v) > 1]
    bigrams = []
    for row in rows:
        tokens = re.findall(
            r"[a-z]+", row["cleaned_caption"].casefold().replace("[identifier]", "")
        )
        bigrams.append(set(zip(tokens, tokens[1:])))
    similar = []
    for i, left in enumerate(bigrams):
        for j in range(i + 1, len(bigrams)):
            right = bigrams[j]
            if left and right and len(left & right) / len(left | right) >= 0.8:
                similar.append((i, j))
    return {
        "unique_cleaned": len(buckets),
        "bigram_jaccard_threshold": 0.8,
        "similar_text_pairs": len(similar),
        "cross_group_similar_text_pairs": sum(
            rows[i]["group_id"] != rows[j]["group_id"] for i, j in similar
        ),
        "within_group_limitation": (
            "One pilot image per group; within-group text correlation is not estimable here."
        ),
        "repeated_text_families": len(repeated),
        "extra_repeated_samples": sum(len(v) - 1 for v in repeated),
        "cross_group_repeat_families": sum(len({r["group_id"] for r in v}) > 1 for v in repeated),
        "note": "Repeated text is generic/semantic evidence, not permission to merge image groups.",
    }


def build_report(config):
    root = paths(config)["work_dir"]
    outputs = load_outputs(config)
    comparisons(config, outputs)
    reviews = (
        read_rows(config.project_root / config.captioning.review_file)
        if (config.project_root / config.captioning.review_file).exists()
        else []
    )
    seen = set()
    for review in reviews:
        if review.get("reviewer_type") not in ("agent", "human") or not review.get("notes"):
            raise ValueError("Quality scores require genuine reviewer origin and evidence")
        key = (review["model"], review["sample_id"])
        if key in seen:
            raise ValueError("Duplicate review record")
        seen.add(key)
        if not any(r["sample_id"] == review["sample_id"] for r in outputs[review["model"]]):
            raise ValueError("Review references an unknown pilot row")
    results = {}
    for model, rows in outputs.items():
        timing = json.loads((root / model / "benchmark.json").read_text())
        rated = [r for r in reviews if r["model"] == model]
        summary = {
            "generation_success": sum(r["status"] == "success" for r in rows),
            "usable_cleaned_proxy": sum(not r["quality_flags"] for r in rows),
            "raw_identifier_captions": sum(bool(r["mask_matches"]) for r in rows),
            "raw_identifier_spans": sum(len(r["mask_matches"]) for r in rows),
            "remaining_known_identifier_spans": sum(
                len(
                    Cleaner.load(config.project_root / config.captioning.rules_file).clean(
                        r["cleaned_caption"]
                    )["mask_matches"]
                )
                for r in rows
            ),
            "repetition": repetition(rows),
            "rated_captions": len(rated),
            "mean_accuracy": sum(r["accuracy"] for r in rated) / len(rated) if rated else None,
            "mean_raw_accuracy": sum(r["raw_accuracy"] for r in rated) / len(rated)
            if rated
            else None,
            "raw_hallucination_or_unsupported_captions": sum(r["raw_hallucination"] for r in rated),
            "mean_detail": sum(r["detail"] for r in rated) / len(rated) if rated else None,
            "hallucination_or_unsupported_captions": sum(r["hallucination"] for r in rated),
            "generic_captions": sum(r["generic"] for r in rated),
            "mean_cleaned_words": sum(len(r["cleaned_caption"].split()) for r in rows) / len(rows),
            "benchmark": timing,
            "estimated_18099_seconds": 18099 / timing["images_per_second"]
            if timing["images_per_second"]
            else None,
            "by_source": {},
            "by_class": {},
        }
        for key, destination in (("source", "by_source"), ("team", "by_class")):
            for value in sorted({r[key] for r in rows}):
                selected = [r for r in rows if r[key] == value]
                ids = {r["sample_id"] for r in selected}
                scores = [r for r in rated if r["sample_id"] in ids]
                summary[destination][value] = {
                    "samples": len(selected),
                    "rated": len(scores),
                    "mean_accuracy": sum(r["accuracy"] for r in scores) / len(scores)
                    if scores
                    else None,
                    "mean_detail": sum(r["detail"] for r in scores) / len(scores)
                    if scores
                    else None,
                }
        results[model] = summary
    _, samples = source_data(config)
    development = [r for r in samples if r["partition"] == "development"]
    representative = {}
    for row in sorted(development, key=lambda r: r["sample_id"]):
        representative.setdefault((row["group_id"], row["team"]), row)
    subset = list(representative.values())
    report = {
        "source_release": "2e499524895fae75035d0722",
        "pilot_samples": 100,
        "models": results,
        "review_workload": {
            "captions": sum(len(r) for r in outputs.values()),
            "actual_reviews": len(reviews),
            "estimated_minutes_at_10_to_30_seconds": [50, 150],
            "human_reviews": sum(r["reviewer_type"] == "human" for r in reviews),
        },
        "representative_option": {
            "development_samples": len(development),
            "group_class_representatives": len(subset),
            "by_class": dict(Counter(r["team"] for r in subset)),
            "by_source": dict(Counter(r["source"] for r in subset)),
            "status": "analysis only; not adopted; test population unchanged",
        },
        "limitations": [
            "Balanced deliberately varied pilot is not a population-wide accuracy estimate.",
            "Agent visual ratings are not independent human consensus.",
            "Synthetic captions are derived representations; no extra independent "
            "observations or guaranteed fusion gain.",
            "Known identifier checks cannot establish absence of residual "
            "class shortcuts or pretraining overlap.",
        ],
    }
    write_json(root / "report.json", report)
    print(
        json.dumps(
            {
                "models": {
                    m: {
                        k: v
                        for k, v in r.items()
                        if k not in ("benchmark", "by_source", "by_class")
                    }
                    for m, r in results.items()
                },
                "workload": report["review_workload"],
            },
            indent=2,
        )
    )
    return report
