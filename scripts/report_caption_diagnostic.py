"""Validate and plot the saved diagnostic; never opens test/confirmation images."""

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.diagnostic import (
    load_selected,
    make_pipeline,
    qwen_clean,
    score,
    settings,
)
from gridvision.data.common import checksum, identity, read_rows, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    cfg = settings(root)
    target = cfg["output"]
    rows = load_selected(cfg)
    source = {r["sample_id"]: r for r in rows}
    protocol = json.loads((target / "protocol.json").read_text())
    for path, digest in protocol["preserved_checksums"].items():
        if checksum(root / path) != digest:
            raise ValueError(f"Preserved evidence/source differs: {path}")
    if len({r["crop_sha256"] for r in rows}) != len(rows):
        raise ValueError("Exact crop duplication in diagnostic sample")
    if checksum(target / "samples.jsonl") != protocol["sample_manifest_sha256"]:
        raise ValueError("Selection checksum mismatch")
    classification = json.loads((target / "classification.json").read_text())
    teams, experiments = classification["teams"], classification["experiments"]
    y = np.array([teams.index(r["team"]) for r in rows])
    folds = np.array([r["fold"] for r in rows])
    audits, captions_by_model = {}, {}
    for model in ("qwen3", "florence"):
        captions = read_rows(target / model / "captions.jsonl")
        run_profile = json.loads((target / model / "profile.json").read_text())
        profile = run_profile["generation_profile"]
        executed_source = target / "source/diagnostic_inference-executed.py.txt"
        if checksum(executed_source) != run_profile["runner_sha256"]:
            raise ValueError("Executed caption runner snapshot mismatch")
        if len(captions) != len(rows) or {r["sample_id"] for r in captions} != set(source):
            raise ValueError("Incomplete/duplicate diagnostic caption mappings")
        cleaner = Cleaner.load(root / cfg["qwen_rules" if model == "qwen3" else "florence_rules"])
        per_class = defaultdict(Counter)
        repeated = Counter()
        numeric, placeholder, residual_alias = [], [], []
        for row in captions:
            if row["profile_id"] != profile["id"]:
                raise ValueError("Caption profile mismatch")
            cache_path = (
                target / model / "cache" / (identity([row["crop_sha256"], profile["id"]]) + ".json")
            )
            if cache_path.exists():
                cached = json.loads(cache_path.read_text())
                if cached["raw_caption"] != row["raw_caption"]:
                    raise ValueError("Raw cache replay mismatch")
            if model == "qwen3" and row["status"] == "success":
                response = row["response"]
                if response["system_fingerprint"] != "b13171-88405c1af":
                    raise ValueError("Qwen backend fingerprint mismatch")
                if response["choices"][0]["message"]["content"] != row["raw_caption"]:
                    raise ValueError("Raw model-response equality failed")
            for key, value in source[row["sample_id"]].items():
                if row[key] != value:
                    raise ValueError("Caption source metadata mismatch")
            cleaned = (
                qwen_clean(row["raw_caption"], cleaner)
                if model == "qwen3"
                else cleaner.clean(row["raw_caption"])
            )
            for key, value in cleaned.items():
                if row[key] != value:
                    raise ValueError("Cleaning replay mismatch")
            crop = root / "data/processed/2e499524895fae75035d0722" / row["crop_file"]
            if checksum(crop) != row["crop_sha256"]:
                raise ValueError("Selected development crop checksum mismatch")
            per_class[row["team"]]["rows"] += 1
            per_class[row["team"]]["failed"] += row["status"] != "success"
            per_class[row["team"]]["empty"] += not bool(row["cleaned_caption"])
            per_class[row["team"]]["flagged"] += bool(row["quality_flags"])
            repeated[row["cleaned_caption"]] += 1
            if re.search(r"\d", row["cleaned_caption"]):
                numeric.append(row["sample_id"])
            if "[identifier]" in row["cleaned_caption"]:
                placeholder.append(row["sample_id"])
            if cleaner.pattern.search(row["cleaned_caption"]):
                residual_alias.append(row["sample_id"])
        audits[model] = {
            "rows": len(captions),
            "by_team": dict(per_class),
            "empty": sum(not r["cleaned_caption"] for r in captions),
            "failed": sum(r["status"] != "success" for r in captions),
            "flagged": sum(bool(r["quality_flags"]) for r in captions),
            "raw_known_identifier_rows": sum(bool(r["mask_matches"]) for r in captions),
            "raw_numeric_rows": sum(bool(re.search(r"\d", r["raw_caption"])) for r in captions),
            "residual_alias_ids": residual_alias,
            "residual_numeric_ids": numeric,
            "residual_placeholder_ids": placeholder,
            "distinct_cleaned_texts": len(repeated),
            "repeated_nonempty_texts": [
                {"text": t, "count": n} for t, n in repeated.most_common() if n > 1 and t
            ],
            "mean_raw_words": float(np.mean([len(r["raw_caption"].split()) for r in captions])),
            "mean_cleaned_words": float(
                np.mean([len(r["cleaned_caption"].split()) for r in captions])
            ),
            "semantic_usable_coverage": (
                "not measured by exhaustive visual review; flags are proxies"
            ),
        }
        captions_by_model[model] = {r["sample_id"]: r for r in captions}

    predictions = read_rows(target / "predictions.jsonl")
    source_scores = {}
    for name, result in experiments.items():
        records = [r for r in predictions if r["experiment"] == name]
        if len(records) != len(rows) or {r["sample_id"] for r in records} != set(source):
            raise ValueError("Out-of-fold predictions missing or duplicate")
        lookup = {r["sample_id"]: r for r in records}
        predicted = np.array([lookup[r["sample_id"]]["predicted_class"] for r in rows])
        source_scores[name] = {}
        for origin in sorted({r["source"] for r in rows}):
            subset = [i for i, row in enumerate(rows) if row["source"] == origin]
            source_scores[name][origin] = {
                "samples": len(subset),
                **score(y[subset], predicted[subset], teams),
            }
        replay = score(y, predicted, teams)
        if replay != result["pooled"]:
            raise ValueError("Pooled metric replay mismatch")
        for fold in range(3):
            valid = np.where(folds == fold)[0]
            replay_fold = score(y[valid], predicted[valid], teams)
            for key, value in replay_fold.items():
                if result["folds"][fold][key] != value:
                    raise ValueError("Fold metric replay mismatch")
        for record in records:
            original = source[record["sample_id"]]
            if record["true_class"] != teams.index(original["team"]):
                raise ValueError("Prediction target-label join mismatch")
            if len(record["probabilities"]) != len(teams) or not np.isclose(
                sum(record["probabilities"]), 1.0, atol=1e-10
            ):
                raise ValueError("Prediction probability mapping mismatch")
            if original["fold"] != record["fold"] or original["group_id"] != record["group_id"]:
                raise ValueError("Prediction fold/group mismatch")
        if name.startswith(("qwen3", "florence")):
            model = name.split("-")[0]
            texts = [captions_by_model[model][r["sample_id"]]["cleaned_caption"] for r in rows]
            if name.endswith("colors-only"):
                allowed = set(cfg["color_allowlist"])
                texts = [
                    " ".join(w for w in re.findall(r"[a-z]+", t.lower()) if w in allowed)
                    for t in texts
                ]
            for fold in range(3):
                train = np.where(folds != fold)[0]
                saved = json.loads(
                    (target / "vocabularies" / f"{name}-fold{fold}.json").read_text()
                )
                vectorizer = make_pipeline(cfg)["tfidf"]
                vectorizer.fit([texts[i] for i in train])
                if saved["fit_sample_ids"] != [rows[i]["sample_id"] for i in train]:
                    raise ValueError("Validation IDs found in vocabulary fit population")
                if saved["features"] != vectorizer.get_feature_names_out().tolist():
                    raise ValueError("Training vocabulary replay mismatch")
                if not np.allclose(saved["idf"], vectorizer.idf_, atol=1e-12, rtol=0):
                    raise ValueError("Training IDF replay mismatch")
    write_json(target / "caption-audit.json", audits)
    write_json(target / "source-stratified-metrics.json", source_scores)
    write_json(
        target / "independent-validation.json",
        {
            "passed": True,
            "samples": len(rows),
            "groups": len(source),
            "prediction_rows": len(predictions),
            "experiment_variants": len(experiments),
            "vocabularies_refitted_training_only": 18,
            "source_and_previous_evidence_checksums": len(protocol["preserved_checksums"]),
            "selected_development_crop_byte_checks": len(rows) * 2,
            "confirmation_or_test_pixels_opened": 0,
            "production_accepted": False,
        },
    )
    table = []
    for name, result in experiments.items():
        table.append(
            {
                "experiment": name,
                **{k: result["pooled"][k] for k in ("accuracy", "macro_f1", "balanced_accuracy")},
                "fold_macro_f1_mean": result["fold_mean"]["macro_f1"],
                "fold_macro_f1_std": result["fold_sample_std"]["macro_f1"],
                "seconds": result["total_seconds"],
            }
        )
    with (target / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with (target / "per-class.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["model", "team", "precision", "recall", "f1", "support"]
        )
        writer.writeheader()
        for model in ("qwen3", "florence"):
            for team in teams:
                values = experiments[model]["pooled"]["per_class"][team]
                writer.writerow(
                    {
                        "model": model,
                        "team": team,
                        "precision": values["precision"],
                        "recall": values["recall"],
                        "f1": values["f1-score"],
                        "support": values["support"],
                    }
                )

    sys.path.insert(0, str(root / ".cache/plotting"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = target / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    for ax, model in zip(axes, ("qwen3", "florence"), strict=True):
        matrix = np.array(experiments[model]["pooled"]["confusion_matrix"])
        ax.imshow(matrix / matrix.sum(axis=1, keepdims=True), vmin=0, vmax=1, cmap="Blues")
        for i in range(10):
            for j in range(10):
                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if matrix[i, j] >= 55 else "black",
                )
        ax.set_xticks(range(10), teams, rotation=65, ha="right")
        ax.set_yticks(range(10), teams)
        ax.set(xlabel="Predicted team", ylabel="True team", title=model)
    fig.suptitle("Development-only grouped out-of-fold predictions (100 per team)")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(figures / f"confusion-matrices.{extension}", dpi=180)
    plt.close(fig)
    matrices = target / "confusion-matrices"
    matrices.mkdir(exist_ok=True)
    for name, result in experiments.items():
        raw_matrix = np.array(result["pooled"]["confusion_matrix"])
        for suffix, matrix in (
            ("counts", raw_matrix),
            ("row-normalized", raw_matrix / raw_matrix.sum(axis=1, keepdims=True)),
        ):
            with (matrices / f"{name}-{suffix}.csv").open("w", encoding="utf-8", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(["true/predicted", *teams])
                for team, values in zip(teams, matrix, strict=True):
                    writer.writerow([team, *values.tolist()])
    names = list(experiments)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    x = np.arange(len(names))
    ax.bar(
        x,
        [experiments[n]["fold_mean"]["macro_f1"] for n in names],
        yerr=[experiments[n]["fold_sample_std"]["macro_f1"] for n in names],
        capsize=4,
        color=["#3276a8" if n in ("qwen3", "florence") else "#939ca6" for n in names],
    )
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.set(ylabel="Macro-F1 (fold mean ± sample standard deviation)", ylim=(0, 1))
    ax.set_title("Fixed diagnostic and controls; no held-out test evaluation")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(figures / f"diagnostic-controls.{extension}", dpi=180)
    plt.close(fig)
    from PIL import Image, ImageDraw, ImageFont

    examples = [
        next(r for r in rows if r["team"] == team)
        for team in ("alfaromeo", "alpine", "astonmartin", "mclaren")
    ]
    sheet = Image.new("RGB", (1900, 1720), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    import textwrap

    pred_lookup = {(p["experiment"], p["sample_id"]): p for p in predictions}
    for i, row in enumerate(examples):
        y_pos = i * 430 + 8
        draw.text((8, y_pos), f"{row['team']} | {row['sample_id']}", fill="black", font=font)
        with Image.open(root / "data/processed/2e499524895fae75035d0722" / row["crop_file"]) as im:
            pixels = im.convert("RGB")
        pixels.thumbnail((320, 365))
        sheet.paste(pixels, (8, y_pos + 30))
        for j, model in enumerate(("qwen3", "florence")):
            caption = captions_by_model[model][row["sample_id"]]
            predicted = teams[pred_lookup[model, row["sample_id"]]["predicted_class"]]
            x_pos = 350 + 770 * j
            draw.text(
                (x_pos, y_pos), f"{model} | OOF predicted: {predicted}", fill="navy", font=font
            )
            text = caption["cleaned_caption"] or "(empty cleaned caption; sample retained)"
            draw.multiline_text(
                (x_pos, y_pos + 30), textwrap.fill(text, 85), fill="black", font=font, spacing=3
            )
        draw.line((0, y_pos + 415, 1900, y_pos + 415), fill="gray")
    image_dir = target / "images"
    image_dir.mkdir(exist_ok=True)
    sheet.save(image_dir / "representative-oof.jpg", quality=95)
    print(
        json.dumps(
            {
                "validation": "passed",
                "coverage": {
                    m: {k: a[k] for k in ("rows", "empty", "failed", "flagged")}
                    for m, a in audits.items()
                },
                "metrics": table,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
