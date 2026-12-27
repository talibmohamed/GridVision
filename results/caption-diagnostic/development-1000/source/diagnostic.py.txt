"""One fixed downstream development diagnostic; no production selection or downloads."""

import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from gridvision.data.common import checksum, identity, read_rows, write_json, write_rows


def settings(root):
    cfg = yaml.safe_load((root / "configs/caption-diagnostic.yaml").read_text())
    cfg["root"] = root
    cfg["output"] = root / cfg["result_root"]
    return cfg


def checked_rows(rows, source, reserved):
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate diagnostic samples")
    if len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("Diagnostic requires one sample per group")
    for row in rows:
        if row["partition"] != "development" or row["group_id"] in reserved:
            raise ValueError("Test or reserved confirmation group rejected before decode")
        if row != source[row["sample_id"]]:
            raise ValueError("Diagnostic source join mismatch")
    return rows


def select(samples, reserved, per_team=100, seed=42):
    teams = sorted({r["team"] for r in samples if r["partition"] == "development"})
    eligible = [
        r for r in samples if r["partition"] == "development" and r["group_id"] not in reserved
    ]
    buckets = {}
    for i, team in enumerate(teams):
        for fold in range(3):
            candidates = [r for r in eligible if r["team"] == team and r["fold"] == fold]
            candidates.sort(key=lambda r: identity([seed, r["sample_id"]]))
            quota = per_team // 3 + int((fold - i) % 3 < per_team % 3)
            buckets[team, fold] = (quota, candidates)
    chosen, used = [], set()
    for (team, fold), (quota, candidates) in sorted(
        buckets.items(), key=lambda item: (len({r["group_id"] for r in item[1][1]}), item[0])
    ):
        counts = Counter()
        for _ in range(quota):
            available = [r for r in candidates if r["group_id"] not in used]
            if not available:
                raise ValueError(f"Insufficient unique groups for {team}/fold {fold}")
            sources = sorted({r["source"] for r in available}, key=lambda s: (counts[s], s))
            row = next(r for r in available if r["source"] == sources[0])
            chosen.append(row)
            used.add(row["group_id"])
            counts[row["source"]] += 1
    return sorted(chosen, key=lambda r: r["sample_id"])


def load_selected(cfg):
    root = cfg["root"]
    source = read_rows(root / cfg["release_dir"] / "samples.jsonl")
    reserved = {
        r["group_id"] for r in read_rows(root / cfg["gguf_results"] / "confirmation-reserved.jsonl")
    }
    rows = read_rows(cfg["output"] / "samples.jsonl")
    checked_rows(rows, {r["sample_id"]: r for r in source}, reserved)
    frozen = json.loads((cfg["output"] / "protocol.json").read_text())
    if checksum(root / "configs/caption-diagnostic.yaml") != frozen["config_sha256"]:
        raise ValueError("Diagnostic configuration changed after reservation")
    if rows != select(source, reserved, cfg["samples_per_team"], cfg["seed"]):
        raise ValueError("Frozen diagnostic sampling replay mismatch")
    return rows


def reserve(cfg):
    root, target = cfg["root"], cfg["output"]
    source = read_rows(root / cfg["release_dir"] / "samples.jsonl")
    reserved = {
        r["group_id"] for r in read_rows(root / cfg["gguf_results"] / "confirmation-reserved.jsonl")
    }
    rows = select(source, reserved, cfg["samples_per_team"], cfg["seed"])
    checked_rows(rows, {r["sample_id"]: r for r in source}, reserved)
    path = target / "samples.jsonl"
    if path.exists() and read_rows(path) != rows:
        raise ValueError("Existing diagnostic selection differs")
    write_rows(path, rows)
    preserved = {}
    for folder in ("caption-benchmark", "caption-quality-final", "caption-gguf"):
        index = root / "results" / folder / "62e1d06b50f79bb4a4dc311b/evidence-index.json"
        entries = json.loads(index.read_text())
        for item in entries["files"] if isinstance(entries, dict) else entries:
            p = index.parent / item["path"]
            if checksum(p) != item["sha256"]:
                raise ValueError(f"Old evidence already differs: {p}")
            preserved[str(p.relative_to(root))] = checksum(p)
        preserved[str(index.relative_to(root))] = checksum(index)
    release = json.loads((root / cfg["release_dir"] / "release.json").read_text())
    preserved.update(release["file_checksums"])
    for p in (
        "uv.lock",
        "pyproject.toml",
        "configs/caption-identifiers.yaml",
        "configs/caption-visual-candidate.yaml",
    ):
        preserved[p] = checksum(root / p)
    protocol = {
        "scope": "user-authorized development-only TF-IDF diagnostic; no production acceptance",
        "config_sha256": checksum(root / "configs/caption-diagnostic.yaml"),
        "seed": cfg["seed"],
        "samples": len(rows),
        "groups": len({r["group_id"] for r in rows}),
        "class_counts": dict(Counter(r["team"] for r in rows)),
        "fold_counts": dict(Counter(r["fold"] for r in rows)),
        "source_counts": dict(Counter(r["source"] for r in rows)),
        "reserved_groups": sorted(reserved),
        "preserved_checksums": preserved,
        "sample_manifest_sha256": checksum(path),
        "production_accepted": False,
    }
    if (target / "protocol.json").exists():
        if json.loads((target / "protocol.json").read_text()) != protocol:
            raise ValueError("Diagnostic protocol changed")
    write_json(target / "protocol.json", protocol)
    return {k: v for k, v in protocol.items() if k != "preserved_checksums"}


def qwen_clean(raw, cleaner):
    result = cleaner.clean(raw)
    text = result["cleaned_caption"].replace(cleaner.rules["replacement"], "")
    numbers = re.findall(r"\b\w*\d\w*\b", text)
    text = re.sub(r"\b\w*\d\w*\b", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    flags = []
    if len(re.findall(r"[A-Za-z]+", text)) < 3:
        flags.append("unusable_text")
    return {
        **result,
        "cleaned_caption": text,
        "removed_numeric_tokens": numbers,
        "quality_flags": flags,
        "cleaning_id": identity([raw, cleaner.digest, "minimal-global-delete-v1"]),
    }


def make_pipeline(cfg):
    from sklearn.pipeline import Pipeline

    options = {**cfg["tfidf"], "ngram_range": tuple(cfg["tfidf"]["ngram_range"])}
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**options)),
            (
                "classifier",
                LogisticRegression(**cfg["logistic_regression"], random_state=cfg["seed"]),
            ),
        ]
    )


def score(y, predicted, teams):
    labels = list(range(len(teams)))
    return {
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, labels=labels, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "per_class": classification_report(
            y, predicted, labels=labels, target_names=teams, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y, predicted, labels=labels).tolist(),
    }


def evaluate(cfg):
    rows = load_selected(cfg)
    teams = sorted({r["team"] for r in rows})
    y = np.array([teams.index(r["team"]) for r in rows])
    folds = np.array([r["fold"] for r in rows])
    target = cfg["output"]
    if (target / "classification.json").exists():
        previous = json.loads((target / "classification.json").read_text())
        return {k: v["pooled"]["macro_f1"] for k, v in previous["experiments"].items()}
    results, predictions, features = {}, [], []
    for model in ("qwen3", "florence", "majority", "class-prior", "uniform"):
        if model in ("qwen3", "florence"):
            captions = {r["sample_id"]: r for r in read_rows(target / model / "captions.jsonl")}
            if set(captions) != {r["sample_id"] for r in rows}:
                raise ValueError("Caption coverage differs from selected population")
            texts = np.array([captions[r["sample_id"]]["cleaned_caption"] for r in rows])
            variants = ("primary", "shuffled", "colors-only")
        else:
            texts = np.array([""] * len(rows))
            variants = ("baseline",)
        for variant in variants:
            key = model if variant in ("primary", "baseline") else f"{model}-{variant}"
            docs = texts.copy()
            if variant == "colors-only":
                allowed = set(cfg["color_allowlist"])
                docs = np.array(
                    [
                        " ".join(w for w in re.findall(r"[a-z]+", t.lower()) if w in allowed)
                        for t in texts
                    ]
                )
            oof, fold_results = np.full(len(rows), -1), []
            for fold in range(3):
                train, valid = np.where(folds != fold)[0], np.where(folds == fold)[0]
                if {rows[i]["group_id"] for i in train} & {rows[i]["group_id"] for i in valid}:
                    raise ValueError("Group leakage")
                started = time.perf_counter()
                train_y = y[train].copy()
                if variant == "shuffled":
                    train_y = np.random.default_rng(cfg["seed"] + fold).permutation(train_y)
                if model in ("qwen3", "florence"):
                    pipeline = make_pipeline(cfg)
                    pipeline.fit(docs[train], train_y)
                    predicted = pipeline.predict(docs[valid])
                    probabilities = pipeline.predict_proba(docs[valid])
                    vectorizer = pipeline["tfidf"]
                    classifier = pipeline["classifier"]
                    vocabulary = vectorizer.get_feature_names_out()
                    write_json(
                        target / "vocabularies" / f"{key}-fold{fold}.json",
                        {
                            "features": vocabulary.tolist(),
                            "idf": vectorizer.idf_.tolist(),
                            "fit_sample_ids": [rows[i]["sample_id"] for i in train],
                        },
                    )
                    if variant == "primary":
                        for label, coeff in zip(classifier.classes_, classifier.coef_, strict=True):
                            order = np.argsort(coeff)[-15:][::-1]
                            features.append(
                                {
                                    "model": model,
                                    "fold": fold,
                                    "team": teams[label],
                                    "positive_features": [
                                        {"text": vocabulary[j], "coefficient": float(coeff[j])}
                                        for j in order
                                    ],
                                }
                            )
                    dimensions = len(vocabulary)
                    iterations = classifier.n_iter_.tolist()
                else:
                    strategy = {
                        "majority": "most_frequent",
                        "class-prior": "stratified",
                        "uniform": "uniform",
                    }[model]
                    estimator = DummyClassifier(strategy=strategy, random_state=cfg["seed"] + fold)
                    estimator.fit(np.zeros((len(train), 1)), train_y)
                    predicted = estimator.predict(np.zeros((len(valid), 1)))
                    probabilities = estimator.predict_proba(np.zeros((len(valid), 1)))
                    dimensions, iterations = 0, []
                elapsed = time.perf_counter() - started
                oof[valid] = predicted
                fold_results.append(
                    {
                        "fold": fold,
                        "train": len(train),
                        "validation": len(valid),
                        "seconds": elapsed,
                        "features": dimensions,
                        "iterations": iterations,
                        **score(y[valid], predicted, teams),
                    }
                )
                predictions.extend(
                    {
                        "experiment": key,
                        "sample_id": rows[i]["sample_id"],
                        "group_id": rows[i]["group_id"],
                        "fold": fold,
                        "true_class": int(y[i]),
                        "predicted_class": int(p),
                        "probabilities": probabilities[j].tolist(),
                    }
                    for j, (i, p) in enumerate(zip(valid, predicted, strict=True))
                )
            results[key] = {
                "pooled": score(y, oof, teams),
                "folds": fold_results,
                "fold_mean": {
                    m: statistics.mean(f[m] for f in fold_results)
                    for m in ("accuracy", "macro_f1", "balanced_accuracy")
                },
                "fold_sample_std": {
                    m: statistics.stdev(f[m] for f in fold_results)
                    for m in ("accuracy", "macro_f1", "balanced_accuracy")
                },
                "total_seconds": sum(f["seconds"] for f in fold_results),
            }
            print(key, results[key]["pooled"]["macro_f1"], flush=True)
    write_json(target / "classification.json", {"teams": teams, "experiments": results})
    write_rows(target / "predictions.jsonl", predictions)
    write_rows(target / "influential-features.jsonl", features)
    return {k: v["pooled"]["macro_f1"] for k, v in results.items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reserve", "evaluate"))
    args = parser.parse_args()
    cfg = settings(Path.cwd())
    print(json.dumps(reserve(cfg) if args.stage == "reserve" else evaluate(cfg), indent=2))
