"""Independent frozen-policy corpus reload; no models, tuning or test-image display."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.diagnostic import qwen_clean
from gridvision.captions.pilot import load_pixels, source_data
from gridvision.captions.production import (
    OUTPUT,
    acceptance,
    audit,
    checked_candidate,
    validate_cache,
)
from gridvision.config import load_config
from gridvision.data.common import checksum, read_rows, write_json, write_rows
from gridvision.data.ingest import pixel_hash


def distribution(values):
    a = np.array(values)
    return {
        "min": int(a.min()),
        "mean": float(a.mean()),
        "p05": float(np.percentile(a, 5)),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "max": int(a.max()),
    }


def main():
    root = Path(__file__).resolve().parents[1]
    candidate = checked_candidate(root)
    target = root / OUTPUT
    acceptance(root, candidate)
    config = load_config(root, "configs/captions-more-detailed-160.yaml")
    release, source = source_data(config)
    rows = read_rows(target / "corpus/captions.jsonl")
    expected = {r["sample_id"]: r for r in source}
    if len(rows) != len(expected) or {r["sample_id"] for r in rows} != set(expected):
        raise ValueError("Corpus coverage/unique sample mappings fail")
    cleaner = Cleaner.load(target / "identifier-rules.yaml")
    failed, unusable, residual = [], [], []
    texts = defaultdict(set)
    by_partition = {}
    for row in rows:
        if row["candidate_id"] != candidate["id"]:
            raise ValueError("Mixed candidate policies")
        original = expected[row["sample_id"]]
        if any(row[k] != value for k, value in original.items()):
            raise ValueError("Frozen source row differs")
        if not validate_cache(row, original, candidate):
            failed.append(row["sample_id"])
        cleaned = qwen_clean(row["raw_caption"], cleaner)
        if any(row[k] != v for k, v in cleaned.items()):
            raise ValueError("Frozen cleaning replay mismatch")
        if row["quality_flags"]:
            unusable.append(row["sample_id"])
        if audit(row["cleaned_caption"], cleaner):
            residual.append(row["sample_id"])
        pixels = load_pixels(config, release, original)
        if pixel_hash(pixels) != row["crop_pixel_sha256"]:
            raise ValueError("Crop pixel checksum mismatch")
        texts[row["cleaned_caption"]].add(row["group_id"])
    for name in ("development", "test", "all"):
        selected = rows if name == "all" else [r for r in rows if r["partition"] == name]
        by_partition[name] = {
            "samples": len(selected),
            "groups": len({r["group_id"] for r in selected}),
            "raw_words": distribution([len(r["raw_caption"].split()) for r in selected]),
            "cleaned_words": distribution([len(r["cleaned_caption"].split()) for r in selected]),
            "output_tokens": distribution(
                [r["response"]["usage"]["completion_tokens"] for r in selected]
            ),
            "raw_identifier_rows": sum(bool(r["mask_matches"]) for r in selected),
            "numeric_tokens_removed_rows": sum(bool(r["removed_numeric_tokens"]) for r in selected),
            "token_limit_outputs": sum(
                r["response"]["choices"][0]["finish_reason"] == "length" for r in selected
            ),
        }
    for path, digest in candidate["preserved_checksums"].items():
        if checksum(root / path) != digest:
            raise ValueError(f"Earlier evidence changed: {path}")
    result = {
        "passed": not (failed or unusable or residual),
        "candidate_id": candidate["id"],
        "source_release": candidate["source_release"],
        "samples": len(rows),
        "failed_ids": failed,
        "unusable_ids": unusable,
        "residual_identifier_ids": residual,
        "by_partition": by_partition,
        "class_counts": dict(Counter(r["team"] for r in rows)),
        "fold_counts": dict(Counter(str(r["fold"]) for r in rows)),
        "distinct_cleaned_texts": len(texts),
        "texts_repeated_across_groups": sum(len(v) > 1 for v in texts.values()),
        "semantic_usable_coverage": "not exhaustively assessed; operational coverage is a proxy",
        "test_used_for_policy_selection_or_optimization": False,
    }
    write_json(target / "corpus/validation.json", result)
    metadata = (
        "sample_id",
        "target_id",
        "group_id",
        "partition",
        "fold",
        "crop_sha256",
        "crop_pixel_sha256",
        "candidate_id",
        "profile_id",
        "status",
    )
    write_rows(
        target / "corpus/raw-captions.jsonl",
        [{**{k: r[k] for k in metadata}, "raw_caption": r["raw_caption"]} for r in rows],
    )
    write_rows(
        target / "corpus/cleaned-captions.jsonl",
        [
            {
                **{k: r[k] for k in metadata},
                "cleaned_caption": r["cleaned_caption"],
                "quality_flags": r["quality_flags"],
                "cleaning_id": r["cleaning_id"],
            }
            for r in rows
        ],
    )
    if not result["passed"]:
        raise ValueError("Corpus remains incomplete/unusable; see validation report")
    after = target / "integrity/after.json"
    if not after.exists() or not json.loads(after.read_text())["passed"]:
        raise ValueError("Post-generation raw/frozen verification required before completion")
    write_json(
        target / "completed.json",
        {
            "candidate_id": candidate["id"],
            "samples": len(rows),
            "validation_sha256": checksum(target / "corpus/validation.json"),
            "captions_sha256": checksum(target / "corpus/captions.jsonl"),
            "integrity_after_sha256": checksum(after),
            "status": "operationally_complete",
            "claim_of_perfect_visual_accuracy": False,
        },
    )
    print(json.dumps({"passed": True, "samples": len(rows), "partitions": by_partition}, indent=2))


if __name__ == "__main__":
    main()
