"""Independently reload saved screen evidence without inference or test-image access."""

import hashlib
import json
from pathlib import Path

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.gguf import sanitize
from gridvision.data.common import identity, read_rows, write_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    result = root / "results/caption-gguf/62e1d06b50f79bb4a4dc311b"
    protocol = json.loads((result / "protocol.json").read_text())
    release_dir = root / "data/manifests" / protocol["source_release"]
    release = json.loads((release_dir / "release.json").read_text())
    for path, digest in release["file_checksums"].items():
        assert sha(root / path) == digest, path
    source = {r["sample_id"]: r for r in read_rows(release_dir / "samples.jsonl")}
    manifests = {
        name: read_rows(result / file)
        for name, file in (
            ("screen", "screen.jsonl"),
            ("pilot", "pilot.jsonl"),
            ("confirmation", "confirmation-reserved.jsonl"),
        )
    }
    for name, rows in manifests.items():
        assert len(rows) == (100 if name == "pilot" else 20)
        assert [r["sample_id"] for r in rows] == protocol[f"{name}_ids"]
        assert len({r["group_id"] for r in rows}) == len(rows)
        for row in rows:
            assert row["partition"] == "development"
            for key, value in source[row["sample_id"]].items():
                assert row[key] == value, (name, key)
    assert not (
        {r["group_id"] for r in manifests["pilot"]}
        & {r["group_id"] for r in manifests["confirmation"]}
    )
    preserved = json.loads((result / "preservation-before.json").read_text())
    for path, digest in preserved.items():
        assert sha(root / path) == digest, path
    previous_count = 0
    for folder in ("caption-benchmark", "caption-quality-final"):
        previous = root / "results" / folder / result.name
        index = json.loads((previous / "evidence-index.json").read_text())
        for entry in index["files"] if isinstance(index, dict) else index:
            path = previous / entry["path"]
            assert path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"]
            previous_count += 1
    cleaner = Cleaner.load(root / "configs/caption-identifiers.yaml")
    screen = {r["sample_id"]: r for r in manifests["screen"]}
    counts = {}
    for model in ("qwen3", "qwen25", "smol"):
        folder = result / model / "screen"
        profile = json.loads((folder / "profile.json").read_text())
        assert sha(root / "src/gridvision/captions/gguf.py") == profile["adapter_sha256"]
        assert profile["prompt"] == protocol["prompt"]
        assert profile["lock_sha256"] == preserved["uv.lock"]
        rows = read_rows(folder / "captions.jsonl")
        assert len(rows) == 20 and {r["sample_id"] for r in rows} == set(screen)
        assert len({r["sample_id"] for r in rows}) == 20
        for row in rows:
            for key, value in screen[row["sample_id"]].items():
                assert row[key] == value, (model, key)
            assert row["profile_id"] == profile["id"]
            assert row["response"]["system_fingerprint"] == "b13171-88405c1af"
            raw = row["response"]["choices"][0]["message"]["content"]
            assert raw == row["raw_caption"]
            for key, value in sanitize(raw, cleaner).items():
                assert row[key] == value, (model, key)
            cache = (
                result / model / "cache" / (identity([row["crop_sha256"], profile["id"]]) + ".json")
            )
            cached = json.loads(cache.read_text())
            for key, value in cached.items():
                assert row[key] == value, (model, key)
        gate = json.loads((folder / "gate.json").read_text())
        assert gate["reviewed"] == 20 and gate["assessable"] == 14
        assert gate["passed"] is False
        counts[model] = len(rows)
    # Byte checks only on the already selected development crops; confirmation stays unopened.
    crop_dir = root / "data/processed" / protocol["source_release"]
    for row in screen.values():
        assert sha(crop_dir / row["crop_file"]) == row["crop_sha256"]
    assert sum(counts.values()) <= protocol["max_scored_outputs"]
    assert not (result / "provisional-confirmation.json").exists()
    assert not list(result.glob("*/confirmation/captions.jsonl"))
    assert not list(result.glob("*/pilot/captions.jsonl"))
    write_json(
        result / "independent-validation.json",
        {
            "passed": True,
            "scored_outputs": counts,
            "previous_evidence_files_unchanged": previous_count,
            "python_lock_and_project_unchanged": True,
            "release_metadata_checksums_valid": True,
            "development_crop_byte_checks": len(screen),
            "confirmation_inference_records": 0,
            "confirmation_and_test_pixels_opened_by_validator": 0,
            "fresh_groups_disjoint_from_pilot": True,
            "production_accepted": False,
            "limitation": "No fresh full raw/crop hash audit; held-out images remain unopened.",
        },
    )
    print("Independent saved-evidence validation passed")


if __name__ == "__main__":
    main()
