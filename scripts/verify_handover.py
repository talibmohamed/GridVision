"""Verify the transferred caption data using metadata only; no images or training."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

RELEASE = "2e499524895fae75035d0722"
CAPTION_ROOT = Path(f"results/caption-corpus/qwen3-{RELEASE}")
CAPTIONS = CAPTION_ROOT / "corpus/captions.jsonl"
DATA_ROOT = Path(f"data/manifests/{RELEASE}")
TRANSFER = "handover/caption-transfer.json"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def verify(root, package=None):
    release = json.loads((root / DATA_ROOT / "release.json").read_text())
    completed = json.loads((root / CAPTION_ROOT / "completed.json").read_text())
    assert release["id"] == RELEASE and release["status"] == "validated"
    assert completed["status"] == "operationally_complete"
    for name in ("samples.jsonl", "groups.jsonl", "sources.json"):
        path = DATA_ROOT / name
        assert sha256((root / path).read_bytes()) == release["file_checksums"][path.as_posix()], (
            name
        )
    samples = [
        json.loads(line) for line in (root / DATA_ROOT / "samples.jsonl").read_text().splitlines()
    ]
    lookup = {row["sample_id"]: row for row in samples}
    assert len(lookup) == len(samples) == 18099
    partitions = Counter(row["partition"] for row in samples)
    assert partitions == {"development": 14479, "test": 3620}
    groups = defaultdict(set)
    for row in samples:
        groups[row["group_id"]].add((row["partition"], row["fold"]))
    assert all(len(locations) == 1 for locations in groups.values()), "Group leakage"
    folds = Counter(row["fold"] for row in samples if row["partition"] == "development")
    assert folds == {0: 4827, 1: 4826, 2: 4826}

    if package:
        with zipfile.ZipFile(package) as archive:
            assert sorted(archive.namelist()) == sorted([CAPTIONS.as_posix(), TRANSFER])
            assert archive.testzip() is None
            manifest = json.loads(archive.read(TRANSFER))
            for path, digest in manifest["tracked_metadata_sha256"].items():
                assert sha256((root / path).read_bytes()) == digest, path
            content = archive.read(CAPTIONS.as_posix())
            assert sha256(content) == manifest["caption_sha256"]
    else:
        content = (root / CAPTIONS).read_bytes()
    assert sha256(content) == completed["captions_sha256"], "Caption checksum mismatch"
    seen = set()
    for line in io.BytesIO(content):
        row = json.loads(line)
        sample = lookup[row["sample_id"]]
        assert row["sample_id"] not in seen, "Duplicate caption"
        seen.add(row["sample_id"])
        for key in ("group_id", "fold", "partition", "class_id", "team", "crop_sha256"):
            assert row[key] == sample[key], (row["sample_id"], key)
        assert row["candidate_id"] == completed["candidate_id"]
        assert row["status"] == "success" and row["cleaned_caption"].strip()
    assert seen == set(lookup), "Missing captions"
    return {
        "status": "passed",
        "samples": len(seen),
        "development": 14479,
        "test": 3620,
        "folds": dict(folds),
        "groups": len(groups),
        "images_opened": 0,
        "caption_sha256": completed["captions_sha256"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--zip", type=Path, help="Verify the ZIP before extraction")
    args = parser.parse_args()
    print(json.dumps(verify(args.project_root.resolve(), args.zip), indent=2))
