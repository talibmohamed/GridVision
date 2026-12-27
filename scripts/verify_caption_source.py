"""Read-only raw/frozen inventories and full curation validation outside the release."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from verify_raw_integrity import inventory

from gridvision.captions.production import OUTPUT, acceptance, checked_candidate
from gridvision.config import load_config
from gridvision.data import pipeline
from gridvision.data.common import checksum, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=("before", "after"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    candidate = checked_candidate(root)
    acceptance(root, candidate)  # Held-out byte checks are authorized only after confirmation.
    target = root / OUTPUT / "integrity"
    started = time.perf_counter()
    previous = json.loads((root / ".cache/integrity/before.json").read_text())
    current = inventory(root / "data/raw")
    raw = {
        "checked": len(current),
        "added": sorted(current.keys() - previous.keys()),
        "missing": sorted(previous.keys() - current.keys()),
        "changed": [p for p in current.keys() & previous.keys() if current[p] != previous[p]],
    }
    baseline = json.loads((root / ".cache/integrity/caption-source-before.json").read_text())
    files = [
        p
        for directory in (
            f"data/manifests/{candidate['source_release']}",
            f"data/processed/{candidate['source_release']}",
        )
        for p in (root / directory).rglob("*")
        if p.is_file()
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        frozen = dict(pool.map(lambda p: (p.relative_to(root).as_posix(), checksum(p)), files))
    release = {
        "checked": len(frozen),
        "added": sorted(frozen.keys() - baseline.keys()),
        "missing": sorted(baseline.keys() - frozen.keys()),
        "changed": [p for p in frozen.keys() & baseline.keys() if frozen[p] != baseline[p]],
    }
    if any(v[k] for v in (raw, release) for k in ("added", "missing", "changed")):
        write_json(target / f"{args.tag}.json", {"passed": False, "raw": raw, "release": release})
        raise ValueError("Raw or frozen release inventory differs")
    # Reuse the just-measured raw inventory; redirect the legacy validator's one write.
    config = load_config(root, "configs/dataset.yaml")
    with (
        patch.object(pipeline, "raw_inventory", return_value=current),
        patch.object(
            pipeline,
            "write_json",
            lambda path, value: write_json(target / f"frozen-validation-{args.tag}.json", value),
        ),
    ):
        validation = pipeline.validate_dataset(
            config, root / "data/manifests" / candidate["source_release"]
        )
    result = {
        "passed": True,
        "raw": raw,
        "frozen_release": release,
        "frozen_validation": validation,
        "seconds": time.perf_counter() - started,
        "writes_inside_raw_or_frozen_release": 0,
    }
    write_json(target / f"{args.tag}.json", result)
    print(
        json.dumps(
            {
                "passed": True,
                "raw_files": len(current),
                "frozen_files": len(frozen),
                "seconds": result["seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
