"""Snapshot or verify raw file names, sizes and SHA-256; never write raw data."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def inventory(raw: Path) -> dict:
    files = sorted(path for path in raw.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"No raw files under {raw}")

    def record(path):
        return path.relative_to(raw).as_posix(), {
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(record, files))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "verify"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    raw = (args.project_root / "data/raw").resolve()
    manifest = (args.project_root / args.manifest).resolve()
    if manifest.is_relative_to(raw):
        parser.error("The manifest must be outside raw storage")
    current = inventory(raw)
    counts = dict(Counter(path.split("/")[0] for path in current))
    if args.action == "snapshot":
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(current, stream, sort_keys=True, indent=2)
        print(f"Snapshot: {counts}")
        return 0
    previous = json.loads(manifest.read_text(encoding="utf-8"))
    added = sorted(current.keys() - previous.keys())
    removed = sorted(previous.keys() - current.keys())
    changed = sorted(p for p in current.keys() & previous.keys() if current[p] != previous[p])
    print(
        json.dumps(
            {"files": counts, "added": added, "removed": removed, "changed": changed}, indent=2
        )
    )
    return int(bool(added or removed or changed))


if __name__ == "__main__":
    raise SystemExit(main())
