"""Portable records, content identities and raw integrity inventories."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def identity(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()[:24]


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_rows(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(canonical(row).decode() + "\n")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def raw_inventory(roots: tuple[Path, ...], workers: int = 8) -> dict:
    if len({root.name for root in roots}) != len(roots):
        raise ValueError("Raw source directory names must be distinct")
    files = [(root, path) for root in roots for path in sorted(root.rglob("*")) if path.is_file()]
    if any(not root.is_dir() for root in roots) or not files:
        raise ValueError("Configured raw sources must exist and contain files")

    def record(entry):
        root, path = entry
        return f"{root.name}/{path.relative_to(root).as_posix()}", {
            "size": path.stat().st_size,
            "sha256": checksum(path),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(record, files))
