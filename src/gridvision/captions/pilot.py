"""Development-only pilot selection with group isolation and source integrity."""

import json
from collections import Counter, defaultdict

from PIL import Image, ImageDraw, ImageFont

from gridvision.captions.settings import paths
from gridvision.data.common import checksum, identity, read_rows, write_json, write_rows


def source_data(config):
    root = config.project_root / config.captioning.release_dir
    record = json.loads((root / "release.json").read_text())
    if record["status"] != "validated" or record["id"] != identity(record["inputs"]):
        raise ValueError("Captioning requires a validated dataset release")
    for path, digest in record["file_checksums"].items():
        if checksum(config.project_root / path) != digest:
            raise ValueError(f"Source release checksum mismatch: {path}")
    samples = read_rows(root / "samples.jsonl")
    return record, samples


def ensure_development(rows):
    if any(row["partition"] != "development" for row in rows):
        raise ValueError("Pilot contains a held-out test sample; refusing before decode")


def choose_pilot(samples, targets, per_stratum, seed):
    buckets = defaultdict(list)
    for sample in samples:
        if sample["partition"] == "development":
            buckets[(sample["team"], sample["source"])].append(sample)
    if len(buckets) != 20:
        raise ValueError("Pilot requires all ten teams and both sources")
    used, selected = set(), []
    for key in sorted(buckets):
        covered = set()
        for _ in range(per_stratum):
            eligible = [r for r in buckets[key] if r["group_id"] not in used]
            if not eligible:
                raise ValueError(f"Distinct-group pilot quota infeasible: {key}")

            def features(row):
                target = targets.get(row["target_id"], {})
                a, b, c, d = row["crop_xyxy"]
                ratio = (c - a) / (d - b)
                return {
                    f"fold:{row['fold']}",
                    "small" if min(c - a, d - b) < 64 else "normal-size",
                    "tall" if ratio < 0.75 else "wide" if ratio > 2.5 else "regular",
                    *target.get("flags", []),
                }

            row = min(
                eligible,
                key=lambda r: (-len(features(r) - covered), identity([seed, r["sample_id"]])),
            )
            selected.append(
                {**row, "selection_features": sorted(features(row)), "domain": "unknown"}
            )
            covered.update(features(row))
            used.add(row["group_id"])
    ensure_development(selected)
    return sorted(selected, key=lambda r: (r["team"], r["source"], r["sample_id"]))


def clean_pixels(path):
    """Reconstruct pixels to discard filename, EXIF, comments and PIL info fields."""
    with Image.open(path) as original:
        image = original.convert("RGB")
        return Image.frombytes("RGB", image.size, image.tobytes())


def load_pixels(config, record, row):
    path = config.project_root / record["artifact_root"] / row["crop_file"]
    if checksum(path) != row["crop_sha256"]:
        raise ValueError(f"Crop checksum mismatch: {row['sample_id']}")
    return clean_pixels(path)


def pilot_sheets(config, record, rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=13)
    for start in range(0, len(rows), 20):
        sheet = Image.new("RGB", (1400, 1300), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(rows[start : start + 20]):
            image = load_pixels(config, record, row)
            image.thumbnail((340, 200))
            x, y = (i % 4) * 350, (i // 4) * 260
            sheet.paste(image, (x, y))
            draw.text(
                (x + 3, y + 203),
                f"{start + i + 1} {row['team']} / "
                f"{'folder' if 'folder' in row['source'] else 'detection'}\n"
                f"{row['sample_id'][:16]} | fold {row['fold']}\n"
                f"{','.join(row['selection_features'])[:45]}",
                font=font,
                fill="black",
            )
        sheet.save(directory / f"{start // 20 + 1:02}.jpg", quality=90)


def create_pilot(config):
    locations = paths(config)
    record, samples = source_data(config)
    targets = {
        t["target_id"]: t
        for t in read_rows(config.project_root / record["artifact_root"] / "targets.jsonl")
    }
    selected = choose_pilot(samples, targets, config.captioning.per_stratum, config.seed)
    manifest = locations["manifest_dir"] / "pilot.jsonl"
    if manifest.exists() and read_rows(manifest) != selected:
        raise ValueError("Existing pilot differs; choose a separate caption manifest directory")
    write_rows(manifest, selected)
    metadata = {
        "id": identity(selected),
        "source_release": record["id"],
        "seed": config.seed,
        "samples": len(selected),
        "groups": len({s["group_id"] for s in selected}),
        "by_team": dict(Counter(r["team"] for r in selected)),
        "by_source": dict(Counter(r["source"] for r in selected)),
        "by_fold": dict(Counter(r["fold"] for r in selected)),
        "features": dict(Counter(f for r in selected for f in r["selection_features"])),
        "conditions": "Domain/viewpoint tags remain unknown until genuine visual QA.",
        "source_record_sha256": checksum(
            config.project_root / config.captioning.release_dir / "release.json"
        ),
    }
    write_json(locations["manifest_dir"] / "pilot.json", metadata)
    pilot_sheets(config, record, selected, locations["work_dir"] / "pilot-sheets")
    return metadata


def read_pilot(config):
    locations = paths(config)
    rows = read_rows(locations["manifest_dir"] / "pilot.jsonl")
    metadata = json.loads((locations["manifest_dir"] / "pilot.json").read_text())
    if metadata["id"] != identity(rows):
        raise ValueError("Frozen pilot digest mismatch")
    ensure_development(rows)
    record, samples = source_data(config)
    lookup = {s["sample_id"]: s for s in samples}
    if record["id"] != metadata["source_release"]:
        raise ValueError("Pilot release mismatch")
    for row in rows:
        for key, value in lookup[row["sample_id"]].items():
            if row[key] != value:
                raise ValueError(f"Pilot row differs from source: {row['sample_id']}")
    return record, rows, metadata
