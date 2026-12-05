"""Roboflow folder/mixed YOLO ingestion and deterministic target crops."""

import hashlib
import io
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from gridvision.data.common import identity
from gridvision.data.settings import DETECTION_LABELS, TEAMS, CurationSettings


def pixel_hash(image: Image.Image) -> str:
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def dhash(image: Image.Image) -> int:
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), "big")


def geometry(values: list[float], size: tuple[int, int], settings: CurationSettings):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite_geometry")
    if np.any(values < -settings.coordinate_tolerance) or np.any(
        values > 1 + settings.coordinate_tolerance
    ):
        raise ValueError("coordinate_out_of_range")
    flags = []
    if np.any(values < 0) or np.any(values > 1):
        flags.append("coordinate_repaired")
    repaired = np.clip(values, 0, 1)
    if len(values) == 4:
        cx, cy, width, height = repaired
        if width <= 0 or height <= 0:
            raise ValueError("degenerate_geometry")
        box = [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2]
        form = "box"
    elif len(values) >= 6 and len(values) % 2 == 0:
        points = repaired.reshape(-1, 2)
        area = (
            abs(
                np.dot(points[:, 0], np.roll(points[:, 1], 1))
                - np.dot(points[:, 1], np.roll(points[:, 0], 1))
            )
            / 2
        )
        if len(np.unique(points, axis=0)) < 3 or area <= 0:
            raise ValueError("degenerate_geometry")
        box = [*points.min(axis=0), *points.max(axis=0)]
        form = "polygon"
    else:
        raise ValueError("unsupported_geometry")
    clipped = np.clip(box, 0, 1)
    target_width, target_height = clipped[2] - clipped[0], clipped[3] - clipped[1]
    if target_width <= 0 or target_height <= 0:
        raise ValueError("empty_crop")
    area = target_width * target_height
    original_area = (box[2] - box[0]) * (box[3] - box[1])
    loss = max(0.0, 1 - area / original_area)
    width, height = size
    if min(target_width * width, target_height * height) < settings.min_side:
        flags.append("small_side")
    if area < settings.min_area_fraction:
        flags.append("small_area")
    if (
        min(
            clipped[0] * width,
            clipped[1] * height,
            (1 - clipped[2]) * width,
            (1 - clipped[3]) * height,
        )
        <= settings.boundary_pixels
    ):
        flags.append("boundary_contact")
    if loss > settings.max_clip_loss:
        flags.append("heavy_clipping")
    pad_x, pad_y = target_width * settings.padding, target_height * settings.padding
    crop = [
        max(0, math.floor(round((clipped[0] - pad_x) * width, 9))),
        max(0, math.floor(round((clipped[1] - pad_y) * height, 9))),
        min(width, math.ceil(round((clipped[2] + pad_x) * width, 9))),
        min(height, math.ceil(round((clipped[3] + pad_y) * height, 9))),
    ]
    return {
        "form": form,
        "original_geometry": values.tolist(),
        "repaired_geometry": repaired.tolist(),
        "box_normalized": clipped.tolist(),
        "box_unclipped": list(map(float, box)),
        "crop_xyxy": crop,
        "area_fraction": float(area),
        "clipping_loss": float(loss),
        "flags": flags,
    }


def source_records(roots, inventory):
    sources = []
    for root in roots:
        evidence = {}
        for path in sorted(root.iterdir()):
            if path.name.startswith("README") or path.name == "data.yaml":
                evidence[path.name] = {
                    "text": path.read_text(encoding="utf-8"),
                    "sha256": inventory[f"{root.name}/{path.name}"]["sha256"],
                }
        names = None
        if (root / "data.yaml").exists():
            names = yaml.safe_load((root / "data.yaml").read_text())["names"]
            if isinstance(names, dict):
                names = [names[i] for i in range(len(names))]
            if not set(DETECTION_LABELS).issubset(names):
                raise ValueError(f"Missing historical team names in {root}/data.yaml")
        sources.append(
            {
                "id": root.name,
                "format": "detection" if names else "folder",
                "declared_license": "CC BY 4.0"
                if any("CC BY 4.0" in e["text"] for e in evidence.values())
                else "unknown",
                "evidence": evidence,
                "class_names": names,
                "label_map": DETECTION_LABELS if names else {t: t for t in TEAMS},
            }
        )
    return sources


def load_decisions(path: Path) -> list[dict]:
    from gridvision.data.common import read_rows

    decisions = read_rows(path) if path.exists() else []
    seen = set()
    for decision in decisions:
        if decision.get("reviewer_type") not in ("human", "agent") or not decision.get("reason"):
            raise ValueError("Actual review records require reviewer_type (human/agent) and reason")
        key = (decision.get("kind"), decision.get("id"))
        if key in seen:
            raise ValueError(f"Conflicting/repeated decision: {key}")
        seen.add(key)
    return decisions


def ingest(config, inventory, sources, work: Path, decisions):
    settings = config.curation
    root_lookup = {r.name: r for r in config.raw_roots}
    source_lookup = {s["id"]: s for s in sources}
    jobs = [
        (s, path)
        for s in sources
        for path in sorted(root_lookup[s["id"]].rglob("*"))
        if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    ]
    crop_dir = work / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    target_decisions = {d["id"]: d for d in decisions if d.get("kind") == "target"}

    def process(job):
        source, path = job
        root = root_lookup[source["id"]]
        relative = path.relative_to(root).as_posix()
        raw_hash = inventory[f"{source['id']}/{relative}"]["sha256"]
        parent_id = identity([source["id"], relative, raw_hash])
        parent = {
            "id": parent_id,
            "source": source["id"],
            "path": relative,
            "original_split": relative.split("/")[0],
            "sha256": raw_hash,
            "stem": path.stem.split(".rf.")[0],
        }
        counts = Counter()
        issues, targets = [], []
        try:
            with Image.open(path) as original:
                if original.getexif().get(274, 1) != 1:
                    raise ValueError("nontrivial_orientation")
                original.load()
                image = original.convert("RGB")
            width, height = image.size
            parent.update(
                {
                    "size": [width, height],
                    "pixel_sha256": pixel_hash(image),
                    "hash_full": dhash(image),
                    "hash_center": dhash(
                        image.crop((width * 0.1, height * 0.1, width * 0.9, height * 0.9))
                    ),
                }
            )
        except (OSError, ValueError) as exc:
            parent["error"] = str(exc)
            counts["invalid_images"] += 1
            return parent, targets, dict(counts), [{"parent": parent_id, "reason": str(exc)}]
        annotations = []
        if source["format"] == "folder":
            label = path.parent.name
            if label not in TEAMS:
                issues.append({"parent": parent_id, "reason": "unknown_folder_label"})
            else:
                annotations.append((0, label, None, [0.5, 0.5, 1.0, 1.0], None))
        else:
            label_path = path.parent.parent / "labels" / f"{path.stem}.txt"
            label_relative = label_path.relative_to(root).as_posix()
            if not label_path.exists():
                counts["missing_labels"] += 1
            else:
                label_hash = inventory[f"{source['id']}/{label_relative}"]["sha256"]
                lines = label_path.read_text(encoding="utf-8").splitlines()
                if not lines:
                    counts["empty_labels"] += 1
                for row_index, line in enumerate(lines):
                    counts["annotation_rows"] += 1
                    try:
                        parts = line.split()
                        class_id = int(parts[0])
                        if not 0 <= class_id < len(source["class_names"]):
                            raise ValueError("unknown_annotation_class")
                        values = list(map(float, parts[1:]))
                        counts["box_rows" if len(values) == 4 else "polygon_rows"] += 1
                        original_label = source["class_names"][class_id]
                        team = DETECTION_LABELS.get(original_label)
                        if team is None:
                            counts["unrelated_annotation_rows"] += 1
                            continue
                        annotations.append(
                            (
                                row_index,
                                team,
                                original_label,
                                values,
                                {
                                    "path": label_relative,
                                    "sha256": label_hash,
                                    "class_id": class_id,
                                    "row": row_index,
                                },
                            )
                        )
                    except (ValueError, IndexError) as exc:
                        counts["malformed_rows"] += 1
                        issues.append({"parent": parent_id, "row": row_index, "reason": str(exc)})
        for row, team, original_label, values, reference in annotations:
            target_id = identity([parent_id, reference, row, values, team])
            target = {
                "target_id": target_id,
                "parent_id": parent_id,
                "source": source["id"],
                "source_path": relative,
                "original_split": parent["original_split"],
                "image_sha256": raw_hash,
                "annotation": reference,
                "original_label": original_label or team,
                "raw_geometry": list(values),
                "raw_team": team,
                "team": team,
                "class_id": TEAMS.index(team),
                "review_origin": "automated",
                "exclusion_reason": None,
            }
            decision = target_decisions.get(target_id)
            if decision:
                if decision.get("image_sha256") != raw_hash:
                    raise ValueError(f"Stale target review {target_id}")
                if decision["decision"] not in ("accept", "correct", "exclude", "unresolved"):
                    raise ValueError("Unknown target review decision")
                target["review_origin"] = decision["reviewer_type"]
                target["review"] = decision
                if decision["decision"] in ("exclude", "unresolved"):
                    target["exclusion_reason"] = "review_excluded"
                if decision.get("team"):
                    if decision["team"] not in TEAMS:
                        raise ValueError("Unknown corrected team")
                    target["team"] = decision["team"]
                    target["class_id"] = TEAMS.index(decision["team"])
                if "box_normalized" in decision:
                    a, b, c, d = decision["box_normalized"]
                    values = [(a + c) / 2, (b + d) / 2, c - a, d - b]
            try:
                target.update(geometry(values, image.size, settings))
                if source["format"] == "folder":
                    target["flags"].append("folder_label_sampled_qa")
                target["sample_id"] = identity(
                    [target_id, target["crop_xyxy"], target["team"], settings.padding, "rgb-png-v1"]
                )
                crop = image.crop(target["crop_xyxy"])
                buffer = io.BytesIO()
                crop.save(buffer, "PNG", compress_level=3)
                encoded = buffer.getvalue()
                target.update(
                    {
                        "crop_sha256": hashlib.sha256(encoded).hexdigest(),
                        "crop_pixel_sha256": pixel_hash(crop),
                        "hash_crop": dhash(crop),
                        "crop_file": f"crops/{target['sample_id']}.png",
                    }
                )
                destination = work / target["crop_file"]
                destination.write_bytes(encoded)
            except ValueError as exc:
                target.update(
                    {
                        "sample_id": identity([target_id, "invalid"]),
                        "exclusion_reason": str(exc),
                        "flags": [],
                    }
                )
            targets.append(target)
        for target in targets:
            if "crop_xyxy" not in target:
                continue
            a, b, c, d = target["crop_xyxy"]
            for other in targets:
                if (
                    other is target
                    or other["team"] == target["team"]
                    or "box_normalized" not in other
                ):
                    continue
                x1, y1, x2, y2 = other["box_normalized"]
                overlap = (
                    max(0, min(c, x2 * width) - max(a, x1 * width))
                    * max(0, min(d, y2 * height) - max(b, y1 * height))
                    / ((c - a) * (d - b))
                )
                if overlap > settings.other_team_fraction:
                    target["flags"].append("other_team_ambiguity")
                    break
        return parent, targets, dict(counts), issues

    parents, targets, stats, issues = [], [], Counter(), []
    with ThreadPoolExecutor(max_workers=settings.workers) as pool:
        for i, (parent, samples, counts, errors) in enumerate(pool.map(process, jobs)):
            parents.append(parent)
            targets.extend(samples)
            stats.update(counts)
            issues.extend(errors)
            if (i + 1) % 5000 == 0:
                print(f"Decoded {i + 1}/{len(jobs)} source images", flush=True)
    known = {t["target_id"] for t in targets}
    if target_decisions.keys() - known:
        raise ValueError("Review references unknown/stale target IDs")
    # Missing image partners are counted separately from empty annotation files.
    for source_id, root in root_lookup.items():
        if source_lookup[source_id]["format"] == "detection":
            for label in root.glob("*/labels/*.txt"):
                if not (label.parent.parent / "images" / f"{label.stem}.jpg").exists():
                    stats["orphan_labels"] += 1
    return (
        sorted(parents, key=lambda x: x["id"]),
        sorted(targets, key=lambda x: x["target_id"]),
        dict(stats),
        issues,
    )
