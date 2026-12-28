"""Frozen manifests and a plain development-only PyTorch dataset."""

import json
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from gridvision.data.common import checksum, read_rows
from gridvision.data.settings import TEAMS


def load_development(config, verify_crops=True):
    """Check metadata for all partitions; open crop bytes only for development."""
    root = config.project_root
    directory = root / config.images.release_dir
    release = json.loads((directory / "release.json").read_text())
    if release["id"] != config.images.release_id or release["status"] != "validated":
        raise ValueError("Incompatible frozen release")
    # These are metadata files, never test images. Avoid the full curation validator.
    metadata_checksums = {}
    for path in (directory / "release.json", *[root / p for p in release["file_checksums"]]):
        digest = checksum(path)
        key = path.relative_to(root).as_posix()
        if key in release["file_checksums"] and digest != release["file_checksums"][key]:
            raise ValueError(f"Stale release metadata: {key}")
        metadata_checksums[key] = digest
    rows = read_rows(directory / "samples.jsonl")
    validate_rows(rows)
    development = [r for r in rows if r["partition"] == "development"]
    artifacts = (root / release["artifact_root"]).resolve()
    if verify_crops:
        for row in development:
            path = (artifacts / row["crop_file"]).resolve()
            if not path.is_relative_to(artifacts) or checksum(path) != row["crop_sha256"]:
                raise ValueError(f"Missing/corrupt development crop: {row['sample_id']}")
    return development, artifacts, metadata_checksums


def validate_rows(rows):
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate sample IDs")
    locations = {
        key: defaultdict(set)
        for key in ("group_id", "parent_id", "crop_pixel_sha256", "image_sha256")
    }
    for row in rows:
        if row["team"] not in TEAMS or row["class_id"] != TEAMS.index(row["team"]):
            raise ValueError("Invalid class mapping")
        partition, fold = row["partition"], row["fold"]
        if not (
            (partition == "test" and fold is None)
            or (partition == "development" and type(fold) is int and fold in (0, 1, 2))
        ):
            raise ValueError("Invalid partition/fold")
        for key, mapping in locations.items():
            mapping[row[key]].add((partition, fold))
    if any(len(v) > 1 for mapping in locations.values() for v in mapping.values()):
        raise ValueError("Group/parent/duplicate leakage")
    for fold in range(3):
        train, valid = fold_rows(rows, fold)
        class_weights(train)
        class_weights(valid)


def fold_rows(rows, fold):
    if fold not in (0, 1, 2):
        raise ValueError("fold must be 0, 1 or 2")
    dev = [r for r in rows if r["partition"] == "development"]
    return [r for r in dev if r["fold"] != fold], [r for r in dev if r["fold"] == fold]


def class_weights(rows):
    counts = np.bincount([r["class_id"] for r in rows], minlength=10)
    if len(counts) != 10 or np.any(counts == 0):
        raise ValueError("Each fold must support all ten classes")
    return torch.tensor(len(rows) / (10 * counts), dtype=torch.float32)


class CropDataset(Dataset):
    def __init__(self, rows, artifact_root, transform):
        if any(r["partition"] != "development" for r in rows):
            raise ValueError("Held-out images are prohibited")
        self.rows, self.root, self.transform = rows, artifact_root.resolve(), transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.root / row["crop_file"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Crop path escapes release")
        with Image.open(path) as image:
            pixels = self.transform(image.convert("RGB"))
        return pixels, row["class_id"]
