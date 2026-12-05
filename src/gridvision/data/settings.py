"""Typed curation defaults and historical labels."""

import math
from dataclasses import asdict, dataclass, fields

TEAMS = (
    "alfaromeo",
    "alphatauri",
    "alpine",
    "astonmartin",
    "ferrari",
    "haas",
    "mclaren",
    "mercedes",
    "redbull",
    "williams",
)
DETECTION_LABELS = {
    "Alfa Romeo Racing": "alfaromeo",
    "Alpha Tauri": "alphatauri",
    "Alpine F1 Team": "alpine",
    "Aston Martin F1 car": "astonmartin",
    "Ferrari": "ferrari",
    "Haas F1 Team": "haas",
    "Mclaren": "mclaren",
    "Mercedes": "mercedes",
    "Redbull": "redbull",
    "Williams Racing": "williams",
}


@dataclass(frozen=True)
class CurationSettings:
    work_dir: str = "data/interim/curation"
    processed_root: str = "data/processed"
    manifest_root: str = "data/manifests"
    review_file: str = "data/reviews/curation.jsonl"
    coordinate_tolerance: float = 0.005
    padding: float = 0.05
    min_side: int = 64
    min_area_fraction: float = 0.01
    boundary_pixels: int = 1
    max_clip_loss: float = 0.10
    other_team_fraction: float = 0.10
    hash_distance: int = 5
    qa_per_class_source: int = 10
    max_group_parents: int = 100
    min_class_groups: int = 30
    min_partition_groups: int = 5
    test_fraction: float = 0.20
    test_tolerance: float = 0.05
    workers: int = 8

    @classmethod
    def from_dict(cls, data: dict):
        if not isinstance(data, dict):
            raise ValueError("curation must be a mapping")
        unknown = data.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown curation fields: {sorted(unknown)}")
        defaults = cls()
        for key, value in data.items():
            default = getattr(defaults, key)
            if isinstance(default, str):
                valid = isinstance(value, str) and bool(value)
            elif type(default) is int:
                valid = type(value) is int and value >= (0 if key == "hash_distance" else 1)
            else:
                valid = type(value) in (float, int) and math.isfinite(value) and 0 <= value < 1
            if not valid:
                raise ValueError(f"Invalid curation.{key}: {value!r}")
        result = cls(**data)
        if not 0 < result.test_fraction < 1 or result.hash_distance > 16:
            raise ValueError("Invalid curation test_fraction or hash_distance")
        if result.workers > 32:
            raise ValueError("curation.workers must be at most 32")
        return result

    def as_dict(self):
        return asdict(self)

    def semantic_dict(self):
        return {
            k: v
            for k, v in asdict(self).items()
            if k not in {"work_dir", "processed_root", "manifest_root", "review_file", "workers"}
        }
