"""Small validated YAML configuration; all paths are project-root relative."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from gridvision.captions.settings import CaptionSettings
from gridvision.data.settings import CurationSettings
from gridvision.images.settings import ImageSettings

RAW_ROOTS = (
    "data/raw/F1 Car Teams.v1i.folder",
    "data/raw/Formula One Car Detection.v3i.yolov8",
)


@dataclass(frozen=True)
class Config:
    project_root: Path
    raw_roots: tuple[Path, ...]
    run_root: Path
    schema_version: int = 1
    seed: int = 42
    device: str = "cuda"
    determinism: str = "relaxed"
    log_level: str = "INFO"
    curation: CurationSettings | None = None
    captioning: CaptionSettings | None = None
    images: ImageSettings | None = None

    def as_dict(self) -> dict:
        result = {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "device": self.device,
            "determinism": self.determinism,
            "raw_roots": [str(p) for p in self.raw_roots],
            "run_root": str(self.run_root),
            "log_level": self.log_level,
        }
        if self.curation is not None:
            result["curation"] = self.curation.as_dict()
        if self.captioning is not None:
            result["captioning"] = self.captioning.as_dict()
        if self.images is not None:
            result["images"] = self.images.as_dict()
        return result

    def output_path(self, path: str | Path) -> Path:
        output = (self.project_root / path).resolve()
        for raw in (self.project_root / "data/raw", *self.raw_roots):
            if output.is_relative_to(raw.resolve()):
                raise ValueError(f"Output destination is inside raw storage: {output}")
        return output


def load_config(project_root: str | Path, path: str | Path = "configs/default.yaml") -> Config:
    root = Path(project_root).resolve()
    source = root / path
    try:
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot load configuration {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Configuration {source} must be a YAML mapping")
    allowed = {
        "schema_version",
        "seed",
        "device",
        "determinism",
        "raw_roots",
        "run_root",
        "log_level",
        "curation",
        "captioning",
        "images",
    }
    if unknown := data.keys() - allowed:
        raise ValueError(f"Unknown configuration fields: {sorted(map(str, unknown))}")
    version = data.get("schema_version", 1)
    if type(version) is not int or version != 1:
        raise ValueError("schema_version must be integer 1")
    seed = data.get("seed", 42)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2^32-1]")
    for key, choices, default in (
        ("device", ("cpu", "cuda"), "cuda"),
        ("determinism", ("relaxed", "strict"), "relaxed"),
        ("log_level", ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"), "INFO"),
    ):
        if data.get(key, default) not in choices:
            raise ValueError(f"{key} must be one of {choices}")
    raw = data.get("raw_roots", list(RAW_ROOTS))
    if not isinstance(raw, list) or not raw or any(not isinstance(p, str) or not p for p in raw):
        raise ValueError("raw_roots must be a nonempty list of path strings")
    run = data.get("run_root", "runs")
    if not isinstance(run, str) or not run:
        raise ValueError("run_root must be a nonempty path string")
    config = Config(
        project_root=root,
        raw_roots=tuple((root / p).resolve() for p in raw),
        run_root=(root / run).resolve(),
        schema_version=version,
        seed=seed,
        device=data.get("device", "cuda"),
        determinism=data.get("determinism", "relaxed"),
        log_level=data.get("log_level", "INFO"),
        curation=CurationSettings.from_dict(data["curation"]) if "curation" in data else None,
        captioning=CaptionSettings.from_dict(data["captioning"]) if "captioning" in data else None,
        images=ImageSettings.from_dict(data["images"]) if "images" in data else None,
    )
    config.output_path(config.run_root)
    if config.curation is not None:
        for output in (
            config.curation.work_dir,
            config.curation.processed_root,
            config.curation.manifest_root,
        ):
            config.output_path(output)
    if config.captioning is not None:
        from gridvision.captions.settings import paths

        paths(config)
    if config.images is not None:
        output = config.output_path(config.images.output_dir)
        for protected in (root / "data", root / config.images.release_dir):
            if output.is_relative_to(protected.resolve()):
                raise ValueError("Image outputs cannot target dataset storage")
    return config
