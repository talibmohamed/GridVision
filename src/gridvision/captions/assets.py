"""Explicit preparation pins immutable Hub snapshots; inference is offline."""

import json
import time

from gridvision.captions.settings import REPOSITORIES, paths
from gridvision.data.common import checksum, write_json


def prepare(config, model_name):
    from huggingface_hub import HfApi, snapshot_download

    locations = paths(config)
    registry_path = locations["manifest_dir"] / "assets.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    selected = list(REPOSITORIES)[:3] if model_name == "all" else [model_name]
    for name in selected:
        started = time.monotonic()
        repo = REPOSITORIES[name]
        revision = registry.get(name, {}).get("revision")
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        revision = info.sha
        if not revision or len(revision) != 40:
            raise ValueError("Hub did not resolve an immutable model revision")
        filenames = [f.rfilename for f in info.siblings]
        patterns = ["*.json", "*.txt", "*.model", "*.py", "README.md", "LICENSE*"]
        patterns += (
            ["*.safetensors"]
            if any(f.endswith(".safetensors") for f in filenames)
            else ["pytorch_model.bin"]
        )
        snapshot = snapshot_download(
            repo,
            revision=revision,
            cache_dir=locations["asset_dir"],
            allow_patterns=patterns,
            max_workers=4,
        )
        from pathlib import Path

        root = Path(snapshot)
        registry[name] = {
            "repository": repo,
            "revision": revision,
            "code_revision": revision,
            "files": {p.name: checksum(p) for p in sorted(root.glob("*")) if p.is_file()},
            "license": getattr(info.card_data, "license", None),
            "preparation_seconds": round(time.monotonic() - started, 3),
        }
        write_json(registry_path, registry)
        print(f"Prepared {name} at {revision}", flush=True)
    return registry


def local_asset(config, name):
    from huggingface_hub import snapshot_download

    locations = paths(config)
    registry_path = locations["manifest_dir"] / "assets.json"
    if not registry_path.exists():
        raise ValueError("Missing pinned assets; run captions prepare explicitly")
    record = json.loads(registry_path.read_text())[name]
    if len(record["revision"]) != 40:
        raise ValueError("Model revision must be an immutable SHA")
    try:
        snapshot = snapshot_download(
            record["repository"],
            revision=record["revision"],
            cache_dir=locations["asset_dir"],
            local_files_only=True,
        )
    except Exception as exc:
        raise ValueError("Pinned assets missing; run captions prepare explicitly") from exc
    return snapshot, record
