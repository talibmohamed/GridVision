"""Explicit pinned portable assets; no downloads or environment changes at import."""

import ctypes
import hashlib
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import yaml

from gridvision.captions.settings import output_path
from gridvision.config import load_config
from gridvision.data.common import write_json


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def settings(root, path="configs/captions-gguf.yaml"):
    root = Path(root).resolve()
    cfg = yaml.safe_load((root / path).read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "asset_root",
        "runtime_root",
        "result_root",
        "prompt",
        "seed",
        "context_tokens",
        "max_tokens",
        "image_min_tokens",
        "image_max_tokens",
        "image_longest_edge",
        "port",
        "runtime",
        "models",
    }
    if set(cfg) != required or cfg["schema_version"] != 1:
        raise ValueError("Invalid GGUF configuration")
    if cfg["seed"] != 42 or cfg["max_tokens"] != 128 or cfg["context_tokens"] != 2048:
        raise ValueError("This bounded benchmark requires the approved initial generation profile")
    foundation = load_config(root, "configs/captions-more-detailed-160.yaml")
    for key in ("runtime_root", "result_root", "asset_root"):
        cfg[key] = output_path(foundation, cfg[key])
    return cfg


def gpu_snapshot():
    result = (
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        .stdout.strip()
        .split(",")
    )
    return {
        "name": result[0].strip(),
        "driver": result[1].strip(),
        "total_mib": float(result[2]),
        "used_mib": float(result[3]),
        "free_mib": float(result[4]),
    }


def preflight(cfg, model):
    pair = cfg["models"][model]["files"]
    gpu = gpu_snapshot()
    disks = {
        str(p): shutil.disk_usage(p.anchor)._asdict()
        for p in (cfg["asset_root"], cfg["runtime_root"])
    }
    need = sum(f["bytes"] for f in pair)

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong)
            for name in (
                "total",
                "available",
                "page_total",
                "page_available",
                "virtual_total",
                "virtual_available",
                "extended_available",
            )
        ]

    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("Unable to inspect host memory")
    if memory.available < need + 2 * 2**30:
        raise ValueError("Insufficient available host memory for model staging")
    if shutil.disk_usage(cfg["asset_root"].anchor).free < need + 8 * 2**30:
        raise ValueError("Insufficient model disk space with 8 GiB reserve")
    if shutil.disk_usage(cfg["runtime_root"].anchor).free < 3 * 2**30 + 8 * 2**30:
        raise ValueError("Insufficient runtime/extraction disk space")
    # Planning lower bound only; actual vision buffers and peak must be measured.
    kv_mib = {"qwen3": 288, "qwen25": 72, "smol": 384}[model]
    minimum_mib = need / 2**20 + kv_mib + 800 + 512
    if gpu["free_mib"] < minimum_mib:
        raise ValueError("Insufficient current GPU headroom for the initial profile")
    return {
        "gpu": gpu,
        "disks": disks,
        "model_pair_bytes": need,
        "host_memory_total_bytes": memory.total,
        "host_memory_available_bytes": memory.available,
        "estimated_f16_kv_mib": kv_mib,
        "workspace_allowance_mib": 800,
        "required_free_headroom_mib": 512,
        "status": "static_only_not_cuda_verified",
    }


def acquire(item, url, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / item["name"]
    if path.exists():
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Existing asset checksum mismatch: {path.name}")
        return path
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading pinned asset {path.name} ({item['bytes']} bytes)", flush=True)
    subprocess.run(
        [
            "curl.exe",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "2",
            "--continue-at",
            "-",
            "--output",
            str(temporary),
            url,
        ],
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if temporary.stat().st_size != item["bytes"] or sha256(temporary) != item["sha256"]:
        raise ValueError(f"Downloaded asset checksum mismatch: {path.name}")
    temporary.replace(path)
    print(f"Verified {path.name}", flush=True)
    return path


def local_assets(cfg, model):
    directory = cfg["asset_root"] / model
    paths = [directory / f["name"] for f in cfg["models"][model]["files"]]
    if not all(p.is_file() for p in paths):
        raise ValueError("Missing local GGUF assets; run explicit prepare first")
    exe = cfg["runtime_root"] / "llama-server.exe"
    if not exe.is_file():
        raise ValueError("Missing portable llama-server.exe")
    record = json.loads((cfg["result_root"] / model / "assets.json").read_text())
    if record["model"] != cfg["models"][model]:
        raise ValueError("Asset manifest differs from pinned configuration")
    for path, spec in zip(paths, record["model"]["files"], strict=True):
        if path.stat().st_size != spec["bytes"] or sha256(path) != spec["sha256"]:
            raise ValueError("Local GGUF content differs from verified assets")
    if any(sha256(cfg["runtime_root"] / n) != digest for n, digest in record["binaries"].items()):
        raise ValueError("Portable runtime bytes changed after preparation")
    return exe, paths


def prepare(cfg, model):
    start = time.perf_counter()
    report = preflight(cfg, model)
    target = cfg["result_root"] / model
    write_json(target / "preflight.json", report)
    archives = cfg["runtime_root"].parent / "archives"
    runtime_verified = False
    for existing in cfg["result_root"].glob("*/assets.json"):
        prior = json.loads(existing.read_text())
        if prior["runtime"] == cfg["runtime"] and all(
            (cfg["runtime_root"] / n).is_file() and sha256(cfg["runtime_root"] / n) == digest
            for n, digest in prior["binaries"].items()
        ):
            runtime_verified = True
            break
    for item in cfg["runtime"]["files"]:
        url = (
            "https://github.com/ggml-org/llama.cpp/releases/download/"
            f"{cfg['runtime']['tag']}/{item['name']}"
        )
        path = acquire(item, url, archives)
        if runtime_verified:
            continue
        cfg["runtime_root"].mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as archive:
            if any(
                not (cfg["runtime_root"] / n)
                .resolve()
                .is_relative_to(cfg["runtime_root"].resolve())
                for n in archive.namelist()
            ):
                raise ValueError("Invalid portable archive member")
            archive.extractall(cfg["runtime_root"])
    spec = cfg["models"][model]
    for item in spec["files"]:
        url = (
            f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/"
            f"{item['name']}?download=true"
        )
        acquire(item, url, cfg["asset_root"] / model)
    version = subprocess.run(
        [str(cfg["runtime_root"] / "llama-server.exe"), "--version"],
        capture_output=True,
        text=True,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    binaries = {p.name: sha256(p) for p in cfg["runtime_root"].glob("*") if p.is_file()}
    record = {
        "model": spec,
        "runtime": cfg["runtime"],
        "runtime_version_stdout": version.stdout,
        "runtime_version_stderr": version.stderr,
        "binaries": binaries,
        "license": "Apache-2.0 models; MIT llama.cpp; NVIDIA runtime terms",
        "prepare_seconds": time.perf_counter() - start,
    }
    write_json(target / "assets.json", record)
    # Explicit model card/license references; no model code is executed from the Hub.
    for name in ("README.md",):
        url = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/{name}"
        subprocess.run(
            [
                "curl.exe",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--output",
                str(target / name),
                url,
            ],
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    return record


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "prepare"))
    parser.add_argument("--model", choices=("qwen3", "qwen25", "smol"), required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    configuration = settings(args.root)
    result = (
        prepare(configuration, args.model)
        if args.stage == "prepare"
        else preflight(configuration, args.model)
    )
    print(json.dumps(result, indent=2, default=str), flush=True)
