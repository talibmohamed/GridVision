"""Local environment inspection and an optional real CUDA execution check."""

import importlib.metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import torchvision

PACKAGES = (
    "gridvision",
    "torch",
    "torchvision",
    "numpy",
    "pillow",
    "scikit-learn",
    "optuna",
    "tensorboard",
    "pyyaml",
    "pytest",
    "ruff",
)


def command_output(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment_report(project_root: Path, require_cuda: bool = False) -> dict:
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    uv = shutil.which("uv") or str(project_root / ".tools/bin/uv.exe")
    report = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "uv": command_output([uv, "--version"]),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda_build": torch.version.cuda,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_memory_bytes": None,
        "driver_version": command_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        ),
        "cuda_execution": "not_requested",
        "cuda_result": None,
        "error": None,
    }
    try:
        report["cuda_available"] = torch.cuda.is_available()
        if report["cuda_available"]:
            properties = torch.cuda.get_device_properties(0)
            report["gpu_name"] = properties.name
            report["gpu_memory_bytes"] = properties.total_memory
        if require_cuda:
            if not report["cuda_available"]:
                raise RuntimeError(
                    "CUDA unavailable: check the project interpreter, CUDA wheels, and driver"
                )
            values = torch.arange(16, dtype=torch.float32, device="cuda")
            result = (values * values).sum().item()
            torch.cuda.synchronize()
            if result != 1240.0:
                raise RuntimeError(f"CUDA calculation returned {result}; expected 1240.0")
            report["cuda_result"] = result
            report["cuda_execution"] = "passed"
    except (RuntimeError, AssertionError) as exc:
        report["error"] = str(exc)
        report["cuda_execution"] = "failed" if require_cuda else "unavailable"
    return report
