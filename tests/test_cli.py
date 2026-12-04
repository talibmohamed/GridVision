import json
import os
import subprocess
import sys


def invoke(root, *arguments):
    return subprocess.run(
        [sys.executable, "-m", "gridvision", *arguments, "--project-root", str(root)],
        cwd=root.parent,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1"},
        text=True,
        capture_output=True,
        timeout=60,
    )


def test_installed_config_cli_from_outside_root(config_factory):
    config = config_factory()
    result = invoke(config.project_root, "config", "validate", "--config", "config.yaml")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["run_root"] == str(config.run_root)
    bad = invoke(config.project_root, "config", "validate", "--config", "missing.yaml")
    assert bad.returncode == 1
    assert not config.run_root.exists()


def test_cpu_cli_smoke_and_required_cuda_failure(config_factory):
    config = config_factory()
    result = invoke(config.project_root, "smoke", "--config", "config.yaml")
    assert result.returncode == 0, result.stderr
    assert "1240.0" in result.stderr
    result = invoke(
        config.project_root,
        "doctor",
        "--config",
        "config.yaml",
        "--require-cuda",
        "--json-output",
        "diagnostic.json",
    )
    assert result.returncode == 1
    report = json.loads((config.project_root / "diagnostic.json").read_text())
    assert report["cuda_execution"] == "failed"
