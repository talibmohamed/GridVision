"""Local run records, standard Python logs, and TensorBoard lifecycle."""

import hashlib
import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from gridvision.config import Config
from gridvision.hardware import command_output, environment_report
from gridvision.reproducibility import seed_everything


def git_metadata(root: Path) -> dict:
    revision = command_output(["git", "-C", str(root), "rev-parse", "HEAD"])
    status = command_output(["git", "-C", str(root), "status", "--porcelain"])
    return {"revision": revision, "dirty": status != "" if status is not None else None}


@dataclass
class Run:
    directory: Path
    logger: logging.Logger
    writer: SummaryWriter
    metadata: dict


@contextmanager
def run_context(config: Config, arguments: list[str] | None = None):
    settings = seed_everything(config.seed, config.determinism)
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; run 'gridvision doctor --require-cuda'")
    report = environment_report(config.project_root)
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S.%fZ}-{uuid4()}"
    directory = config.output_path(config.run_root / run_id)
    directory.mkdir(parents=True, exist_ok=False)
    lock = config.project_root / "uv.lock"
    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "started_at": datetime.now(UTC).isoformat(),
        "finished_at": None,
        "status": "running",
        "project_root": str(config.project_root),
        "arguments": arguments or [],
        "reproducibility": settings,
        "environment": report,
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        "git": git_metadata(config.project_root),
    }
    (directory / "config.resolved.yaml").write_text(
        yaml.safe_dump(config.as_dict(), sort_keys=False), encoding="utf-8"
    )
    metadata_path = directory / "metadata.json"

    def save_metadata():
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    logger = logging.getLogger(f"gridvision.run.{run_id}")
    logger.setLevel(config.log_level)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = logging.FileHandler(directory / "run.log", encoding="utf-8")
    console_handler = logging.StreamHandler()
    for handler in (file_handler, console_handler):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    writer = None
    try:
        save_metadata()
        writer = SummaryWriter(str(directory / "tensorboard"))
        writer.add_text("run/config", yaml.safe_dump(config.as_dict()), 0)
        logger.info(
            "Run started: seed=%s device=%s policy=%s",
            config.seed,
            config.device,
            config.determinism,
        )
        yield Run(directory, logger, writer, metadata)
        metadata["status"] = "completed"
        logger.info("Run completed")
    except BaseException as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        logger.exception("Run failed")
        raise
    finally:
        metadata["finished_at"] = datetime.now(UTC).isoformat()
        try:
            if writer is not None:
                writer.close()
        finally:
            for handler in (file_handler, console_handler):
                handler.close()
                logger.removeHandler(handler)
            save_metadata()


def smoke(config: Config, arguments: list[str] | None = None) -> Path:
    """Exercise the runtime with synthetic tensors only; no model or dataset."""
    with run_context(config, arguments) as run:
        values = torch.arange(16, device=config.device, dtype=torch.float32)
        result = (values * values).sum().item()
        if config.device == "cuda":
            torch.cuda.synchronize()
        if result != 1240.0:
            raise RuntimeError(f"Synthetic calculation returned {result}; expected 1240.0")
        run.metadata["smoke"] = {"device": str(values.device), "result": result}
        run.writer.add_scalar("diagnostics/sum_of_squares", result, 0)
        run.logger.info("Synthetic sum of squares: %s on %s", result, values.device)
    return run.directory
