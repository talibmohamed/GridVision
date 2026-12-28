"""Small CLI orchestration: smoke, sequential training and saved-evidence reporting."""

import gc
import json
import os
import shutil
import time
from dataclasses import replace

import torch

from gridvision.data.common import checksum
from gridvision.images.data import load_development
from gridvision.images.models import NAMES
from gridvision.images.reporting import report
from gridvision.images.training import atomic_json, train_fold
from gridvision.runtime import run_context


def input_identity(config):
    return {
        "config": config.as_dict(),
        "lock": checksum(config.project_root / "uv.lock"),
        "code": {
            p.name: checksum(p)
            for p in sorted((config.project_root / "src/gridvision/images").glob("*.py"))
        },
    }


def disk_check(config):
    disk = shutil.disk_usage(config.project_root)
    # Six folds, last + two stage-best checkpoints, optimizer moments and atomic temp.
    # The upper-layer-only optimizer is smaller than a full-model optimizer.
    budget = 3 * 2**30
    reserve = 1 * 2**30
    result = {
        "free_bytes": disk.free,
        "planned_additional_budget_bytes": budget,
        "reserve_bytes": reserve,
        "sufficient": disk.free >= budget + reserve,
    }
    if not result["sufficient"]:
        raise RuntimeError(f"Insufficient disk: {disk.free / 2**30:.2f} GiB free; need 4 GiB")
    return result


def smoke(config, rows, artifacts, metadata_checksums):
    output = config.project_root / config.images.output_dir
    attempt_id = f"attempt-{time.time_ns()}"
    evidence = {
        "status": "running",
        "identity": input_identity(config),
        "disk_before": disk_check(config),
        "attempts": [],
    }
    atomic_json(output / "preflight.json", evidence)
    for batch in (32, 16, 8):
        attempt = {"batch_size": batch, "models": {}}
        evidence["attempts"].append(attempt)
        try:
            for name in NAMES:
                target = output / "smoke" / attempt_id / f"batch-{batch}" / name
                # Each run gets a normal environment/seed/log record.
                with run_context(config, ["images", "smoke", name, str(batch)]) as run:
                    run.logger.info("CUDA smoke %s batch=%s", name, batch)
                    result = train_fold(
                        config,
                        run,
                        name,
                        0,
                        rows,
                        artifacts,
                        metadata_checksums,
                        target,
                        batch,
                        smoke=True,
                        stop_after=1,
                    )
                with run_context(config, ["images", "smoke", "resume-head", name]) as run:
                    result = train_fold(
                        config,
                        run,
                        name,
                        0,
                        rows,
                        artifacts,
                        metadata_checksums,
                        target,
                        batch,
                        resume=True,
                        smoke=True,
                        stop_after=2,
                    )
                with run_context(config, ["images", "smoke", "resume-finetune", name]) as run:
                    result = train_fold(
                        config,
                        run,
                        name,
                        0,
                        rows,
                        artifacts,
                        metadata_checksums,
                        target,
                        batch,
                        resume=True,
                        smoke=True,
                    )
                history = json.loads((target / "history.json").read_text())
                # Extrapolate train and validation timings separately to the full fold.
                full_train = sum(r["fold"] != 0 for r in rows)
                full_valid = sum(r["fold"] == 0 for r in rows)
                cfg = json.loads((target / "config.json").read_text())
                estimate = {}
                for stage in ("head", "finetune"):
                    measured = [h for h in history if h["stage"] == stage]
                    estimate[stage] = sum(
                        h["training"]["seconds"] * full_train / cfg["train_samples"]
                        + h["validation"]["seconds"] * full_valid / cfg["validation_samples"]
                        for h in measured
                    ) / len(measured)
                attempt["models"][name] = {
                    "status": result["status"],
                    "parameter_counts": result["parameter_counts"],
                    "peak_memory": result["peak_memory"],
                    "estimated_full_fold_epoch_seconds": estimate,
                    "checkpoint_bytes": sum(p.stat().st_size for p in target.glob("*.pt")),
                    "head_and_finetune_resume_passed": True,
                }
                gc.collect()
                torch.cuda.empty_cache()
            evidence.update(
                status="passed",
                batch_size=batch,
                metadata_checksums=metadata_checksums,
                disk_after=disk_check(config),
            )
            evidence["estimated_max_training_seconds"] = 3 * sum(
                m["estimated_full_fold_epoch_seconds"]["head"] * config.images.head_epochs
                + m["estimated_full_fold_epoch_seconds"]["finetune"] * config.images.finetune_epochs
                for m in attempt["models"].values()
            )
            evidence["estimate_limitation"] = (
                "Small-subset extrapolation; excludes downloads/checkpoints; "
                "early stopping may shorten runs"
            )
            atomic_json(output / "preflight.json", evidence)
            print(json.dumps(evidence, indent=2), flush=True)
            return evidence
        except torch.cuda.OutOfMemoryError as exc:
            attempt["failure"] = str(exc)
            atomic_json(output / "preflight.json", evidence)
            gc.collect()
            torch.cuda.empty_cache()
        except BaseException as exc:
            evidence.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
            atomic_json(output / "preflight.json", evidence)
            raise
    evidence["status"] = "failed"
    atomic_json(output / "preflight.json", evidence)
    raise RuntimeError("Both models could not pass smoke with a common batch of 32, 16 or 8")


def execute(config, args):
    if config.images is None:
        raise ValueError("An images configuration is required")
    torch.set_num_threads(4)
    torch.hub.set_dir(str(config.project_root / "weights/torch"))
    os.environ.setdefault("MPLCONFIGDIR", str(config.project_root / "runs/image-matplotlib-cache"))
    if args.image_stage != "report" and (config.device != "cuda" or not torch.cuda.is_available()):
        raise RuntimeError("Image smoke/full training requires working CUDA; no CPU fallback")
    rows, artifacts, metadata_checksums = load_development(
        config, verify_crops=args.image_stage != "report"
    )
    output = config.output_path(config.images.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.image_stage == "smoke":
        return smoke(config, rows, artifacts, metadata_checksums)
    if args.image_stage == "report":
        result = report(config, rows, metadata_checksums)
        print(f"Report status: {result['status']}; selected={result['selected_model']}")
        return result
    gate = json.loads((output / "preflight.json").read_text())
    if gate["status"] != "passed" or gate["identity"] != input_identity(config):
        raise ValueError("A successful smoke with the exact current code/config/lock is required")
    disk = disk_check(config)
    index_path = output / "index.json"
    if index_path.exists() and not args.resume:
        raise ValueError("Benchmark exists: use --resume")
    index = (
        json.loads(index_path.read_text())
        if index_path.exists()
        else {
            "folds": {
                f"{name}/fold-{fold}": {"status": "pending"} for name in NAMES for fold in range(3)
            },
            "attempts": [],
        }
    )
    index.update(
        status="running", pid=os.getpid(), batch_size=gate["batch_size"], disk_prelaunch=disk
    )
    attempt = {"started_unix": time.time(), "pid": os.getpid()}
    index["attempts"].append(attempt)
    atomic_json(index_path, index)
    try:
        for name in NAMES:
            if args.model != "all" and name != args.model:
                continue
            for fold in range(3):
                if args.fold is not None and fold != args.fold:
                    continue
                key = f"{name}/fold-{fold}"
                target = output / name / f"fold-{fold}"
                if (
                    index["folds"][key]["status"] == "completed"
                    and (target / "result.json").exists()
                ):
                    continue
                index["folds"][key] = {"status": "running"}
                atomic_json(index_path, index)
                fold_config = replace(config, seed=config.seed)
                with run_context(fold_config, ["images", "train", key]) as run:
                    result = train_fold(
                        config,
                        run,
                        name,
                        fold,
                        rows,
                        artifacts,
                        metadata_checksums,
                        target,
                        gate["batch_size"],
                        resume=args.resume,
                    )
                index["folds"][key] = result
                atomic_json(index_path, index)
                print(
                    f"FOLD COMPLETED {key} macro-F1={result['metrics']['macro_f1']:.6f}", flush=True
                )
                gc.collect()
                torch.cuda.empty_cache()
        # Metadata-only recheck. Never use the full curation validator here.
        _, _, final_checksums = load_development(config, verify_crops=False)
        if final_checksums != metadata_checksums:
            raise ValueError("Frozen release metadata changed during training")
        summary = report(config, rows, final_checksums)
        index["status"] = summary["status"]
        attempt["finished_unix"] = time.time()
        attempt["wall_seconds"] = attempt["finished_unix"] - attempt["started_unix"]
        atomic_json(index_path, index)
        print(f"BENCHMARK {summary['status']} selected={summary['selected_model']}", flush=True)
        return summary
    except BaseException as exc:
        index.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        attempt["finished_unix"] = time.time()
        atomic_json(index_path, index)
        raise
