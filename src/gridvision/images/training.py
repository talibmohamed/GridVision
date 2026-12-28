"""Conventional PyTorch loops with epoch-boundary checkpoints."""

import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

from gridvision.data.common import checksum, identity
from gridvision.images.data import CropDataset, class_weights, fold_rows
from gridvision.images.models import (
    image_transforms,
    make_model,
    make_optimizer,
    set_stage,
    training_mode,
    weight_record,
)
from gridvision.reproducibility import seed_everything, seed_worker, seeded_generator


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def save_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def rng_state(generator):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader": generator.get_state(),
    }


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    generator.set_state(state["loader"].cpu())


def compatible_checkpoint(path, contract):
    # Only load trusted checkpoints produced by this local project.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["contract"] != contract:
        raise ValueError("Incompatible resume: model/fold/release/weights/recipe/code differ")
    return state


def scores(labels, predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(labels, predictions, labels=list(range(10)), average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
    }


def run_epoch(
    model,
    loader,
    weights,
    device,
    optimizer=None,
    scaler=None,
    logger=None,
    progress_batches=50,
    collect_probabilities=False,
):
    """One visible, ordinary batch loop; loss is aggregated by target weight."""
    training = optimizer is not None
    labels, predictions, probabilities = [], [], []
    loss_sum = weight_sum = 0.0
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for batch, (images, targets) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            precision = (
                torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else nullcontext()
            )
            with precision:
                logits = model(images)
                total_loss = F.cross_entropy(logits, targets, weight=weights, reduction="sum")
                denominator = weights[targets].sum()
                loss = total_loss / denominator
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if any(
                    p.grad is not None and not torch.isfinite(p.grad).all()
                    for p in model.parameters()
                ):
                    raise RuntimeError("Nonfinite gradient")
                scaler.step(optimizer)
                scaler.update()
        loss_sum += total_loss.detach().item()
        weight_sum += denominator.item()
        labels.extend(targets.cpu().tolist())
        predictions.extend(logits.detach().argmax(1).cpu().tolist())
        if collect_probabilities:
            probabilities.extend(logits.detach().float().softmax(1).cpu().tolist())
        if logger and (batch % progress_batches == 0 or batch == len(loader)):
            logger.info(
                "%s batch %s/%s loss=%.4f",
                "train" if training else "valid",
                batch,
                len(loader),
                loss_sum / weight_sum,
            )
    if device == "cuda":
        torch.cuda.synchronize()
    return (
        {
            "loss": loss_sum / weight_sum,
            **scores(labels, predictions),
            "seconds": time.perf_counter() - started,
        },
        labels,
        predictions,
        probabilities,
    )


def update_stopping(score, significant_best, bad_epochs, min_delta):
    if score > significant_best + min_delta:
        return score, 0
    return significant_best, bad_epochs + 1


def train_fold(
    config,
    run,
    name,
    fold,
    rows,
    artifacts,
    metadata_checksums,
    directory,
    batch_size,
    resume=False,
    smoke=False,
    stop_after=None,
):
    """Train one fresh fold, or resume its last completed epoch."""
    settings, device = config.images, config.device
    seed_everything(config.seed + fold, config.determinism)
    generator = seeded_generator(config.seed + fold)
    directory.mkdir(parents=True, exist_ok=True)
    model, weights_enum = make_model(name)
    weight_info = weight_record(weights_enum)
    model.to(device)
    training_transform, validation_transform = image_transforms(weights_enum)
    train_rows, valid_rows = fold_rows(rows, fold)
    if smoke:
        train_rows = [
            r for c in range(10) for r in [r for r in train_rows if r["class_id"] == c][:16]
        ]
        valid_rows = [
            r for c in range(10) for r in [r for r in valid_rows if r["class_id"] == c][:8]
        ]
    loader_args = {
        "batch_size": batch_size,
        "num_workers": 0,
        "pin_memory": device == "cuda",
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    train_loader = DataLoader(
        CropDataset(train_rows, artifacts, training_transform), shuffle=True, **loader_args
    )
    valid_loader = DataLoader(
        CropDataset(valid_rows, artifacts, validation_transform), shuffle=False, **loader_args
    )
    weights = class_weights(train_rows).to(device)
    source_files = sorted((config.project_root / "src/gridvision/images").glob("*.py"))
    contract = {
        "model": name,
        "fold": fold,
        "release": metadata_checksums,
        "recipe": settings.as_dict(),
        "batch_size": batch_size,
        "seed": config.seed + fold,
        "determinism": config.determinism,
        "device": device,
        "weights": weight_info,
        "smoke": smoke,
        "lock_sha256": checksum(config.project_root / "uv.lock"),
        "code": {p.name: checksum(p) for p in source_files},
        "train_ids": identity([r["sample_id"] for r in train_rows]),
        "valid_ids": identity([r["sample_id"] for r in valid_rows]),
    }
    last_path = directory / "last.pt"
    state = compatible_checkpoint(last_path, contract) if resume and last_path.exists() else None
    if last_path.exists() and not resume:
        raise ValueError("Existing fold checkpoint: request --resume or use a new output directory")
    history = state["history"] if state else []
    counts = (
        state["parameter_counts"]
        if state
        else {"total": sum(p.numel() for p in model.parameters())}
    )
    previous_run = state.get("run_directory") if state else None
    run.metadata["image_resume_from"] = previous_run
    atomic_json(
        directory / "config.json",
        {
            **contract,
            "class_order": list(range(10)),
            "class_weights": weights.tolist(),
            "run_directory": str(run.directory),
            "train_samples": len(train_rows),
            "validation_samples": len(valid_rows),
        },
    )
    completed_this_call = 0
    for stage_index, stage in enumerate(("head", "finetune")):
        if state and (
            state["stage_index"] > stage_index
            or (state["stage_index"] == stage_index and state["stage_done"])
        ):
            continue
        continuing = state is not None and state["stage_index"] == stage_index
        if continuing:
            model.load_state_dict(state["model"])
        elif stage == "finetune":
            head = compatible_checkpoint(directory / "best-head.pt", contract)
            model.load_state_dict(head["model"])
        set_stage(model, name, stage)
        counts[stage] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = make_optimizer(model, name, stage, settings)
        scaler = torch.amp.GradScaler(
            "cuda", enabled=device == "cuda", init_scale=settings.amp_init_scale
        )
        start_epoch, stage_best, significant_best, bad_epochs = 0, -1.0, -1.0, 0
        if continuing:
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            restore_rng(state["rng"], generator)
            start_epoch, stage_best = state["next_epoch"], state["stage_best"]
            significant_best, bad_epochs = state["significant_best"], state["bad_epochs"]
        epochs = settings.head_epochs if stage == "head" else settings.finetune_epochs
        epochs = 2 if smoke else epochs
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        frozen_before = (
            {
                key: p.detach().cpu().clone()
                for key, p in model.named_parameters()
                if not p.requires_grad
            }
            if smoke
            else {}
        )
        bn_before = (
            {
                key: value.cpu().clone()
                for key, value in model.state_dict().items()
                if "running_" in key or "num_batches_tracked" in key
            }
            if smoke
            else {}
        )
        for epoch in range(start_epoch, epochs):
            run.logger.info("%s fold=%s %s epoch=%s/%s", name, fold, stage, epoch + 1, epochs)
            training_mode(model, name, stage)
            training, *_ = run_epoch(
                model,
                train_loader,
                weights,
                device,
                optimizer,
                scaler,
                run.logger,
                settings.progress_batches,
            )
            model.eval()
            validation, *_ = run_epoch(
                model,
                valid_loader,
                weights,
                device,
                logger=run.logger,
                progress_batches=settings.progress_batches,
            )
            score = validation["macro_f1"]
            improved = score > stage_best
            stage_best = max(stage_best, score)
            significant_best, bad_epochs = update_stopping(
                score, significant_best, bad_epochs, settings.min_delta
            )
            memory = (
                {
                    "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                }
                if device == "cuda"
                else None
            )
            history.append(
                {
                    "stage": stage,
                    "epoch": epoch + 1,
                    "training": training,
                    "validation": validation,
                    "peak_memory": memory,
                }
            )
            stage_done = epoch + 1 == epochs or bad_epochs >= settings.patience
            state = {
                "contract": contract,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "stage_index": stage_index,
                "stage_done": stage_done,
                "next_epoch": epoch + 1,
                "stage_best": stage_best,
                "significant_best": significant_best,
                "bad_epochs": bad_epochs,
                "history": history,
                "rng": rng_state(generator),
                "parameter_counts": counts,
                "run_directory": str(run.directory),
            }
            save_checkpoint(last_path, state)
            if improved:
                save_checkpoint(directory / f"best-{stage}.pt", state)
            atomic_json(directory / "history.json", history)
            for phase, metrics in (("training", training), ("validation", validation)):
                for key in ("loss", "accuracy", "macro_f1", "balanced_accuracy"):
                    run.writer.add_scalar(
                        f"{name}/fold{fold}/{stage}/{phase}/{key}", metrics[key], epoch + 1
                    )
            run.writer.flush()
            run.logger.info(
                "EPOCH %s fold=%s %s %s loss=%.4f val_loss=%.4f macro_f1=%.4f seconds=%.1f",
                name,
                fold,
                stage,
                epoch + 1,
                training["loss"],
                validation["loss"],
                score,
                training["seconds"] + validation["seconds"],
            )
            if smoke:
                if any(
                    not torch.equal(p, dict(model.named_parameters())[key].cpu())
                    for key, p in frozen_before.items()
                ):
                    raise RuntimeError("Smoke changed frozen parameters")
                if any(
                    not torch.equal(p, model.state_dict()[key].cpu())
                    for key, p in bn_before.items()
                ):
                    raise RuntimeError("Smoke changed BatchNorm statistics")
                if not any(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.parameters()
                    if p.requires_grad
                ):
                    raise RuntimeError("Smoke found no trainable gradients")
            completed_this_call += 1
            if stop_after and completed_this_call >= stop_after:
                return {"status": "interrupted_for_smoke", "history": history}
            if stage_done:
                break
    # Keep the head model if fine-tuning did not improve its validation score.
    head = compatible_checkpoint(directory / "best-head.pt", contract)
    fine = compatible_checkpoint(directory / "best-finetune.pt", contract)
    selected_stage = "finetune" if fine["stage_best"] > head["stage_best"] else "head"
    selected = fine if selected_stage == "finetune" else head
    model.load_state_dict(selected["model"])
    model.eval()
    validation, labels, predictions, probabilities = run_epoch(
        model, valid_loader, weights, device, collect_probabilities=True
    )
    prediction_rows = [
        {
            "sample_id": row["sample_id"],
            "group_id": row["group_id"],
            "fold": fold,
            "label": label,
            "prediction": prediction,
            "probabilities": probability,
            "checkpoint": f"best-{selected_stage}.pt",
        }
        for row, label, prediction, probability in zip(
            valid_rows, labels, predictions, probabilities, strict=True
        )
    ]
    from gridvision.data.common import write_rows

    write_rows(directory / "predictions.jsonl", prediction_rows)
    result = {
        "status": "completed",
        "model": name,
        "fold": fold,
        "metrics": validation,
        "selected_stage": selected_stage,
        "selected_epoch": selected["next_epoch"],
        "checkpoint": f"best-{selected_stage}.pt",
        "parameter_counts": counts,
        "epochs": len(history),
        "training_validation_seconds": sum(
            h["training"]["seconds"] + h["validation"]["seconds"] for h in history
        ),
        "peak_memory": {
            key: max(h["peak_memory"][key] for h in history)
            for key in ("allocated_mib", "reserved_mib")
        }
        if device == "cuda"
        else None,
        "contract_id": identity(contract),
        "run_directory": str(run.directory),
    }
    atomic_json(directory / "result.json", result)
    return result
