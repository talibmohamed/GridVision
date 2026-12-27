"""Recoverable pilot benchmarking and separately gated corpus generation."""

import json
import time
from pathlib import Path

import numpy as np

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.inference import Adapter
from gridvision.captions.pilot import load_pixels, read_pilot, source_data
from gridvision.captions.settings import paths
from gridvision.data.common import checksum, identity, read_rows, write_json, write_rows


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def implementation(config):
    return {
        "lock_sha256": checksum(config.project_root / "uv.lock"),
        "source_digest": identity(
            {p.name: checksum(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
        ),
    }


def run_batches(rows, size, generate, save):
    """Bounded OOM halving; a failed size is retried once at each smaller size."""
    results, events = [], []

    def batch(members):
        try:
            output = generate(members)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            events.append({"batch_size": len(members), "error": str(exc)})
            if len(members) == 1:
                output = [
                    {"sample_id": members[0]["sample_id"], "status": "failed", "error": str(exc)}
                ]
            else:
                midpoint = max(1, len(members) // 2)
                batch(members[:midpoint])
                batch(members[midpoint:])
                return
        save(output)
        results.extend(output)

    for start in range(0, len(rows), size):
        batch(rows[start : start + size])
    return results, events


def benchmark(config, name, run=None):
    import torch

    locations = paths(config)
    record, rows, pilot = read_pilot(config)
    cleaner = Cleaner.load(config.project_root / config.captioning.rules_file)
    destination = locations["work_dir"] / name
    destination.mkdir(parents=True, exist_ok=True)
    adapter = Adapter(config, name)
    profile = adapter.profile()
    profile.update(
        {
            "implementation": implementation(config),
            "seed": config.seed,
            "batch_policy": [1, 2, 4][: {1: 1, 2: 2, 4: 3}[config.captioning.max_batch_size]],
            "pilot_id": pilot["id"],
        }
    )
    profile_id = identity(profile)
    write_json(destination / "profile.json", {"id": profile_id, **profile})
    cache_dir = locations["work_dir"] / "raw-cache" / profile_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    measurements = []
    free, total = torch.cuda.mem_get_info()
    # Warm-up is explicitly separate from uncached probes and actual pilot generation.
    adapter.generate([load_pixels(config, record, rows[0])])

    def generate(members, phase):
        torch.cuda.synchronize()
        started = time.perf_counter()
        images = [load_pixels(config, record, row) for row in members]
        torch.cuda.reset_peak_memory_stats()
        raw, decoded, metrics = adapter.generate(images)
        torch.cuda.synchronize()
        timing = {
            **metrics,
            "phase": phase,
            "batch_size": len(members),
            "end_to_end_seconds": time.perf_counter() - started,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "sample_ids": [r["sample_id"] for r in members],
        }
        measurements.append(timing)
        return [
            {
                "sample_id": row["sample_id"],
                "crop_sha256": row["crop_sha256"],
                "raw_caption": text,
                "raw_model_output": output,
                "status": "success",
                "profile_id": profile_id,
                "effective_batch_size": len(members),
                "output_tokens": tokens,
            }
            for row, text, output, tokens in zip(
                members, raw, decoded, metrics["output_tokens"], strict=True
            )
        ]

    probes = []
    # Common fixed subset gives comparable batch-1 and 2/4 throughput observations.
    for size in profile["batch_policy"]:
        try:
            probe_measurements_start = len(measurements)
            for start in range(0, min(12, len(rows)), size):
                generate(rows[start : start + size], f"probe-{size}")
            measured = measurements[probe_measurements_start:]
            seconds = sum(m["end_to_end_seconds"] for m in measured)
            peak = max(m["peak_reserved_mib"] for m in measured)
            probes.append(
                {
                    "batch_size": size,
                    "status": "success",
                    "images_per_second": sum(m["batch_size"] for m in measured) / seconds,
                    "peak_reserved_mib": peak,
                    "headroom_mib": free / 2**20
                    - max(m["peak_allocated_mib"] for m in measured)
                    + sum(p.numel() * p.element_size() for p in adapter.model.parameters()) / 2**20,
                }
            )
        except torch.cuda.OutOfMemoryError as exc:
            probes.append({"batch_size": size, "status": "oom", "error": str(exc)})
            torch.cuda.empty_cache()
            break
    usable = [p for p in probes if p["status"] == "success" and p["headroom_mib"] >= 256]
    if not usable:
        raise RuntimeError("No stable batch with 256 MiB measured headroom")
    chosen = max(usable, key=lambda p: p["images_per_second"])["batch_size"]
    cached, pending = {}, []
    for row in rows:
        key = identity([row["crop_sha256"], profile_id])
        path = cache_dir / f"{key}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if (
                saved.get("status") == "success"
                and saved["crop_sha256"] == row["crop_sha256"]
                and saved["profile_id"] == profile_id
            ):
                cached[row["sample_id"]] = {**saved, "sample_id": row["sample_id"]}
                continue
        pending.append(row)

    def save(output):
        for item in output:
            if item["status"] == "success":
                key = identity([item["crop_sha256"], profile_id])
                atomic_json(cache_dir / f"{key}.json", item)

    generated, oom = run_batches(pending, chosen, lambda batch: generate(batch, "pilot"), save)
    lookup = {**cached, **{r["sample_id"]: r for r in generated}}
    final = []
    for row in rows:
        value = {**row, **lookup[row["sample_id"]], "model": name, "source_release": record["id"]}
        if value["status"] == "success":
            value.update(cleaner.clean(value["raw_caption"]))
        final.append(value)
    write_rows(destination / "captions.jsonl", final)
    write_rows(destination / "measurements.jsonl", measurements)
    measured = [m for m in measurements if m["phase"] == "pilot"]
    success = sum(r["status"] == "success" for r in final)
    seconds = sum(m["end_to_end_seconds"] for m in measured)
    result = {
        "model": name,
        "profile_id": profile_id,
        "pilot_id": pilot["id"],
        "requested": len(rows),
        "success": success,
        "cache_hits": len(cached),
        "load_seconds": adapter.load_seconds,
        "stable_batch_size": chosen,
        "probes": probes,
        "uncached_pilot_images": sum(m["batch_size"] for m in measured),
        "uncached_pilot_seconds": seconds,
        "images_per_second": sum(m["batch_size"] for m in measured) / seconds if seconds else None,
        "generation_seconds": sum(m["generation_seconds"] for m in measured),
        "median_batch_seconds": float(np.median([m["end_to_end_seconds"] for m in measured]))
        if measured
        else None,
        "p95_batch_seconds": float(np.percentile([m["end_to_end_seconds"] for m in measured], 95))
        if measured
        else None,
        "peak_allocated_mib": max(m["peak_allocated_mib"] for m in measurements),
        "peak_reserved_mib": max(m["peak_reserved_mib"] for m in measurements),
        "gpu_total_mib": total / 2**20,
        "gpu_free_after_load_mib": free / 2**20,
        "oom_events": oom,
        "status": "benchmarked" if success == len(rows) else "partial",
    }
    write_json(destination / "benchmark.json", result)
    if run:
        run.metadata["caption_benchmark"] = result
        run.writer.add_scalar(
            f"captions/{name}/peak_allocated_mib", result["peak_allocated_mib"], 0
        )
        if result["images_per_second"]:
            run.writer.add_scalar(
                f"captions/{name}/images_per_second", result["images_per_second"], 0
            )
    print(json.dumps(result, indent=2), flush=True)
    return result


def current_selection(config, model):
    location = paths(config)["work_dir"] / model
    profile = json.loads((location / "profile.json").read_text())
    cleaner = Cleaner.load(config.project_root / config.captioning.rules_file)
    from gridvision.captions.inference import generation_options
    from gridvision.captions.settings import QWEN_PROMPT

    expected_prompt = (
        ""
        if model == "blip-base"
        else QWEN_PROMPT
        if model == "qwen-3b"
        else config.captioning.task
    )
    if (
        profile["generation"] != generation_options(config.captioning)
        or profile["prompt"] != expected_prompt
        or profile["seed"] != config.seed
    ):
        raise ValueError("Caption settings differ from measured profile before image decode")
    registry = json.loads((paths(config)["manifest_dir"] / "assets.json").read_text())
    if registry[model]["revision"] != profile["revision"]:
        raise ValueError("Pinned model revision differs from measured profile")
    return {
        "source_release": source_data(config)[0]["id"],
        "profile": profile,
        "rules_digest": cleaner.digest,
        "environment": implementation(config),
    }


def freeze(config, selection_path):
    selection = json.loads(selection_path.read_text())
    if selection.get("accepted_by") != "user" or not selection.get("acceptance_reference"):
        raise ValueError("An agent recommendation is not user acceptance")
    expected = current_selection(config, selection["model"])
    if selection.get("frozen_policy") != expected:
        raise ValueError("Selection policy differs from current assets/settings/environment")
    result = {**selection, "id": identity(expected), "status": "frozen"}
    path = paths(config)["manifest_dir"] / "selection.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError("Frozen selection exists; use a new caption release directory")
    write_json(path, result)
    return result


def authorized_selection(config, execution_scope):
    path = paths(config)["manifest_dir"] / "selection.json"
    if not path.exists():
        raise ValueError("Full/test generation requires an accepted frozen selection")
    selection = json.loads(path.read_text())
    if execution_scope not in ("development", "all") or not selection.get(
        "full_generation_authorized"
    ):
        raise ValueError("Explicit full-generation authorization is required")
    if selection["frozen_policy"] != current_selection(config, selection["model"]):
        raise ValueError("Frozen caption policy mismatch before image decode")
    return selection


def validate_rows(expected, captions, cleaner, policy_id):
    if len(captions) != len(expected) or len({r["sample_id"] for r in captions}) != len(captions):
        raise ValueError("Incomplete or duplicate caption coverage")
    lookup = {r["sample_id"]: r for r in expected}
    for row in captions:
        if row.get("profile_id") != policy_id or row.get("status") != "success":
            raise ValueError("Mixed-policy or failed caption")
        original = lookup.get(row["sample_id"])
        if original is None or any(
            row[k] != original[k] for k in ("group_id", "partition", "fold", "crop_sha256")
        ):
            raise ValueError("Stale or incompatible caption join")
        if row.get("profile_id") != policy_id or row.get("status") != "success":
            raise ValueError("Mixed-policy or failed caption")
        cleaned = cleaner.clean(row["raw_caption"])
        if cleaned["cleaned_caption"] != row["cleaned_caption"] or cleaned["quality_flags"]:
            raise ValueError("Unusable or non-reproducible cleaned caption")
    return {"valid": True, "samples": len(captions)}


def generate_corpus(config, execution_scope):
    """Real invocation is gated; tests can exercise this with a synthetic adapter."""
    selection = authorized_selection(config, execution_scope)
    record, samples = source_data(config)
    rows = [r for r in samples if execution_scope == "all" or r["partition"] == "development"]
    # Development first; test is permitted only with exact accepted frozen policy.
    rows.sort(key=lambda r: (r["partition"] != "development", r["sample_id"]))
    profile_id = selection["frozen_policy"]["profile"]["id"]
    destination = paths(config)["work_dir"] / "corpora" / selection["id"] / execution_scope
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = destination / "captions.jsonl"
    existing = read_rows(checkpoint) if checkpoint.exists() else []
    completed = {
        r["sample_id"]: r
        for r in existing
        if r.get("status") == "success" and r.get("profile_id") == profile_id
    }
    cleaner = Cleaner.load(config.project_root / config.captioning.rules_file)
    adapter = Adapter(config, selection["model"])

    def generate(members):
        raw, outputs, _ = adapter.generate([load_pixels(config, record, r) for r in members])
        return [
            {
                **row,
                **cleaner.clean(caption),
                "raw_model_output": output,
                "profile_id": profile_id,
                "source_release": record["id"],
                "status": "success",
            }
            for row, caption, output in zip(members, raw, outputs, strict=True)
        ]

    expected_lookup = {r["sample_id"]: r for r in rows}

    def save(output):
        for row in output:
            completed[row["sample_id"]] = {
                **expected_lookup[row["sample_id"]],
                **row,
                "profile_id": profile_id,
                "source_release": record["id"],
            }
        temporary = checkpoint.with_suffix(".tmp")
        write_rows(temporary, sorted(completed.values(), key=lambda r: r["sample_id"]))
        temporary.replace(checkpoint)

    pending = [r for r in rows if r["sample_id"] not in completed]
    run_batches(pending, config.captioning.max_batch_size, generate, save)
    try:
        result = validate_rows(rows, read_rows(checkpoint), cleaner, profile_id)
        for row in rows:
            load_pixels(config, record, row)  # Independent actual-crop checksum reload.
        source_data(config)  # Recheck source metadata before completion marker.
        result["status"] = "complete"
    except ValueError as exc:
        result = {
            "status": "partial",
            "reason": str(exc),
            "expected": len(rows),
            "saved": len(completed),
        }
    write_json(
        destination / "corpus.json",
        {**result, "selection_id": selection["id"], "source_release": record["id"]},
    )
    return result


def validate_pilot(config, model):
    """Independent read-only source/crop checks; results live only in caption outputs."""
    record, rows, _ = read_pilot(config)
    directory = paths(config)["work_dir"] / model
    captions = read_rows(directory / "captions.jsonl")
    profile = json.loads((directory / "profile.json").read_text())
    cleaner = Cleaner.load(config.project_root / config.captioning.rules_file)
    for row in rows:
        load_pixels(config, record, row)
    result = validate_rows(rows, captions, cleaner, profile["id"])
    result["source_release"] = record["id"]
    write_json(directory / "validation.json", result)
    return result


def validate_saved_corpus(config, execution_scope):
    selection = authorized_selection(config, execution_scope)
    record, samples = source_data(config)
    expected = [r for r in samples if execution_scope == "all" or r["partition"] == "development"]
    directory = paths(config)["work_dir"] / "corpora" / selection["id"] / execution_scope
    rows = read_rows(directory / "captions.jsonl")
    cleaner = Cleaner.load(config.project_root / config.captioning.rules_file)
    result = validate_rows(expected, rows, cleaner, selection["frozen_policy"]["profile"]["id"])
    for row in expected:
        load_pixels(config, record, row)
    source_data(config)
    write_json(directory / "validation.json", result)
    return result
