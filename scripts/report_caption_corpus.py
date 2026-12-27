"""Summarize only measured accepted corpus evidence; no inference or policy search."""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from gridvision.captions.production import OUTPUT
from gridvision.data.common import read_rows, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    target = root / OUTPUT
    completion = json.loads((target / "completed.json").read_text())
    validation = json.loads((target / "corpus/validation.json").read_text())
    rows = read_rows(target / "corpus/captions.jsonl")
    attempts, measurements = [], []
    for folder in sorted((target / "corpus/attempts").iterdir()):
        run = json.loads((folder / "run.json").read_text())
        events = (
            read_rows(folder / "measurements.jsonl")
            if (folder / "measurements.jsonl").exists()
            else []
        )
        if (folder / "costs.json").exists():
            costs = json.loads((folder / "costs.json").read_text())
            costs["final_telemetry_complete"] = True
        else:
            interrupted = json.loads((folder / "interrupted.json").read_text())
            samples = (
                read_rows(folder / "gpu-samples.jsonl")
                if (folder / "gpu-samples.jsonl").exists()
                else []
            )
            costs = {
                "wall_seconds": None,
                "utc_completed": interrupted["utc"],
                "final_telemetry_complete": False,
                "interruption_reason": interrupted["reason"],
                "uncached_seconds": sum(e["seconds"] for e in events),
                "new_image_attempts": len(events),
                "errors": [],
                "gpu_baseline": None,
                "gpu_total_peak_mib": max((s["used_mib"] for s in samples), default=None),
                "gpu_minimum_free_mib": min((s["free_mib"] for s in samples), default=None),
                "elapsed_to_last_saved_request_seconds": (
                    datetime.fromisoformat(events[-1]["utc"])
                    - datetime.fromisoformat(run["started"])
                ).total_seconds()
                if events
                else None,
            }
        costs["started"] = run["started"]
        costs["attempt_id"] = folder.name
        costs["elapsed_including_cache_setup_seconds"] = (
            (
                datetime.fromisoformat(costs["utc_completed"])
                - datetime.fromisoformat(run["started"])
            ).total_seconds()
            if costs["final_telemetry_complete"]
            else None
        )
        attempts.append(costs)
        measurements.extend(events)
    new_ids = {m["sample_id"] for m in measurements}
    unique_new = len(new_ids)
    timed = sum(m["seconds"] for m in measurements)
    elapsed = (
        datetime.fromisoformat(attempts[-1]["utc_completed"])
        - datetime.fromisoformat(attempts[0]["started"])
    ).total_seconds()
    latencies = [m["seconds"] for m in measurements]
    before = json.loads((target / "resume-before.json").read_text())
    lookup = {r["sample_id"]: r for r in rows}
    import hashlib

    snapshots = [target / "resume-before.json"] + sorted(
        (target / "resumptions").glob("*/checkpoint-before.json")
    )
    resume_checks = []
    for path in snapshots:
        snapshot = json.loads(path.read_text())
        for name, digest in snapshot["cache_files"].items():
            if hashlib.sha256((target / "cache" / name).read_bytes()).hexdigest() != digest:
                raise ValueError("Pre-resume cache record changed")
        for sample, digest in snapshot["raw_caption_hashes"].items():
            if hashlib.sha256(lookup[sample]["raw_caption"].encode()).hexdigest() != digest:
                raise ValueError("Pre-resume raw caption changed")
        resume_checks.append(
            {
                "snapshot": path.relative_to(target).as_posix(),
                "preserved_content_records": len(snapshot["cache_files"]),
                "preserved_raw_captions": len(snapshot["raw_caption_hashes"]),
            }
        )
    summary = {
        "status": completion["status"],
        "samples": len(rows),
        "new_corpus_image_ids": unique_new,
        "new_image_attempts_including_retries": len(measurements),
        "same_policy_retries": sum(m["retry"] > 0 for m in measurements),
        "corpus_rows_reused_without_new_corpus_inference": len(rows) - unique_new,
        "uncached_request_seconds": timed,
        "uncached_images_per_second": unique_new / timed,
        "summed_active_attempt_wall_seconds": sum(a["wall_seconds"] for a in attempts)
        if all(a["wall_seconds"] is not None for a in attempts)
        else None,
        "measured_wall_seconds_complete_attempts": sum(a["wall_seconds"] or 0 for a in attempts),
        "interrupted_attempts_with_missing_final_telemetry": sum(
            not a["final_telemetry_complete"] for a in attempts
        ),
        "summed_attempt_elapsed_including_cache_setup_seconds": sum(
            a["elapsed_including_cache_setup_seconds"] or 0 for a in attempts
        ),
        "calendar_elapsed_including_user_pauses_seconds": elapsed,
        "latency_seconds": {
            "median": float(np.median(latencies)),
            "p95": float(np.percentile(latencies, 95)),
            "max": max(latencies),
        },
        "sampled_total_gpu_peak_mib": max(
            a["gpu_total_peak_mib"] for a in attempts if a["gpu_total_peak_mib"] is not None
        ),
        "minimum_sampled_free_gpu_mib": min(
            a["gpu_minimum_free_mib"] for a in attempts if a["gpu_minimum_free_mib"] is not None
        ),
        "gpu_peak_covers_all_attempts": all(a["gpu_total_peak_mib"] is not None for a in attempts),
        "per_attempt_gpu_increment_mib": [
            a["gpu_total_peak_mib"] - a["gpu_baseline"]["used_mib"]
            for a in attempts
            if a["gpu_baseline"] is not None and a["gpu_total_peak_mib"] is not None
        ],
        "attempts": attempts,
        "checkpoint_resume_preserved_cache_records": len(before["cache_files"]),
        "checkpoint_resume_preserved_sample_raw_captions": len(before["raw_caption_hashes"]),
        "resume_checks": resume_checks,
        "usable_proxy_samples": len(rows) - len(validation["unusable_ids"]),
        "semantic_perfect_caption_coverage": "not established; confirmation contains visual errors",
        "timing_definition": (
            "request time includes decode/HTTP/filter; excludes atomic cache writes and "
            "manifest checkpoints; active wall includes those plus load/warm-up"
        ),
        "test_used_for_selection": False,
    }
    write_json(target / "corpus/summary.json", summary)
    write_json(
        target / "resume-validation.json",
        {
            "passed": True,
            "preserved_content_records": len(before["cache_files"]),
            "preserved_raw_captions": len(before["raw_caption_hashes"]),
            "partial_checkpoint_was_not_claimed_complete": before["state"]["state"] == "partial",
            "snapshots": resume_checks,
        },
    )
    sys.path.insert(0, str(root / ".cache/plotting"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = target / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, field in zip(axes, ("raw_caption", "cleaned_caption"), strict=True):
        ax.hist([len(r[field].split()) for r in rows], bins=30, color="#3276a8", edgecolor="white")
        ax.set(xlabel="Whitespace word count", ylabel="Samples", title=field.replace("_", " "))
    fig.suptitle("Frozen Qwen3 corpus: automatic length diagnostics, no policy tuning")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(figures / f"caption-lengths.{extension}", dpi=180)
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k != "attempts"}, indent=2))


if __name__ == "__main__":
    main()
