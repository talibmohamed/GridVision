"""Run only the frozen 1,000-row diagnostic through the two existing local models."""

import json
import time
from pathlib import Path

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.diagnostic import load_selected, qwen_clean, settings
from gridvision.captions.gguf import Monitor, Server, image_request, request
from gridvision.captions.gguf_assets import gpu_snapshot
from gridvision.captions.gguf_assets import settings as gguf_settings
from gridvision.captions.inference import Adapter
from gridvision.captions.pilot import load_pixels, source_data
from gridvision.captions.pipeline import atomic_json
from gridvision.config import load_config
from gridvision.data.common import checksum, identity, read_rows, write_json, write_rows


def run(cfg, model):
    rows = load_selected(cfg)  # Mandatory metadata-only boundary before decode.
    root = cfg["root"]
    target = cfg["output"] / model
    target.mkdir(parents=True, exist_ok=True)
    if (target / "generation.json").exists():
        completed = read_rows(target / "captions.jsonl")
        if len(completed) != len(rows) or {r["sample_id"] for r in completed} != {
            r["sample_id"] for r in rows
        }:
            raise ValueError("Completed diagnostic coverage differs; preserve evidence")
        print((target / "generation.json").read_text(), flush=True)
        return  # Preserve original measured costs; reporting never needs repeat inference.
    config = load_config(root, cfg["florence_config"])
    release, _ = source_data(config)
    qcfg = gguf_settings(root)
    old_dir = root / (
        cfg["gguf_results"] + "/qwen3/screen" if model == "qwen3" else cfg["florence_results"]
    )
    profile = json.loads((old_dir / "profile.json").read_text())
    originals = read_rows(old_dir / "captions.jsonl")
    old_cache = {r["crop_sha256"]: r for r in originals if r["status"] == "success"}
    rules = Cleaner.load(root / cfg["qwen_rules" if model == "qwen3" else "florence_rules"])
    write_json(
        target / "profile.json",
        {
            "generation_profile": profile,
            "semantic_profile_reuse": (
                "pinned assets/prompt/generation/native preprocessing unchanged"
            ),
            "runner_sha256": checksum(Path(__file__)),
            "lock_sha256": checksum(root / "uv.lock"),
            "rules_digest": rules.digest,
            "filter_version": cfg["qwen_filter_version"]
            if model == "qwen3"
            else rules.rules["version"],
        },
    )
    cache_dir = target / "cache"
    cache_dir.mkdir(exist_ok=True)
    pending, values, measurements = [], {}, []
    old_hits, resume_hits = 0, 0
    for row in rows:
        key = identity([row["crop_sha256"], profile["id"]])
        local = cache_dir / f"{key}.json"
        if local.exists():
            saved = json.loads(local.read_text())
            if saved["crop_sha256"] != row["crop_sha256"] or saved["profile_id"] != profile["id"]:
                raise ValueError("Incompatible diagnostic cache")
            if saved["status"] == "success":
                values[row["sample_id"]] = {**saved, "cache_origin": "diagnostic-resume"}
                resume_hits += 1
                continue
        if row["crop_sha256"] in old_cache:
            original = old_cache[row["crop_sha256"]]
            if original["profile_id"] != profile["id"]:
                raise ValueError("Old caption has incompatible generation profile")
            saved = {
                "crop_sha256": row["crop_sha256"],
                "raw_caption": original["raw_caption"],
                "profile_id": profile["id"],
                "status": "success",
                "cache_origin": str((old_dir / "captions.jsonl").relative_to(root)),
                "original_sample_id": original["sample_id"],
                "raw_model_output": original.get("raw_model_output"),
                "response": original.get("response"),
                "output_tokens": original.get("output_tokens"),
            }
            atomic_json(local, saved)
            values[row["sample_id"]] = saved
            old_hits += 1
        else:
            pending.append(row)

    def save_output():
        output = []
        for row in rows:
            if row["sample_id"] not in values:
                continue
            value = values[row["sample_id"]]
            cleaning = (
                qwen_clean(value["raw_caption"], rules)
                if model == "qwen3"
                else rules.clean(value["raw_caption"])
            )
            output.append({**row, **value, **cleaning})
        write_rows(target / "captions.jsonl", output)
        write_rows(target / "measurements.jsonl", measurements)
        return output

    save_output()
    baseline = gpu_snapshot()
    started = time.perf_counter()
    warmup_seconds, load_seconds = 0.0, 0.0
    max_allocated, max_reserved = 0.0, 0.0
    with Monitor() as monitor:
        if pending and model == "qwen3":
            with Server(qcfg, "qwen3", target) as server:
                load_seconds = server.load_seconds
                warm_start = time.perf_counter()
                warm = request(
                    qcfg["port"],
                    "/v1/chat/completions",
                    image_request(load_pixels(config, release, pending[0]), qcfg),
                )
                warmup_seconds = time.perf_counter() - warm_start
                write_json(
                    target / "warmup.json",
                    {"scored": False, "response": warm, "seconds": warmup_seconds},
                )
                for i, row in enumerate(pending):
                    begin = time.perf_counter()
                    try:
                        response = request(
                            qcfg["port"],
                            "/v1/chat/completions",
                            image_request(load_pixels(config, release, row), qcfg),
                        )
                        saved = {
                            "raw_caption": response["choices"][0]["message"]["content"],
                            "response": response,
                            "status": "success",
                            "output_tokens": response["usage"]["completion_tokens"],
                        }
                    except (OSError, ValueError, RuntimeError) as exc:
                        saved = {"status": "failed", "raw_caption": "", "error": str(exc)}
                    saved.update(
                        {
                            "crop_sha256": row["crop_sha256"],
                            "profile_id": profile["id"],
                            "cache_origin": "new-diagnostic-inference",
                        }
                    )
                    key = identity([row["crop_sha256"], profile["id"]])
                    atomic_json(cache_dir / f"{key}.json", saved)
                    values[row["sample_id"]] = saved
                    measurements.append(
                        {
                            "sample_ids": [row["sample_id"]],
                            "seconds": time.perf_counter() - begin,
                            "status": saved["status"],
                        }
                    )
                    if (i + 1) % 25 == 0 or i + 1 == len(pending):
                        save_output()
                        print(f"qwen3 {i + 1}/{len(pending)} newly processed", flush=True)
        elif pending:
            import torch

            torch.manual_seed(cfg["seed"])
            adapter = Adapter(config, "florence-large")
            actual = adapter.profile()
            for key, value in actual.items():
                if json.loads(json.dumps(value)) != profile[key]:
                    raise ValueError(f"Florence generation profile differs: {key}")
            load_seconds = adapter.load_seconds
            warm_start = time.perf_counter()
            adapter.generate([load_pixels(config, release, pending[0])])
            warmup_seconds = time.perf_counter() - warm_start
            write_json(target / "warmup.json", {"scored": False, "seconds": warmup_seconds})
            for start in range(0, len(pending), 4):
                members = pending[start : start + 4]
                begin = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
                try:
                    raw, decoded, metrics = adapter.generate(
                        [load_pixels(config, release, row) for row in members]
                    )
                    generated = [
                        {
                            "raw_caption": text,
                            "raw_model_output": output,
                            "output_tokens": tokens,
                            "status": "success",
                        }
                        for text, output, tokens in zip(
                            raw, decoded, metrics["output_tokens"], strict=True
                        )
                    ]
                except RuntimeError as exc:
                    generated = [
                        {"raw_caption": "", "status": "failed", "error": str(exc)} for _ in members
                    ]
                    metrics = {"error": str(exc)}
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - begin
                allocated = torch.cuda.max_memory_allocated() / 2**20
                reserved = torch.cuda.max_memory_reserved() / 2**20
                max_allocated, max_reserved = (
                    max(max_allocated, allocated),
                    max(max_reserved, reserved),
                )
                for row, saved in zip(members, generated, strict=True):
                    saved.update(
                        {
                            "crop_sha256": row["crop_sha256"],
                            "profile_id": profile["id"],
                            "cache_origin": "new-diagnostic-inference",
                        }
                    )
                    key = identity([row["crop_sha256"], profile["id"]])
                    atomic_json(cache_dir / f"{key}.json", saved)
                    values[row["sample_id"]] = saved
                measurements.append(
                    {
                        "sample_ids": [r["sample_id"] for r in members],
                        "seconds": elapsed,
                        "metrics": metrics,
                        "peak_allocated_mib": allocated,
                        "peak_reserved_mib": reserved,
                    }
                )
                if start % 40 == 0 or start + 4 >= len(pending):
                    save_output()
                    print(
                        f"florence {min(start + 4, len(pending))}/{len(pending)} newly processed",
                        flush=True,
                    )
            del adapter
            torch.cuda.empty_cache()
    final = save_output()
    seconds = sum(m["seconds"] for m in measurements)
    write_rows(target / "gpu-samples.jsonl", monitor.samples)
    result = {
        "model": model,
        "requested": len(rows),
        "rows": len(final),
        "success": sum(r["status"] == "success" for r in final),
        "failed": sum(r["status"] != "success" for r in final),
        "empty_cleaned": sum(not r["cleaned_caption"] for r in final),
        "flagged_cleaned": sum(bool(r["quality_flags"]) for r in final),
        "old_cache_hits": old_hits,
        "resume_hits": resume_hits,
        "new_requests_images": len(pending),
        "uncached_seconds": seconds,
        "uncached_images_per_second": len(pending) / seconds if seconds else None,
        "wall_seconds": time.perf_counter() - started,
        "load_seconds": load_seconds,
        "warmup_seconds": warmup_seconds,
        "real_image_warmups": int(bool(pending)),
        "gpu_baseline": baseline,
        "gpu_sampled_total_peak_mib": max(s["used_mib"] for s in monitor.samples),
        "gpu_minimum_free_mib": min(s["free_mib"] for s in monitor.samples),
        "gpu_sampling_interval_seconds": 0.5,
        "telemetry_errors": monitor.errors,
        "pytorch_peak_allocated_mib": max_allocated if model == "florence" else None,
        "pytorch_peak_reserved_mib": max_reserved if model == "florence" else None,
        "production_accepted": False,
    }
    write_json(target / "generation.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("qwen3", "florence"))
    args = parser.parse_args()
    run(settings(Path.cwd()), args.model)
