"""Summarize measured bounded GGUF runs and genuine reviews; never launches inference."""

import json
import statistics
from pathlib import Path

from gridvision.data.common import read_rows, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    result = root / "results/caption-gguf/62e1d06b50f79bb4a4dc311b"
    models = {}
    for name in ("qwen3", "qwen25", "smol"):
        folder = result / name / "screen"
        if not (folder / "benchmark.json").exists() or not (folder / "gate.json").exists():
            continue
        perf = json.loads((folder / "benchmark.json").read_text())
        quality = json.loads((folder / "gate.json").read_text())
        rows = read_rows(folder / "captions.jsonl")
        timings = read_rows(folder / "measurements.jsonl")
        seconds = sorted(x["seconds"] for x in timings if not x["cache_hit"])
        words = [len(x["cleaned_caption"].split()) for x in rows]
        token_counts = [x["response"]["usage"]["completion_tokens"] for x in rows]
        prompt_ms = [x["response"]["timings"]["prompt_ms"] for x in rows]
        generation_ms = [x["response"]["timings"]["predicted_ms"] for x in rows]
        models[name] = {
            "performance": perf,
            "quality": quality,
            "latency_seconds": {
                "median": statistics.median(seconds),
                "p95_nearest_rank": seconds[18],
                "min": min(seconds),
                "max": max(seconds),
            },
            "caption_words": {
                "min": min(words),
                "median": statistics.median(words),
                "mean": statistics.mean(words),
                "max": max(words),
            },
            "output_tokens": {
                "min": min(token_counts),
                "mean": statistics.mean(token_counts),
                "max": max(token_counts),
            },
            "truncated_outputs": sum(
                x["response"]["choices"][0]["finish_reason"] == "length" for x in rows
            ),
            "two_sentence_proxy": sum(x["sentence_count_proxy"] == 2 for x in rows),
            "server_prompt_eval_ms": sum(prompt_ms),
            "server_token_generation_ms": sum(generation_ms),
            "estimated_18099_minutes": 18099 / perf["uncached_images_per_second"] / 60,
            "revision": json.loads((result / name / "assets.json").read_text())["model"][
                "revision"
            ],
        }
    status = (
        "no_screen_winner"
        if len(models) == 3 and not any(x["quality"]["passed"] for x in models.values())
        else "screening_or_extension_pending"
    )
    output = {
        "status": status,
        "models": models,
        "confirmation_executed": False,
        "production_accepted": False,
        "full_generation_executed": False,
        "new_scored_captions": sum(x["performance"]["samples"] for x in models.values()),
        "explicit_image_warmups": len(models),
        "screen_groups": 20,
        "note": (
            "Difficult failure-enriched screen; throughput extrapolation is not an executed "
            "full run. NVIDIA sampled total/delta is not PyTorch allocator memory."
        ),
    }
    write_json(result / "summary.json", output)
    print(
        json.dumps(
            {
                name: {
                    "images_per_second": v["performance"]["uncached_images_per_second"],
                    "quality_gate": v["quality"]["passed"],
                    "full_minutes_projection": v["estimated_18099_minutes"],
                }
                for name, v in models.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
