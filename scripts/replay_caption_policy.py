"""One bounded uncached same-policy development replay after accepted corpus generation."""

import json
import time
from pathlib import Path

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.diagnostic import qwen_clean
from gridvision.captions.gguf import Server, image_request, request
from gridvision.captions.gguf_assets import settings
from gridvision.captions.pilot import load_pixels, source_data
from gridvision.captions.production import DIAGNOSTIC, OUTPUT, acceptance, checked_candidate
from gridvision.config import load_config
from gridvision.data.common import read_rows, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    candidate = checked_candidate(root)
    acceptance(root, candidate)
    target = root / OUTPUT / "development-replay"
    if (target / "replay.json").exists():
        raise ValueError("The bounded replay was already executed; preserve evidence")
    rows = read_rows(root / DIAGNOSTIC / "samples.jsonl")[:3]
    if any(r["partition"] != "development" for r in rows):
        raise ValueError("Replay must not use held-out images")
    baseline = {r["sample_id"]: r for r in read_rows(root / OUTPUT / "corpus/captions.jsonl")}
    cfg = settings(root)
    config = load_config(root, "configs/captions-more-detailed-160.yaml")
    release, _ = source_data(config)
    cleaner = Cleaner.load(root / OUTPUT / "identifier-rules.yaml")
    values = []
    with Server(cfg, "qwen3", target) as server:
        if server.props["chat_template"] != candidate["native_chat_template"]:
            raise ValueError("Frozen native template differs")
        warm_start = time.perf_counter()
        warm = request(
            cfg["port"],
            "/v1/chat/completions",
            image_request(load_pixels(config, release, rows[0]), cfg),
        )
        write_json(
            target / "warmup.json",
            {"scored": False, "response": warm, "seconds": time.perf_counter() - warm_start},
        )
        for row in rows:
            started = time.perf_counter()
            response = request(
                cfg["port"],
                "/v1/chat/completions",
                image_request(load_pixels(config, release, row), cfg),
            )
            raw = response["choices"][0]["message"]["content"]
            cleaned = qwen_clean(raw, cleaner)["cleaned_caption"]
            values.append(
                {
                    "sample_id": row["sample_id"],
                    "crop_sha256": row["crop_sha256"],
                    "response": response,
                    "raw_caption": raw,
                    "cleaned_caption": cleaned,
                    "raw_equal": raw == baseline[row["sample_id"]]["raw_caption"],
                    "cleaned_equal": cleaned == baseline[row["sample_id"]]["cleaned_caption"],
                    "seconds": time.perf_counter() - started,
                }
            )
    report = {
        "candidate_id": candidate["id"],
        "development_samples": 3,
        "image_warmups": 1,
        "uncached_records": values,
        "raw_equal_count": sum(r["raw_equal"] for r in values),
        "cleaned_equal_count": sum(r["cleaned_equal"] for r in values),
        "claim_of_cross_hardware_bitwise_guarantee": False,
    }
    write_json(target / "replay.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "uncached_records"}, indent=2))


if __name__ == "__main__":
    main()
