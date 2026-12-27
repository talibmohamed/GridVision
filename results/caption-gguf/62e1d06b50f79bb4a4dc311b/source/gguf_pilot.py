"""Frozen development screen and unopened group-disjoint confirmation reservation."""

import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from gridvision.captions.pilot import ensure_development, load_pixels, read_pilot, source_data
from gridvision.config import load_config
from gridvision.data.common import checksum, identity, read_rows, write_json, write_rows

SCREEN = (1, 6, 11, 20, 21, 27, 31, 37, 41, 48, 59, 60, 69, 70, 71, 78, 81, 87, 91, 99)


def reserve(cfg, root):
    config = load_config(root, "configs/captions-more-detailed-160.yaml")
    record, all_rows = source_data(config)
    _, pilot, _ = read_pilot(config)
    used = {r["group_id"] for r in pilot}
    confirmation = []
    strata = sorted({(r["team"], r["source"]) for r in pilot})
    for team, source in strata:
        eligible = [
            r
            for r in all_rows
            if r["partition"] == "development"
            and r["team"] == team
            and r["source"] == source
            and r["group_id"] not in used
        ]
        if not eligible:
            raise ValueError("Fresh distinct-group confirmation quota infeasible")
        chosen = min(eligible, key=lambda r: identity([42, "gguf-confirmation", r["sample_id"]]))
        confirmation.append(chosen)
        used.add(chosen["group_id"])
    screen = [pilot[n - 1] for n in SCREEN]
    ensure_development(pilot + confirmation)
    if len({r["group_id"] for r in pilot + confirmation}) != 120:
        raise ValueError("Pilot/confirmation group overlap")
    protocol = {
        "source_release": record["id"],
        "prompt": cfg["prompt"],
        "seed": cfg["seed"],
        "context_tokens": cfg["context_tokens"],
        "max_tokens": cfg["max_tokens"],
        "temperature": 0,
        "image_longest_edge": cfg["image_longest_edge"],
        "image_token_bounds": [cfg["image_min_tokens"], cfg["image_max_tokens"]],
        "screen_numbers": list(SCREEN),
        "screen_ids": [r["sample_id"] for r in screen],
        "confirmation_ids": [r["sample_id"] for r in confirmation],
        "pilot_ids": [r["sample_id"] for r in pilot],
        "max_scored_outputs": 240,
        "max_extended_models": 2,
        "confirmation_attempts": 1,
        "gates": {
            "useful_assessable_fraction": 0.9,
            "accuracy": 2.4,
            "detail": 1.5,
            "major_rate": 0.05,
            "unsupported_rate": 0.2,
            "accepted_identifiers": 0,
            "remaining_free_gpu_mib": 512,
        },
        "rubric": {
            "accuracy": (
                "0 wrong/unusable, 1 substantial errors, 2 mostly correct/minor errors, 3 supported"
            ),
            "detail": (
                "0 no supported attributes, 1 coarse color, "
                "2 several attributes, 3 distinctive combination"
            ),
            "major": (
                "Wrong subject/category, impossible car geometry/airborne/crash narrative, "
                "or incompatible dominant livery; not a minor uncertain part"
            ),
            "unsupported": (
                "At least one false or visually unestablished factual assertion; "
                "omit mere evaluative adjectives from this flag"
            ),
            "useful": (
                "Accurate car/component recognition plus at least one supported visual "
                "attribute, without major error or explicit identifiers/numbers"
            ),
            "assessability": (
                "clear, limited-describable, insufficient-car-evidence; "
                "image-only before candidate output"
            ),
        },
        "authorization": (
            "User approved development-only quantized benchmark; no production freeze/full/test"
        ),
        "python_lock_sha256": checksum(Path(root) / "uv.lock"),
        "source_manifest_sha256": checksum(
            Path(root) / config.captioning.release_dir / "samples.jsonl"
        ),
        "confirmation_status": "reserved_unopened_until_provisional_winner",
    }
    protocol["id"] = identity(protocol)
    target = cfg["result_root"]
    if (target / "protocol.json").exists():
        if json.loads((target / "protocol.json").read_text()) != protocol:
            raise ValueError("Existing benchmark protocol differs; refusing overwrite")
        return protocol
    write_rows(target / "confirmation-reserved.jsonl", confirmation)
    write_rows(target / "screen.jsonl", screen)
    write_rows(target / "pilot.jsonl", pilot)
    write_json(target / "protocol.json", protocol)
    write_json(
        target / "reservation-validation.json",
        {
            "development_only": True,
            "pilot_groups": 100,
            "confirmation_groups": 20,
            "overlap": 0,
            "screen_groups": 20,
            "screen_class_counts": dict(Counter(r["team"] for r in screen)),
            "screen_source_counts": dict(Counter(r["source"] for r in screen)),
            "confirmation_pixels_decoded": 0,
        },
    )
    return protocol


def sample_rows(cfg, stage):
    paths = {
        "screen": "screen.jsonl",
        "pilot": "pilot.jsonl",
        "confirmation": "confirmation-reserved.jsonl",
    }
    if stage not in paths:
        raise ValueError("Only bounded development stages are supported")
    rows = read_rows(cfg["result_root"] / paths[stage])
    ensure_development(rows)
    protocol = json.loads((cfg["result_root"] / "protocol.json").read_text())
    expected = protocol[
        {"screen": "screen_ids", "pilot": "pilot_ids", "confirmation": "confirmation_ids"}[stage]
    ]
    if [r["sample_id"] for r in rows] != expected or len(set(expected)) != len(expected):
        raise ValueError("Stage samples differ from frozen bounded manifest")
    return rows


def image_sheets(cfg, root):
    config = load_config(root, "configs/captions-more-detailed-160.yaml")
    record, _ = source_data(config)
    rows = sample_rows(cfg, "pilot")
    folder = cfg["result_root"] / "images" / "assessability"
    folder.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=17)
    for start in range(0, 100, 10):
        sheet = Image.new("RGB", (1500, 1100), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(rows[start : start + 10]):
            x, y = (i % 5) * 300, (i // 5) * 550
            pixels = load_pixels(config, record, row)
            draw.text(
                (x + 5, y + 5), f"{start + i + 1:03} | {pixels.size}", fill="black", font=font
            )
            pixels.thumbnail((290, 490))
            sheet.paste(pixels, (x + 5, y + 35))
        sheet.save(folder / f"{start // 10 + 1:02}.jpg", quality=95)
