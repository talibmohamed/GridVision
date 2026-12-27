"""Rebuild the development-only saved-caption cleaning comparison; no inference."""

import argparse
import hashlib
import json
import re
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from gridvision.captions.cleaning import Cleaner

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "results/caption-quality-final/62e1d06b50f79bb4a4dc311b"
SOURCE = ROOT / "data/interim/captions-more-detailed-160/florence-large/captions.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheets", action="store_true")
    parser.add_argument("--candidate1-sheets", action="store_true")
    args = parser.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    original = SOURCE.read_bytes()
    rows = [json.loads(x) for x in original.decode("utf-8").splitlines()]
    assert len(rows) == len({r["group_id"] for r in rows}) == 100
    assert all(r["partition"] == "development" for r in rows)
    cleaners = {
        k: Cleaner.load(ROOT / f"configs/{v}")
        for k, v in [
            ("v5", "caption-identifiers.yaml"),
            ("visual", "caption-visual-candidate.yaml"),
        ]
    }
    result = []
    for i, r in enumerate(rows, 1):
        result.append(
            {
                "number": i,
                **r,
                "policies": {k: c.clean(r["raw_caption"]) for k, c in cleaners.items()},
            }
        )
    if args.candidate1_sheets:
        result = [
            json.loads(x)
            for x in (EVIDENCE / "comparison-candidate1.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
    else:
        (EVIDENCE / "comparison.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in result), encoding="utf-8"
        )
    (EVIDENCE / "source.json").write_text(
        json.dumps(
            {
                "path": str(SOURCE.relative_to(ROOT)),
                "sha256": hashlib.sha256(original).hexdigest(),
                "count": 100,
                "inference_runs": 0,
                "cleaners": {k: c.digest for k, c in cleaners.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if args.sheets or args.candidate1_sheets:
        release = json.loads(
            (ROOT / "data/manifests/2e499524895fae75035d0722/release.json").read_text()
        )
        folder = EVIDENCE / ("images-candidate1" if args.candidate1_sheets else "images")
        folder.mkdir(exist_ok=True)
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
        for start in range(0, 100, 5):
            canvas = Image.new("RGB", (1900, 2090), "white")
            draw = ImageDraw.Draw(canvas)
            for j, r in enumerate(result[start : start + 5]):
                y = 10 + j * 415
                p = ROOT / release["artifact_root"] / r["crop_file"]
                assert hashlib.sha256(p.read_bytes()).hexdigest() == r["crop_sha256"]
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    im.thumbnail((370, 345))
                    canvas.paste(im, (5, y + 30))
                draw.text(
                    (5, y),
                    f"{r['number']:03} {r['team']} ({r['crop_xyxy']})",
                    fill="black",
                    font=font,
                )
                for x, key in [(390, "v5"), (1145, "visual")]:
                    caption = r["policies"][key]["cleaned_caption"]
                    draw.text((x, y), key.upper(), fill="navy", font=font)
                    draw.multiline_text(
                        (x, y + 25), textwrap.fill(caption, 85), fill="black", font=font, spacing=2
                    )
                draw.line((0, y + 410, 1900, y + 410), fill="gray")
            canvas.save(folder / f"{start // 5 + 1:02}.jpg", quality=95)
    for k in cleaners:
        print(
            k,
            "unusable",
            sum(bool(r["policies"][k]["quality_flags"]) for r in result),
            "words",
            sum(len(re.findall(r"[A-Za-z]+", r["policies"][k]["cleaned_caption"])) for r in result)
            / 100,
        )
    assert SOURCE.read_bytes() == original


if __name__ == "__main__":
    main()
