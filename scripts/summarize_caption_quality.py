"""Summarize actual pilot assessments and descriptive shortcut associations; no training."""

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/caption-quality-final/62e1d06b50f79bb4a4dc311b"


def save(name, value):
    (OUT / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def rows(name):
    return [json.loads(x) for x in (OUT / name).read_text(encoding="utf-8").splitlines()]


def mi(xs, ys):
    n = len(xs)
    a = Counter(xs)
    b = Counter(ys)
    return sum(
        c / n * math.log2(c * n / (a[x] * b[y]))
        for (x, y), c in Counter(zip(xs, ys, strict=True)).items()
    )


def association(xs, data):
    observed = mi(xs, [r["team"] for r in data])
    rng = random.Random(42)
    null = []
    strata = defaultdict(list)
    for i, r in enumerate(data):
        strata[r["source"]].append(i)
    for _ in range(1000):
        ys = [r["team"] for r in data]
        for ix in strata.values():
            shuffled = [ys[i] for i in ix]
            rng.shuffle(shuffled)
            for i, y in zip(ix, shuffled, strict=True):
                ys[i] = y
        null.append(mi(xs, ys))
    return {
        "empirical_mi_bits": observed,
        "permutation_mean_bits": sum(null) / 1000,
        "permutation_p": (1 + sum(x >= observed - 1e-12 for x in null)) / 1001,
        "categories": len(set(xs)),
        "permutations": 1000,
        "seed": 42,
        "shuffle": "within source",
    }


def main():
    data = rows("comparison.jsonl")
    first = rows("comparison-candidate1.jsonl")
    table = {r["number"]: r for r in data}
    assessments = []
    origin = ROOT / "data/reviews/captions/final"
    for line in (origin / "assessment-candidate1.txt").read_text(encoding="utf-8-sig").splitlines():
        number, v5, visual, note = line.split("|", 3)
        for policy, values in [("v5", v5), ("visual-candidate1", visual)]:
            accuracy, detail, unsupported = map(int, values.split(","))
            assessments.append(
                {
                    "number": int(number),
                    "policy": policy,
                    "accuracy": accuracy,
                    "detail": detail,
                    "unsupported": bool(unsupported),
                    "notes": note,
                }
            )
    for line in (origin / "assessment-visual.txt").read_text(encoding="utf-8-sig").splitlines():
        number, values, note = line.split("|", 2)
        accuracy, detail, unsupported = map(int, values.split(","))
        assessments.append(
            {
                "number": int(number),
                "policy": "visual",
                "accuracy": accuracy,
                "detail": detail,
                "unsupported": bool(unsupported),
                "notes": note,
            }
        )
    for a in assessments:
        r = table[a["number"]]
        a.update(
            sample_id=r["sample_id"],
            group_id=r["group_id"],
            partition="development",
            profile_id=r["profile_id"],
            reviewer_type="agent",
            reviewer="Codex visual assessment",
            date="2026-12-12",
            evidence=f"images/{(a['number'] - 1) // 5 + 1:02}.jpg",
            comparison="comparison-candidate1.jsonl"
            if a["policy"] == "visual-candidate1"
            else "comparison.jsonl",
        )
        if a["policy"] == "visual-candidate1":
            a["evidence"] = a["evidence"].replace("images/", "images-candidate1/")
    assert (
        len(assessments) == 300 and len({(a["policy"], a["sample_id"]) for a in assessments}) == 300
    )
    (OUT / "reviews.jsonl").write_text(
        "".join(json.dumps(a) + "\n" for a in assessments), encoding="utf-8"
    )
    summary = {}
    audit = re.compile(
        r"(?<!\w)(?:ORLEN|ORLEX|Alpiauri|Alpha Auto|AMG|teamviewer|Mapere|Mappe|Aronco|"
        r"Stephens|Dorlington|Dura-Ace|Duracel|ASTON|CHANDO|OTR|BACON|Dakar|LIA Racing|RWT)(?!\w)",
        re.I,
    )
    shortcut = {}
    for policy in ("v5", "visual-candidate1", "visual"):
        source = first if policy == "visual-candidate1" else data
        key = "visual" if policy == "visual-candidate1" else policy
        texts = [r["policies"][key]["cleaned_caption"] for r in source]
        rated = [a for a in assessments if a["policy"] == policy]
        nums = [tuple(re.findall(r'\bnumber\s*["\x27]?(\d+)\b', t, re.I)) for t in texts]
        placeholders = [t.count("[identifier]") for t in texts]
        summary[policy] = {
            "assessed": len(rated),
            "accuracy_mean": sum(a["accuracy"] for a in rated) / 100,
            "supported_detail_mean": sum(a["detail"] for a in rated) / 100,
            "unsupported_captions": sum(a["unsupported"] for a in rated),
            "mean_words": sum(len(re.findall(r"[A-Za-z]+", t)) for t in texts) / 100,
            "lexically_usable": sum(not r["policies"][key]["quality_flags"] for r in source),
            "detail_zero": sum(a["detail"] == 0 for a in rated),
            "placeholders_captions": sum(n > 0 for n in placeholders),
            "placeholders_total": sum(placeholders),
            "racing_number_captions": sum(bool(n) for n in nums),
            "digit_captions": sum(bool(re.search(r"\d", t)) for t in texts),
            "new_audit_identifier_captions": sum(bool(audit.search(t)) for t in texts),
            "unique_texts": len(set(texts)),
        }
        shortcut[policy] = {
            "placeholder_count": association(placeholders, data),
            "racing_numbers": association(nums, data),
            "counts_by_team": {
                team: {
                    "placeholder_mean": sum(
                        placeholders[i] for i, r in enumerate(data) if r["team"] == team
                    )
                    / 10,
                    "number_captions": sum(
                        bool(nums[i]) for i, r in enumerate(data) if r["team"] == team
                    ),
                }
                for team in sorted({r["team"] for r in data})
            },
        }
    save("quality-summary.json", summary)
    save("shortcuts.json", shortcut)
    by_stratum = {}
    for field in ("team", "source"):
        by_stratum[field] = {}
        for value in sorted({r[field] for r in data}):
            numbers = {r["number"] for r in data if r[field] == value}
            by_stratum[field][value] = {}
            for policy in summary:
                subset = [
                    a for a in assessments if a["number"] in numbers and a["policy"] == policy
                ]
                by_stratum[field][value][policy] = {
                    "count": len(subset),
                    "accuracy": sum(a["accuracy"] for a in subset) / len(subset),
                    "detail": sum(a["detail"] for a in subset) / len(subset),
                    "unsupported": sum(a["unsupported"] for a in subset),
                }
    save("quality-by-stratum.json", by_stratum)
    lengths = {}
    for policy in ("raw", "v5", "visual"):
        texts = [
            re.sub(r"</?(?:pad|s)>", "", r["raw_caption"])
            if policy == "raw"
            else r["policies"][policy]["cleaned_caption"]
            for r in data
        ]
        counts = sorted(len(re.findall(r"[A-Za-z]+", t)) for t in texts)
        lengths[policy] = {
            "unit": "ASCII alphabetic word runs; decoder control tokens removed",
            "mean": sum(counts) / 100,
            "min": counts[0],
            "median": (counts[49] + counts[50]) / 2,
            "p95_nearest_rank": counts[94],
            "max": counts[-1],
        }
    save("caption-lengths.json", lengths)
    save(
        "identifier-audit.json",
        {
            "origin": (
                "Observed development caption aliases; diagnostic only; "
                "not a new inference prompt or true-label rule"
            ),
            "pattern": audit.pattern,
            "rows": [
                {
                    "number": r["number"],
                    "sample_id": r["sample_id"],
                    "matches": audit.findall(r["policies"]["v5"]["cleaned_caption"]),
                }
                for r in data
                if audit.search(r["policies"]["v5"]["cleaned_caption"])
            ],
        },
    )
    save(
        "decision.json",
        {
            "status": "quality_gate_failed",
            "preferred_development_cleaner": "6-visual-focused",
            "accepted_for_full_generation": False,
            "full_generation_executed": False,
            "user_authorization": (
                "Conditional on final assessment supporting provisional configuration; "
                "stop on significant quality/integrity problems."
            ),
            "reason": (
                "Major subject/geometric errors survive cleaning; conservative deletion leaves "
                "an empty caption and loses useful car detail. "
                "No valid full usable corpus can be assumed."
            ),
            "major_raw_visual_failure_numbers": [6, 20, 27, 48, 59, 60, 69, 70, 87],
            "final_empty_numbers": [
                r["number"] for r in data if not r["policies"]["visual"]["cleaned_caption"]
            ],
            "new_inference_images": 0,
            "downloads": 0,
            "held_out_exposure": 0,
            "raw_source_sha256": hashlib.sha256(
                (
                    ROOT / "data/interim/captions-more-detailed-160/florence-large/captions.jsonl"
                ).read_bytes()
            ).hexdigest(),
        },
    )
    print(json.dumps(summary, indent=2))
    print(json.dumps(shortcut["v5"], indent=2))


if __name__ == "__main__":
    main()
