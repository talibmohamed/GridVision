"""Stratified contact sheets and reconcilable processing/workload reports."""

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from gridvision.data.common import write_json
from gridvision.data.settings import TEAMS


def stratified_samples(targets, seed, per_stratum):
    buckets = defaultdict(list)
    for target in targets:
        if target.get("crop_file"):
            buckets[(target["team"], target["source"])].append(target)
    rng = random.Random(seed)
    return [
        t
        for key in sorted(buckets)
        for t in rng.sample(
            sorted(buckets[key], key=lambda t: t["target_id"]), min(per_stratum, len(buckets[key]))
        )
    ]


def contact_sheets(targets, parents, config, work: Path, folder="qa", per_stratum=None):
    selected = stratified_samples(
        targets, config.seed, per_stratum or config.curation.qa_per_class_source
    )
    parent_lookup = {p["id"]: p for p in parents}
    root_lookup = {r.name: r for r in config.raw_roots}
    destination = work / "contact_sheets" / folder
    destination.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=13)
    index = []
    for start in range(0, len(selected), 20):
        page = selected[start : start + 20]
        sheet = Image.new("RGB", (1440, 5 * 250), "white")
        draw = ImageDraw.Draw(sheet)
        for i, target in enumerate(page):
            x, y = (i % 4) * 360, (i // 4) * 250
            parent = parent_lookup[target["parent_id"]]
            with Image.open(root_lookup[parent["source"]] / parent["path"]) as original:
                original = original.convert("RGB")
                ImageDraw.Draw(original).rectangle(target["crop_xyxy"], outline="red", width=3)
                original.thumbnail((174, 178))
                sheet.paste(original, (x, y))
            with Image.open(work / target["crop_file"]) as crop:
                crop = crop.convert("RGB")
                crop.thumbnail((174, 178))
                sheet.paste(crop, (x + 180, y))
            label = (
                f"{start + i + 1} {target['team']} / "
                f"{'folder' if target['annotation'] is None else 'detection'}\n"
                f"{target['target_id'][:16]}\n"
                f"{','.join(target['flags'])[:46]}\n"
                f"{target.get('exclusion_reason') or 'eligible'}"
            )
            draw.multiline_text((x + 3, y + 180), label, fill="black", font=font)
            index.append(
                {
                    "number": start + i + 1,
                    "target_id": target["target_id"],
                    "page": f"{start // 20 + 1:02}.jpg",
                    "cell": i,
                    "team": target["team"],
                    "source": target["source"],
                }
            )
        sheet.save(destination / f"{start // 20 + 1:02}.jpg", quality=88)
    write_json(destination / "index.json", index)
    return index


def family_sheets(groups, parents, config, work, limit=12):
    """Prioritized examples only; complete family membership remains in groups.jsonl."""
    lookup = {p["id"]: p for p in parents}
    roots = {r.name: r for r in config.raw_roots}
    selected = sorted(
        (g for g in groups if g["parent_count"] > 1),
        key=lambda g: (-g["oversized"], -len(g["sources"]), -g["parent_count"], g["id"]),
    )[:limit]
    destination = work / "contact_sheets/families"
    destination.mkdir(parents=True, exist_ok=True)
    index = []
    for group in selected:
        members = group["parents"]
        positions = sorted(
            {
                round(i * (len(members) - 1) / min(11, len(members) - 1))
                for i in range(min(12, len(members)))
            }
        )
        sheet = Image.new("RGB", (1200, 900), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (8, 5),
            f"{group['id']} | {len(members)} parents | oversized={group['oversized']}",
            fill="black",
        )
        for i, position in enumerate(positions):
            parent = lookup[members[position]]
            x, y = (i % 4) * 300, 30 + (i // 4) * 290
            try:
                with Image.open(roots[parent["source"]] / parent["path"]) as image:
                    image = image.convert("RGB")
                    image.thumbnail((294, 245))
                    sheet.paste(image, (x, y))
            except OSError:
                pass
            draw.text(
                (x + 3, y + 248), f"{parent['id'][:16]}\n{parent['path'][-45:]}", fill="black"
            )
        sheet.save(destination / f"{group['id']}.jpg", quality=88)
        index.append(
            {
                "group_id": group["id"],
                "parent_count": len(members),
                "shown_parent_ids": [members[i] for i in positions],
            }
        )
    write_json(destination / "index.json", index)


def distribution(targets):
    return {team: sum(t["team"] == team for t in targets) for team in TEAMS}


def report(parents, targets, groups, retained, stats, exclusions, qa_index, config, work):
    high_risk = [
        t
        for t in targets
        if set(t["flags"]) & {"heavy_clipping", "other_team_ambiguity", "exact_label_conflict"}
    ]
    priority = [g for g in groups if g["oversized"] or len(g["sources"]) > 1 or len(g["teams"]) > 1]
    workload = {
        "routine_qa_samples": len(qa_index),
        "priority_family_cases": len(priority),
        "high_risk_target_cases": len(high_risk),
        "oversized_source_groups": stats["oversized_groups"],
        "estimated_routine_minutes": [
            round(len(qa_index) * 5 / 60, 1),
            round(len(qa_index) * 15 / 60, 1),
        ],
        "estimated_family_minutes": [
            round(len(priority) * 30 / 60, 1),
            round(len(priority) * 90 / 60, 1),
        ],
        "estimate_basis": (
            "5-15 seconds per routine QA sample; 30-90 seconds per family; not measured throughput"
        ),
        "human_decisions": stats["human_decisions"],
        "agent_decisions": stats["agent_decisions"],
        "mandatory_pair_reviews": 0,
        "manual_gate_imposed": False,
        "policy": (
            "conservative grouping; unresolved high-risk targets/oversized groups quarantined"
        ),
    }
    result = {
        "raw_images": len(parents),
        "raw_images_by_source": dict(Counter(p["source"] for p in parents)),
        "candidate_targets": len(targets),
        "processed_crops": sum("crop_file" in t for t in targets),
        "retained_samples": len(retained),
        "retained_source_groups": len({t["group_id"] for t in retained}),
        "before_by_class": distribution(targets),
        "after_by_class": distribution(retained),
        "retained_by_source": dict(Counter(t["source"] for t in retained)),
        "before_by_source_class": {
            source: distribution([t for t in targets if t["source"] == source])
            for source in sorted({p["source"] for p in parents})
        },
        "after_by_source_class": {
            source: distribution([t for t in retained if t["source"] == source])
            for source in sorted({p["source"] for p in parents})
        },
        "quality_flags": dict(Counter(f for t in targets for f in t["flags"])),
        "exclusions": exclusions,
        "statistics": stats,
        "review_workload": workload,
        "group_support_by_class": {
            team: len({t["group_id"] for t in retained if t["team"] == team}) for team in TEAMS
        },
        "limitations": [
            "Automated conservative source groups are not proven independent physical photographs.",
            (
                "Near-hash and filename relations can over-group; "
                "no near-match is declared a duplicate by automation."
            ),
            (
                "Unknown photo/video lineage and unrecognized partial overlaps "
                "can leave residual leakage."
            ),
            (
                "Folder-label identity and semantic truncation use stratified sampling, "
                "not exhaustive human verification."
            ),
            "Unconfirmed export variants remain correlated samples inside one source group.",
        ],
    }
    if len(targets) != len(retained) + sum(exclusions.values()):
        raise ValueError("Candidate outcome counts do not reconcile")
    write_json(work / "report.json", result)
    write_json(work / "review_workload.json", workload)
    with (work / "class_distributions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["team", "before_targets", "retained_samples", "source_groups"])
        for team in TEAMS:
            writer.writerow(
                [
                    team,
                    result["before_by_class"][team],
                    result["after_by_class"][team],
                    result["group_support_by_class"][team],
                ]
            )
    with (work / "exclusions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["reason", "count"])
        writer.writerows(sorted(exclusions.items()))
    lines = [
        "# GridVision dataset curation report",
        "",
        "## Dataset counts",
        "",
        (
            f"Raw images: {len(parents)}; candidate targets: {len(targets)}; "
            f"retained: {len(retained)}."
        ),
        f"Retained conservative source groups: {result['retained_source_groups']}.",
        "",
        "| Team | Before (targets) | After | Source groups |",
        "|---|---:|---:|---:|",
    ]
    for team in TEAMS:
        lines.append(
            f"| {team} | {result['before_by_class'][team]} | "
            f"{result['after_by_class'][team]} | {result['group_support_by_class'][team]} |"
        )
    for title, values in (
        ("Exclusions", exclusions),
        ("Processing and duplicates", stats),
        ("Actual review workload", workload),
    ):
        lines += [
            "",
            f"## {title}",
            "",
            "```json",
            json.dumps(values, indent=2),
            "```",
        ]
    lines += ["", "## Limitations", "", *[f"- {text}" for text in result["limitations"]]]
    (work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
