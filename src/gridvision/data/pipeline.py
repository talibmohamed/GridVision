"""Explicit inspect/review/finalize/validate stages. No pretrained assets or training."""

import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np

from gridvision.data.common import (
    checksum,
    identity,
    raw_inventory,
    read_rows,
    write_json,
    write_rows,
)
from gridvision.data.grouping import build_groups, exact_groups, near_pairs, select_targets
from gridvision.data.ingest import ingest, load_decisions, source_records
from gridvision.data.reporting import contact_sheets, family_sheets, report
from gridvision.data.settings import CurationSettings
from gridvision.data.splits import split_samples, validate_partitions


def implementation_identity(config):
    files = sorted((Path(__file__).parent).glob("*.py"))
    files += [Path(__file__).parent.parent / "config.py", Path(__file__).parent.parent / "cli.py"]
    from gridvision.runtime import git_metadata

    return {
        "revision": git_metadata(config.project_root)["revision"],
        "source_digest": identity(
            {
                p.name if p.parent.name == "data" else "foundation/" + p.name: checksum(p)
                for p in files
            }
        ),
        "lock_digest": checksum(config.project_root / "uv.lock")
        if (config.project_root / "uv.lock").exists()
        else None,
    }


def inspect_dataset(config):
    if config.curation is None:
        raise ValueError("Dataset commands require a curation section; use configs/dataset.yaml")
    started = time.monotonic()
    settings = config.curation
    work = config.output_path(settings.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    inputs = raw_inventory(config.raw_roots, settings.workers)
    decisions = load_decisions(config.project_root / settings.review_file)
    sources = source_records(config.raw_roots, inputs)
    write_json(work / "input_inventory.json", inputs)
    write_json(work / "sources.json", sources)
    ingestion_key = identity(
        [
            inputs,
            settings.semantic_dict(),
            [d for d in decisions if d.get("kind") == "target"],
            checksum(Path(__file__).parent / "ingest.py"),
        ]
    )
    cache = work / "ingestion.json"
    if cache.exists() and json.loads(cache.read_text())["key"] == ingestion_key:
        print("Using input-checksum/policy keyed image ingestion cache", flush=True)
        parents = read_rows(work / "parents.base.jsonl")
        targets = read_rows(work / "targets.base.jsonl")
        metadata = json.loads(cache.read_text())
        stats = metadata["statistics"]
    else:
        parents, targets, stats, issues = ingest(config, inputs, sources, work, decisions)
        write_rows(work / "parents.base.jsonl", parents)
        write_rows(work / "targets.base.jsonl", targets)
        write_rows(work / "issues.jsonl", issues)
        write_json(cache, {"key": ingestion_key, "statistics": stats})
    valid_parents = [(i, p) for i, p in enumerate(parents) if "hash_full" in p]
    valid_targets = [(i, t) for i, t in enumerate(targets) if "hash_crop" in t]
    edge_key = identity(
        [
            [(p["id"], p.get("hash_full"), p.get("hash_center")) for p in parents],
            [(t["sample_id"], t.get("hash_crop")) for t in targets],
            settings.hash_distance,
        ]
    )
    edge_metadata = work / "edge_cache.json"
    if edge_metadata.exists() and json.loads(edge_metadata.read_text())["key"] == edge_key:
        with np.load(work / "relationships.npz") as stored:
            parent_pairs, target_pairs = stored["parents"], stored["targets"]
    else:
        print(
            "Screening all parent full/center views and target crops for near matches", flush=True
        )
        parent_pairs = near_pairs(
            [[p["hash_full"], p["hash_center"]] for _, p in valid_parents], settings.hash_distance
        )
        target_pairs = near_pairs(
            [t["hash_crop"] for _, t in valid_targets], settings.hash_distance
        )
        for pairs, valid in ((parent_pairs, valid_parents), (target_pairs, valid_targets)):
            if len(pairs):
                remap = np.array([i for i, _ in valid])
                pairs[:, :2] = remap[pairs[:, :2]]
        np.savez_compressed(work / "relationships.npz", parents=parent_pairs, targets=target_pairs)
        write_json(edge_metadata, {"key": edge_key})
    groups, grouping_stats = build_groups(
        parents, targets, settings, decisions, parent_pairs, target_pairs
    )
    stats = {**stats, **grouping_stats}
    stats["nonexact_parent_near_pairs"] = sum(
        parents[int(a)].get("pixel_sha256") != parents[int(b)].get("pixel_sha256")
        for a, b, _ in parent_pairs
    )
    retained, exclusions = select_targets(targets, settings, decisions)
    write_rows(work / "parents.jsonl", parents)
    write_rows(work / "targets.jsonl", targets)
    write_rows(work / "groups.jsonl", groups)
    write_rows(work / "decisions.jsonl", decisions)
    qa = contact_sheets(targets, parents, config, work)
    contact_sheets(retained, parents, config, work, "retained", 1)
    high_risk = [
        t
        for t in targets
        if set(t["flags"]) & {"heavy_clipping", "other_team_ambiguity", "exact_label_conflict"}
    ]
    contact_sheets(high_risk, parents, config, work, "high-risk", 2)
    family_sheets(groups, parents, config, work)
    result = report(parents, targets, groups, retained, stats, exclusions, qa, config, work)
    write_json(
        work / "inspection.json",
        {
            "input_id": identity(inputs),
            "policy": settings.semantic_dict(),
            "seed": config.seed,
            "implementation": implementation_identity(config),
            "decisions_digest": identity(decisions),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        },
    )
    print(
        json.dumps(
            {
                "review_workload": result["review_workload"],
                "retained_provisional": len(retained),
                "source_groups_provisional": result["retained_source_groups"],
                "elapsed_seconds": round(time.monotonic() - started, 2),
            },
            indent=2,
        ),
        flush=True,
    )
    return result


def validate_relationships(parents, targets, groups, parent_pairs, target_pairs, decisions):
    """Check saved graph evidence, including excluded bridge nodes, independently of splits."""
    membership = {}
    for group in groups:
        if group["id"] != identity(sorted(group["parents"])):
            raise ValueError("Invalid source-group identity")
        for parent in group["parents"]:
            if parent in membership:
                raise ValueError("Parent appears in multiple source groups")
            membership[parent] = group["id"]
    indices = {p["id"]: i for i, p in enumerate(parents)}
    blocked = [
        set(d["members"])
        for d in decisions
        if d.get("kind") == "family" and d["decision"] == "unrelated"
    ]

    def check(left, right, mandatory=False):
        if not mandatory and any(left in members and right in members for members in blocked):
            return
        if membership[left] != membership[right]:
            raise ValueError(f"Related parent evidence separated: {left}, {right}")

    for key in ("sha256", "pixel_sha256"):
        for aliases in exact_groups(parents, key):
            for other in aliases[1:]:
                check(parents[aliases[0]]["id"], parents[other]["id"], True)
    for aliases in exact_groups(targets, "crop_pixel_sha256"):
        for other in aliases[1:]:
            check(targets[aliases[0]]["parent_id"], targets[other]["parent_id"], True)
    for a, b, _ in parent_pairs:
        check(parents[int(a)]["id"], parents[int(b)]["id"])
    for a, b, _ in target_pairs:
        check(targets[int(a)]["parent_id"], targets[int(b)]["parent_id"])
    stems = {}
    for parent in parents:
        key = (parent["source"], parent["stem"])
        if key in stems:
            check(stems[key], parent["id"])
        else:
            stems[key] = parent["id"]
    for decision in decisions:
        if decision.get("kind") == "family" and decision["decision"] in (
            "related",
            "same_photo",
            "augmentation_family",
            "uncertain",
            "accept_group",
        ):
            for parent in decision["members"][1:]:
                check(decision["members"][0], parent, True)
    if set(membership) != set(indices):
        raise ValueError("Incomplete parent group coverage")
    return membership


def finalize_dataset(config):
    settings = config.curation
    if settings is None:
        raise ValueError("Missing curation settings")
    work = config.output_path(settings.work_dir)
    inspection = json.loads((work / "inspection.json").read_text())
    decisions = load_decisions(config.project_root / settings.review_file)
    if (
        inspection["decisions_digest"] != identity(decisions)
        or inspection["policy"] != settings.semantic_dict()
    ):
        raise ValueError("Policy/reviews changed; run dataset review before finalization")
    if (
        inspection["implementation"] != implementation_identity(config)
        or inspection["seed"] != config.seed
    ):
        raise ValueError("Implementation/seed changed; rerun dataset inspect")
    current = raw_inventory(config.raw_roots, settings.workers)
    if identity(current) != inspection["input_id"]:
        raise ValueError("Raw input inventory changed after inspection")
    targets = read_rows(work / "targets.jsonl")
    samples = [copy.deepcopy(t) for t in targets if not t["exclusion_reason"]]
    try:
        # Both datasets must contribute surviving provenance, including exact aliases.
        lookup = {t["target_id"]: t for t in targets}
        contributing = {
            lookup[a]["source"] for t in samples for a in t.get("aliases", [t["target_id"]])
        }
        if contributing != {r.name for r in config.raw_roots}:
            raise ValueError(f"Both-source provenance requirement failed: {sorted(contributing)}")
        samples, selection = split_samples(samples, settings, config.seed)
    except ValueError as exc:
        failure = {"status": "blocked", "reason": str(exc), "raw_integrity": True}
        write_json(work / "finalization.json", failure)
        print(json.dumps(failure, indent=2), flush=True)
        return failure
    payload = {k: v for k, v in inspection.items() if k != "elapsed_seconds"}
    payload["candidate_digest"] = identity(targets)
    payload["group_digest"] = identity(read_rows(work / "groups.jsonl"))
    release_id = identity(payload)
    manifest_dir = config.output_path(Path(settings.manifest_root) / release_id)
    artifacts = config.output_path(Path(settings.processed_root) / release_id)
    if (manifest_dir / "release.json").exists():
        return validate_dataset(config, manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (artifacts / "crops").mkdir(parents=True, exist_ok=True)
    for sample in samples:
        source = work / sample["crop_file"]
        if checksum(source) != sample["crop_sha256"]:
            raise ValueError(f"Crop checksum mismatch: {sample['sample_id']}")
        shutil.copyfile(source, artifacts / sample["crop_file"])
    for name in (
        "parents.jsonl",
        "targets.jsonl",
        "decisions.jsonl",
        "input_inventory.json",
        "relationships.npz",
        "report.json",
        "report.md",
        "review_workload.json",
        "class_distributions.csv",
        "exclusions.csv",
    ):
        shutil.copyfile(work / name, artifacts / name)
    shutil.copytree(work / "contact_sheets", artifacts / "contact_sheets", dirs_exist_ok=True)
    # Full numeric annotations/review evidence live in the checksummed provenance file.
    manifest_keys = (
        "sample_id",
        "target_id",
        "parent_id",
        "source",
        "source_path",
        "team",
        "class_id",
        "group_id",
        "crop_file",
        "crop_sha256",
        "crop_pixel_sha256",
        "image_sha256",
        "crop_xyxy",
        "partition",
        "fold",
        "aliases",
        "exclusion_reason",
        "review_origin",
    )
    write_rows(
        manifest_dir / "samples.jsonl",
        [{key: sample[key] for key in manifest_keys if key in sample} for sample in samples],
    )
    shutil.copyfile(work / "groups.jsonl", manifest_dir / "groups.jsonl")
    shutil.copyfile(work / "sources.json", manifest_dir / "sources.json")
    partition_stats = validate_partitions(samples, settings)
    write_json(artifacts / "partitions.json", {**partition_stats, **selection})
    record = {
        "id": release_id,
        "status": "draft",
        "inputs": payload,
        "artifact_root": artifacts.relative_to(config.project_root).as_posix(),
        "policy": settings.semantic_dict(),
        "selection": selection,
        "file_checksums": {},
    }
    for root, names in (
        (manifest_dir, ("samples.jsonl", "groups.jsonl", "sources.json")),
        (
            artifacts,
            (
                "parents.jsonl",
                "targets.jsonl",
                "decisions.jsonl",
                "input_inventory.json",
                "relationships.npz",
            ),
        ),
    ):
        for name in names:
            record["file_checksums"][
                root.relative_to(config.project_root).as_posix() + "/" + name
            ] = checksum(root / name)
    write_json(manifest_dir / "release.json", record)
    # Independent reload verifies the draft before it can carry a validated marker.
    result = validate_dataset(config, manifest_dir, allow_draft=True)
    record["status"] = "validated"
    write_json(manifest_dir / "release.json", record)
    write_json(work / "finalization.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def validate_dataset(config, manifest_dir: Path, allow_draft=False):
    manifest_dir = config.output_path(manifest_dir)
    record = json.loads((manifest_dir / "release.json").read_text())
    if record["status"] != "validated" and not allow_draft:
        raise ValueError("Release is not validated")
    if record["id"] != identity(record["inputs"]):
        raise ValueError("Release identity mismatch")
    for path, digest in record["file_checksums"].items():
        if checksum(config.project_root / path) != digest:
            raise ValueError(f"Release record checksum mismatch: {path}")
    if config.curation is not None:
        current_reviews = load_decisions(config.project_root / config.curation.review_file)
        if identity(current_reviews) != record["inputs"]["decisions_digest"]:
            raise ValueError("Current review inputs changed; frozen release requires replacement")
        if config.curation.semantic_dict() != record["policy"]:
            raise ValueError("Current curation policy changed; frozen release requires replacement")
    artifacts = config.output_path(record["artifact_root"])
    settings = CurationSettings.from_dict(record["policy"])
    current = raw_inventory(config.raw_roots, settings.workers)
    if identity(current) != record["inputs"]["input_id"]:
        raise ValueError("Raw data differs from frozen release")
    parents, targets = (
        read_rows(artifacts / "parents.jsonl"),
        read_rows(artifacts / "targets.jsonl"),
    )
    groups, samples = (
        read_rows(manifest_dir / "groups.jsonl"),
        read_rows(manifest_dir / "samples.jsonl"),
    )
    decisions = read_rows(artifacts / "decisions.jsonl")
    with np.load(artifacts / "relationships.npz") as edges:
        membership = validate_relationships(
            parents, targets, groups, edges["parents"], edges["targets"], decisions
        )
    expected = {t["sample_id"]: t for t in targets if not t["exclusion_reason"]}
    if {s["sample_id"] for s in samples} != set(expected):
        raise ValueError("Retained sample coverage differs from provenance")
    target_lookup = {t["target_id"]: t for t in targets}
    contributing = {
        target_lookup[alias]["source"]
        for sample in samples
        for alias in sample.get("aliases", [sample["target_id"]])
    }
    if contributing != {r.name for r in config.raw_roots}:
        raise ValueError("Both-source provenance requirement failed")
    group_lookup = {g["id"]: g for g in groups}
    for sample in samples:
        original = expected[sample["sample_id"]]
        if original.get("review", {}).get("decision") not in ("accept", "correct") and set(
            original["flags"]
        ) & {"heavy_clipping", "other_team_ambiguity", "exact_label_conflict"}:
            raise ValueError("Unresolved high-risk target in retained manifest")
        source_group = group_lookup[sample["group_id"]]
        approved_large = any(
            d.get("kind") == "family"
            and d["decision"] == "accept_group"
            and set(source_group["parents"]).issubset(d["members"])
            for d in decisions
        )
        if len(source_group["parents"]) > settings.max_group_parents and not approved_large:
            raise ValueError("Unresolved oversized group in retained manifest")
        if sample["group_id"] != membership[sample["parent_id"]]:
            raise ValueError("Sample source group disagrees with parent evidence")
        for alias in sample.get("aliases", [sample["target_id"]]):
            if membership[target_lookup[alias]["parent_id"]] != sample["group_id"]:
                raise ValueError("Representative alias crosses source groups")
        for key in (
            "target_id",
            "parent_id",
            "team",
            "class_id",
            "crop_sha256",
            "crop_pixel_sha256",
            "crop_xyxy",
            "image_sha256",
            "exclusion_reason",
        ):
            if sample[key] != original[key]:
                raise ValueError(f"Sample differs from curated provenance: {key}")
        if checksum(artifacts / sample["crop_file"]) != sample["crop_sha256"]:
            raise ValueError(f"Missing/corrupt derived crop: {sample['sample_id']}")
    result = validate_partitions(samples, settings)
    result.update(
        {
            "status": "validated",
            "release_id": record["id"],
            "manifest_dir": manifest_dir.relative_to(config.project_root).as_posix(),
            "raw_integrity": True,
            "relationship_isolation": True,
        }
    )
    write_json(artifacts / "validation.json", result)
    return result
