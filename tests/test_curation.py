import copy
import json
from dataclasses import replace

import numpy as np
import pytest
import yaml
from PIL import Image

from gridvision.data.common import identity, raw_inventory
from gridvision.data.grouping import build_groups, near_pairs, select_targets
from gridvision.data.ingest import geometry, load_decisions
from gridvision.data.pipeline import finalize_dataset, inspect_dataset, validate_dataset
from gridvision.data.settings import DETECTION_LABELS, TEAMS, CurationSettings
from gridvision.data.splits import split_samples, validate_partitions


def test_typed_settings_and_compatible_config(config_factory):
    assert config_factory().curation is None
    assert config_factory(curation={}).curation.padding == 0.05
    for bad in ({"typo": 1}, {"padding": -1}, {"workers": True}, {"hash_distance": 65}):
        with pytest.raises(ValueError):
            config_factory(curation=bad)
    with pytest.raises(ValueError, match="raw storage"):
        config_factory(curation={"work_dir": "data/raw/outputs"})


def test_mixed_geometry_and_quality():
    settings = CurationSettings()
    box = geometry([0.5, 0.5, 0.8, 0.8], (100, 100), settings)
    polygon = geometry([0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9], (100, 100), settings)
    assert box["crop_xyxy"] == polygon["crop_xyxy"]
    repaired = geometry([0, 0, 1.003, 0, 1, 1], (100, 100), settings)
    assert "coordinate_repaired" in repaired["flags"]
    tiny = geometry([0.02, 0.02, 0.1, 0.1], (100, 100), settings)
    assert {"small_side", "small_area", "heavy_clipping"} <= set(tiny["flags"])
    for bad in (
        [float("nan"), 0.5, 0.1, 0.1],
        [0.5, 0.5, 0, 0],
        [1.1, 0.5, 0.1, 0.1],
        [0, 0, 0.5, 0.5, 1, 1],
    ):
        with pytest.raises(ValueError):
            geometry(bad, (100, 100), settings)


def test_complete_near_candidates_do_not_assert_identity():
    pairs = near_pairs([0, 1, 3, 2**64 - 1], 1, block_size=1)
    assert pairs.tolist() == [[0, 1, 1], [1, 2, 1]]


def test_transitive_grouping_and_exact_target_policy():
    parents = [
        {
            "id": str(i),
            "source": "source",
            "stem": str(i),
            "sha256": str(i),
            "pixel_sha256": str(i),
            "original_split": "train",
        }
        for i in range(3)
    ]
    targets = [
        {
            "target_id": str(i),
            "sample_id": str(i),
            "parent_id": str(i),
            "team": "ferrari",
            "flags": [],
            "exclusion_reason": None,
            "crop_pixel_sha256": str(i),
        }
        for i in range(3)
    ]
    targets[1]["exclusion_reason"] = "invalid"
    settings = CurationSettings(max_group_parents=2)
    groups, stats = build_groups(
        parents, targets, settings, [], np.array([[0, 1, 0], [1, 2, 1]]), np.empty((0, 3), int)
    )
    assert len(groups) == 1 and groups[0]["oversized"]
    assert len({t["group_id"] for t in targets}) == 1
    retained, excluded = select_targets(targets, settings, [])
    assert not retained and excluded["unresolved_oversized_group"] == 2
    assert stats["human_decisions"] == 0


def synthetic_samples():
    return [
        {
            "sample_id": f"{team}-{i}",
            "team": team,
            "class_id": c,
            "group_id": f"g-{c}-{i}",
            "parent_id": f"p-{c}-{i}",
            "image_sha256": f"image-{c}-{i}",
            "crop_pixel_sha256": f"crop-{c}-{i}",
        }
        for c, team in enumerate(TEAMS)
        for i in range(15)
    ]


def test_grouped_split_replay_and_negative_leakage():
    settings = CurationSettings(min_class_groups=5, min_partition_groups=1)
    samples, _ = split_samples(synthetic_samples(), settings, 42)
    repeated, _ = split_samples(list(reversed(synthetic_samples())), settings, 42)
    assert samples == repeated
    assert validate_partitions(samples, settings)["valid"]
    bad = copy.deepcopy(samples)
    a = next(s for s in bad if s["partition"] == "test")
    b = next(s for s in bad if s["partition"] == "development")
    b["parent_id"] = a["parent_id"]
    with pytest.raises(ValueError, match="leakage"):
        validate_partitions(bad, settings)
    with pytest.raises(ValueError, match="Insufficient"):
        split_samples(synthetic_samples()[:10], settings, 42)


@pytest.fixture
def small_exports(config_factory):
    config = config_factory(
        curation={
            "workers": 1,
            "qa_per_class_source": 1,
            "min_class_groups": 5,
            "min_partition_groups": 1,
        }
    )
    roots = (config.project_root / "folder", config.project_root / "detection")
    rng = np.random.default_rng(42)
    names = list(DETECTION_LABELS)
    roots[1].mkdir(parents=True)
    (roots[1] / "data.yaml").write_text(yaml.safe_dump({"names": names}))
    for source_index, root in enumerate(roots):
        root.mkdir(exist_ok=True)
        (root / "README.dataset.txt").write_text("Fixture source, License: CC BY 4.0")
        for c, team in enumerate(TEAMS):
            for i in range(6):
                folder = root / "train" / (team if source_index == 0 else "images")
                folder.mkdir(parents=True, exist_ok=True)
                image = Image.fromarray(rng.integers(0, 256, (48, 48, 3), dtype=np.uint8))
                image.save(folder / f"{team}_{i}.jpg")
                if source_index:
                    labels = root / "train/labels"
                    labels.mkdir(exist_ok=True)
                    annotation = (
                        f"{names.index(next(k for k, v in DETECTION_LABELS.items() if v == team))} "
                    )
                    geometry_text = (
                        "0.5 0.5 0.8 0.8" if i % 2 else "0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9"
                    )
                    (labels / f"{team}_{i}.txt").write_text(annotation + geometry_text)
    return replace(config, raw_roots=roots)


def test_real_pipeline_contract_on_synthetic_exports(small_exports):
    config = small_exports
    before = raw_inventory(config.raw_roots)
    result = inspect_dataset(config)
    assert result["raw_images"] == 120
    assert result["candidate_targets"] == 120
    assert result["review_workload"]["human_decisions"] == 0
    assert result["review_workload"]["mandatory_pair_reviews"] == 0
    finalized = finalize_dataset(config)
    assert finalized["status"] == "validated", finalized
    manifest = config.project_root / finalized["manifest_dir"]
    assert validate_dataset(config, manifest)["valid"]
    assert raw_inventory(config.raw_roots) == before
    # New evidence cannot silently keep an old frozen release evaluation-compatible.
    from gridvision.data.common import read_rows, write_rows

    target = read_rows(config.project_root / config.curation.work_dir / "targets.jsonl")[0]
    review_path = config.project_root / config.curation.review_file
    write_rows(
        review_path,
        [
            {
                "kind": "target",
                "id": target["target_id"],
                "image_sha256": target["image_sha256"],
                "decision": "exclude",
                "reviewer_type": "agent",
                "reason": "Synthetic new evidence",
            }
        ],
    )
    with pytest.raises(ValueError, match="review inputs changed"):
        validate_dataset(config, manifest)
    review_path.unlink()
    # Independent validation catches artifact corruption.
    record = json.loads((manifest / "release.json").read_text())
    crops = config.project_root / record["artifact_root"] / "crops"
    next(crops.glob("*.png")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="crop"):
        validate_dataset(config, manifest)


def test_no_fabricated_review_and_stale_target(small_exports):
    config = small_exports
    path = config.project_root / config.curation.review_file
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"kind": "target", "id": "fake", "decision": "accept"}) + "\n")
    with pytest.raises(ValueError, match="reviewer_type"):
        load_decisions(path)
    path.write_text(
        json.dumps(
            {
                "kind": "target",
                "id": "fake",
                "image_sha256": "bad",
                "decision": "accept",
                "reviewer_type": "agent",
                "reason": "test",
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="stale"):
        inspect_dataset(config)


def test_insufficient_support_emits_blocked_report(small_exports):
    config = replace(small_exports, curation=replace(small_exports.curation, min_class_groups=100))
    inspect_dataset(config)
    result = finalize_dataset(config)
    assert result["status"] == "blocked"
    assert not (config.project_root / config.curation.manifest_root).exists()


def test_exact_aliases_preserve_distinct_cars_and_quarantine_label_conflicts():
    parents = [
        {
            "id": str(i),
            "source": f"source-{i}",
            "stem": str(i),
            "sha256": "same-parent",
            "pixel_sha256": "same-parent-pixels",
            "original_split": "train",
        }
        for i in range(2)
    ]
    targets = [
        {
            "target_id": str(i),
            "sample_id": str(i),
            "parent_id": str(i),
            "team": "ferrari",
            "flags": [],
            "exclusion_reason": None,
            "crop_pixel_sha256": f"car-{i}",
        }
        for i in range(2)
    ]
    empty = np.empty((0, 3), int)
    groups, stats = build_groups(parents, targets, CurationSettings(), [], empty, empty)
    assert stats["exact_parent_cross_source_groups"] == 1
    retained, _ = select_targets(targets, CurationSettings(), [])
    assert len(groups) == 1 and len(retained) == 2
    targets[1]["crop_pixel_sha256"] = targets[0]["crop_pixel_sha256"]
    targets[1]["team"] = "mercedes"
    build_groups(parents, targets, CurationSettings(), [], empty, empty)
    retained, reasons = select_targets(targets, CurationSettings(), [])
    assert not retained and reasons == {"unresolved_label_conflict": 2}


def test_genuine_family_decision_can_reject_false_similarities():
    parents = [
        {
            "id": str(i),
            "source": "source",
            "stem": str(i),
            "sha256": str(i),
            "pixel_sha256": str(i),
            "original_split": "train",
        }
        for i in range(2)
    ]
    review = {
        "kind": "family",
        "id": identity(["0", "1"]),
        "members": ["0", "1"],
        "decision": "unrelated",
        "reviewer_type": "agent",
        "reason": "synthetic test",
    }
    groups, _ = build_groups(
        parents, [], CurationSettings(), [review], np.array([[0, 1, 0]]), np.empty((0, 3), int)
    )
    assert len(groups) == 2


def test_multiclass_source_groups_remain_indivisible():
    samples = synthetic_samples()
    for sample in samples:
        sample["group_id"] = "shared-frame-" + sample["sample_id"].split("-")[-1]
    settings = CurationSettings(min_class_groups=5, min_partition_groups=1)
    assigned, _ = split_samples(samples, settings, 42)
    assert validate_partitions(assigned, settings)["valid"]


def test_missing_empty_unrelated_and_oriented_inputs(small_exports):
    from gridvision.data.ingest import ingest, source_records

    config = small_exports
    labels = config.raw_roots[1] / "train/labels"
    (labels / "alfaromeo_0.txt").write_text("")
    (labels / "alfaromeo_1.txt").unlink()
    (labels / "alfaromeo_2.txt").write_text("999 0.5 0.5 0.2 0.2\nbad\n")
    # A non-team class is excluded rather than mapped from a driver's identity.
    yaml_path = config.raw_roots[1] / "data.yaml"
    names = yaml.safe_load(yaml_path.read_text())["names"]
    names.append("Lewis Hamilton")
    yaml_path.write_text(yaml.safe_dump({"names": names}))
    (labels / "alfaromeo_3.txt").write_text("10 0.5 0.5 0.2 0.2")
    oriented = config.raw_roots[0] / "train/alfaromeo/alfaromeo_0.jpg"
    with Image.open(oriented) as image:
        exif = image.getexif()
        exif[274] = 6
        image.save(oriented, exif=exif)
    inputs = raw_inventory(config.raw_roots)
    work = config.project_root / "work"
    _, _, stats, issues = ingest(config, inputs, source_records(config.raw_roots, inputs), work, [])
    assert stats["empty_labels"] == 1
    assert stats["missing_labels"] == 1
    assert stats["malformed_rows"] == 2
    assert stats["unrelated_annotation_rows"] == 1
    assert stats["invalid_images"] == 1
    assert any(i["reason"] == "nontrivial_orientation" for i in issues)


def test_corrected_target_keeps_raw_evidence_and_rebuild_identity(small_exports):
    from gridvision.data.common import read_rows, write_rows

    config = small_exports
    before = raw_inventory(config.raw_roots)
    inspect_dataset(config)
    work = config.project_root / config.curation.work_dir
    original = read_rows(work / "targets.jsonl")[0]
    review = {
        "kind": "target",
        "id": original["target_id"],
        "image_sha256": original["image_sha256"],
        "decision": "correct",
        "box_normalized": [0.2, 0.2, 0.8, 0.8],
        "reviewer_type": "agent",
        "reason": "Synthetic correction test",
    }
    write_rows(config.project_root / config.curation.review_file, [review])
    inspect_dataset(config)
    corrected = next(
        t for t in read_rows(work / "targets.jsonl") if t["target_id"] == original["target_id"]
    )
    assert corrected["sample_id"] != original["sample_id"]
    assert corrected["raw_geometry"] == original["raw_geometry"]
    assert corrected["crop_sha256"] != original["crop_sha256"]
    first = finalize_dataset(config)
    replay = replace(
        config,
        curation=replace(
            config.curation,
            work_dir="data/interim/replay",
            processed_root="data/processed/replay",
            manifest_root="data/interim/replay-manifests",
        ),
    )
    inspect_dataset(replay)
    second = finalize_dataset(replay)
    assert first["release_id"] == second["release_id"]
    for name in ("samples.jsonl", "groups.jsonl"):
        assert (config.project_root / first["manifest_dir"] / name).read_bytes() == (
            config.project_root / second["manifest_dir"] / name
        ).read_bytes()
    assert raw_inventory(config.raw_roots) == before


def test_confirmed_augmentation_keeps_exact_alias_provenance():
    targets = [
        {
            "target_id": str(i),
            "sample_id": str(i),
            "team": "ferrari",
            "flags": [],
            "exclusion_reason": None,
            "area_fraction": 0.5,
            "crop_pixel_sha256": "exact" if i < 2 else "variant",
        }
        for i in range(3)
    ]
    decision = {
        "kind": "family",
        "decision": "augmentation_family",
        "target_families": [["0", "2"]],
    }
    retained, reasons = select_targets(targets, CurationSettings(), [decision])
    assert len(retained) == 1 and set(retained[0]["aliases"]) == {"0", "1", "2"}
    assert reasons == {"exact_target_duplicate": 1, "confirmed_augmentation_variant": 1}


def test_box_and_polygon_in_one_file_preserve_two_targets(small_exports):
    from gridvision.data.ingest import ingest, source_records

    config = small_exports
    path = config.raw_roots[1] / "train/labels/alfaromeo_0.txt"
    path.write_text("0 0.25 0.5 0.3 0.6\n1 0.6 0.2 0.9 0.2 0.9 0.8 0.6 0.8\n")
    inputs = raw_inventory(config.raw_roots)
    _, targets, stats, _ = ingest(
        config, inputs, source_records(config.raw_roots, inputs), config.project_root / "work", []
    )
    mixed = [
        t
        for t in targets
        if t["annotation"] and t["annotation"]["path"] == "train/labels/alfaromeo_0.txt"
    ]
    assert len(mixed) == 2 and {t["form"] for t in mixed} == {"box", "polygon"}
    assert all("other_team_ambiguity" not in t["flags"] for t in mixed)
    assert stats["annotation_rows"] == 61
