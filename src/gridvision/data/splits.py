"""Deterministic grouped holdout selection and independent partition checks."""

from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from gridvision.data.settings import TEAMS


def support(samples):
    return {team: len({s["group_id"] for s in samples if s["team"] == team}) for team in TEAMS}


def split_samples(samples, settings, seed):
    samples = sorted(samples, key=lambda s: s["sample_id"])
    counts = Counter(s["team"] for s in samples)
    independent = support(samples)
    deficient = {t: independent[t] for t in TEAMS if independent[t] < settings.min_class_groups}
    if deficient:
        raise ValueError(f"Insufficient source-group support: {deficient}")
    labels = np.array([s["class_id"] for s in samples])
    groups = np.array([s["group_id"] for s in samples])
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    candidates = []
    for candidate, (development, test) in enumerate(outer.split(labels, labels, groups)):
        fraction = len(test) / len(samples)
        if abs(fraction - settings.test_fraction) > settings.test_tolerance:
            continue
        if min(support([samples[i] for i in test]).values()) < settings.min_partition_groups:
            continue
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        folds, valid = {}, True
        for fold, (_, validation) in enumerate(
            inner.split(labels[development], labels[development], groups[development])
        ):
            members = development[validation]
            if min(support([samples[i] for i in members]).values()) < settings.min_partition_groups:
                valid = False
                break
            folds.update({int(i): fold for i in members})
        if not valid:
            continue
        test_counts = Counter(samples[i]["team"] for i in test)
        score = abs(fraction - settings.test_fraction) + np.mean(
            [abs(test_counts[t] / counts[t] - settings.test_fraction) for t in TEAMS]
        )
        candidates.append((float(score), candidate, development, test, folds))
    if not candidates:
        raise ValueError(
            "No fixed-seed grouped split satisfies class support and test-size tolerance"
        )
    _, chosen, development, test, folds = min(candidates, key=lambda c: (c[0], c[1]))
    test_set = set(map(int, test))
    for i, sample in enumerate(samples):
        sample["partition"] = "test" if i in test_set else "development"
        sample["fold"] = None if i in test_set else folds[i]
    validate_partitions(samples, settings)
    return samples, {"chosen_holdout_candidate": chosen, "feasible_candidates": len(candidates)}


def validate_partitions(samples, settings):
    if not samples or len({s["sample_id"] for s in samples}) != len(samples):
        raise ValueError("Missing or duplicate sample IDs")
    if min(support(samples).values()) < settings.min_class_groups:
        raise ValueError("Insufficient overall class-group support")
    for sample in samples:
        if sample["team"] not in TEAMS or sample["class_id"] != TEAMS.index(sample["team"]):
            raise ValueError("Invalid team/class mapping")
        if sample["partition"] == "test":
            if sample["fold"] is not None:
                raise ValueError("Test sample assigned to development fold")
        elif (
            sample["partition"] != "development"
            or type(sample["fold"]) is not int
            or sample["fold"] not in (0, 1, 2)
        ):
            raise ValueError("Invalid development fold")
    for key in ("group_id", "parent_id", "crop_pixel_sha256", "image_sha256"):
        locations = defaultdict(set)
        for sample in samples:
            locations[sample[key]].add((sample["partition"], sample["fold"]))
        offenders = [value for value, sets in locations.items() if len(sets) > 1]
        if offenders:
            raise ValueError(f"Split leakage through {key}: {offenders[:5]}")
    test = [s for s in samples if s["partition"] == "test"]
    if abs(len(test) / len(samples) - settings.test_fraction) > settings.test_tolerance:
        raise ValueError("Test fraction outside declared tolerance")
    if min(support(test).values()) < settings.min_partition_groups:
        raise ValueError("Insufficient test class support")
    folds = {}
    for fold in range(3):
        validation = [s for s in samples if s["partition"] == "development" and s["fold"] == fold]
        train = [s for s in samples if s["partition"] == "development" and s["fold"] != fold]
        if min(support(validation).values()) < settings.min_partition_groups:
            raise ValueError(f"Insufficient validation class support in fold {fold}")
        folds[str(fold)] = {
            "train_samples": len(train),
            "validation_samples": len(validation),
            "train_groups": len({s["group_id"] for s in train}),
            "validation_groups": len({s["group_id"] for s in validation}),
            "train_by_class": dict(Counter(s["team"] for s in train)),
            "validation_by_class": dict(Counter(s["team"] for s in validation)),
            "validation_group_support": support(validation),
        }
    return {
        "valid": True,
        "samples": len(samples),
        "test_samples": len(test),
        "development_samples": len(samples) - len(test),
        "test_fraction": len(test) / len(samples),
        "test_groups": len({s["group_id"] for s in test}),
        "test_group_support": support(test),
        "test_by_class": dict(Counter(s["team"] for s in test)),
        "folds": folds,
        "source_group_overlap": 0,
        "parent_overlap": 0,
        "exact_pixel_overlap": 0,
    }
