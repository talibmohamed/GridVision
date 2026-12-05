"""Exact evidence and conservative connected source groups, never hash-based deletion."""

from collections import Counter, defaultdict

import numpy as np

from gridvision.data.common import identity


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, value):
        while value != self.parent[value]:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def near_pairs(hashes, threshold, block_size=128):
    """Complete upper triangle, minimum Hamming distance across supplied views."""
    hashes = np.asarray(hashes, dtype=np.uint64)
    if hashes.size == 0:
        return np.empty((0, 3), dtype=np.int64)
    if hashes.ndim == 1:
        hashes = hashes[:, None]
    size = len(hashes)
    matches = []
    columns = np.arange(size)[None, :]
    for start in range(0, size, block_size):
        end = min(start + block_size, size)
        distance = np.full((end - start, size), 65, dtype=np.uint8)
        for a in range(hashes.shape[1]):
            for b in range(hashes.shape[1]):
                bits = np.bitwise_count(hashes[start:end, a, None] ^ hashes[None, :, b])
                np.minimum(distance, bits, out=distance)
        row, col = np.where((distance <= threshold) & (columns > np.arange(start, end)[:, None]))
        if len(row):
            matches.append(np.column_stack((row + start, col, distance[row, col])))
    return np.concatenate(matches).astype(np.int64) if matches else np.empty((0, 3), np.int64)


def exact_groups(records, key):
    buckets = defaultdict(list)
    for index, record in enumerate(records):
        if record.get(key):
            buckets[record[key]].append(index)
    return [members for members in buckets.values() if len(members) > 1]


def build_groups(parents, targets, settings, decisions, parent_pairs, target_pairs):
    indices = {p["id"]: i for i, p in enumerate(parents)}
    uf = UnionFind(len(parents))
    byte_groups = exact_groups(parents, "sha256")
    pixel_groups = exact_groups(parents, "pixel_sha256")
    crop_groups = exact_groups(targets, "crop_pixel_sha256")
    families = defaultdict(list)
    for i, parent in enumerate(parents):
        families[(parent["source"], parent["stem"])].append(i)
    name_families = [m for m in families.values() if len(m) > 1]
    family_reviews = [d for d in decisions if d.get("kind") == "family"]
    blocked_sets, accepted_groups, review_edges, omitted_parents = [], [], [], set()
    for review in family_reviews:
        members = review.get("members", [])
        if (
            not members
            or any(m not in indices for m in members)
            or review["id"] != identity(sorted(members))
        ):
            raise ValueError("Unknown/stale family review")
        members = {indices[m] for m in members}
        action = review["decision"]
        if action == "unrelated":
            blocked_sets.append(members)
        elif action == "exclude":
            omitted_parents.update(members)
        elif action in (
            "related",
            "same_photo",
            "augmentation_family",
            "uncertain",
            "accept_group",
        ):
            review_edges.append(sorted(members))
            if action == "accept_group":
                accepted_groups.append(members)
        else:
            raise ValueError(f"Unknown family decision: {action}")

    def connect(left, right, mandatory=False):
        if mandatory or not any(left in members and right in members for members in blocked_sets):
            uf.union(left, right)

    for members in byte_groups + pixel_groups:
        for member in members[1:]:
            connect(members[0], member, True)
    for members in crop_groups:
        anchor = indices[targets[members[0]]["parent_id"]]
        for member in members[1:]:
            connect(anchor, indices[targets[member]["parent_id"]], True)
    for members in name_families:
        for member in members[1:]:
            connect(members[0], member)
    for left, right, _ in parent_pairs:
        connect(int(left), int(right))
    for left, right, _ in target_pairs:
        connect(indices[targets[int(left)]["parent_id"]], indices[targets[int(right)]["parent_id"]])
    for members in review_edges:
        for member in members[1:]:
            connect(members[0], member, True)
    components = defaultdict(list)
    for i in range(len(parents)):
        components[uf.find(i)].append(i)
    groups = []
    target_lookup = defaultdict(list)
    for target in targets:
        target_lookup[target["parent_id"]].append(target)
    for members in components.values():
        ids = sorted(parents[i]["id"] for i in members)
        group_id = identity(ids)
        teams = sorted({t["team"] for pid in ids for t in target_lookup[pid]})
        accepted = any(set(members).issubset(m) for m in accepted_groups)
        group = {
            "id": group_id,
            "parents": ids,
            "parent_count": len(ids),
            "teams": teams,
            "sources": sorted({parents[i]["source"] for i in members}),
            "oversized": len(ids) > settings.max_group_parents and not accepted,
            "origin": "automated_conservative" if len(ids) > 1 else "singleton",
        }
        groups.append(group)
        for i in members:
            parents[i]["group_id"] = group_id
            for target in target_lookup[parents[i]["id"]]:
                target["group_id"] = group_id
                target["oversized_group"] = group["oversized"]
                if i in omitted_parents:
                    target["exclusion_reason"] = "review_family_excluded"
    for members in crop_groups:
        if len({targets[i]["team"] for i in members}) > 1:
            for i in members:
                targets[i]["flags"].append("exact_label_conflict")
    stats = {
        "exact_parent_byte_groups": len(byte_groups),
        "exact_parent_extra_copies": sum(len(m) - 1 for m in byte_groups),
        "exact_parent_pixel_groups": len(pixel_groups),
        "exact_parent_cross_source_groups": sum(
            len({parents[i]["source"] for i in m}) > 1 for m in byte_groups
        ),
        "exact_parent_cross_split_groups": sum(
            len({(parents[i]["source"], parents[i]["original_split"]) for i in m}) > 1
            for m in byte_groups
        ),
        "exact_target_pixel_groups": len(crop_groups),
        "exact_target_extra_copies": sum(len(m) - 1 for m in crop_groups),
        "parent_near_pairs": len(parent_pairs),
        "target_near_pairs": len(target_pairs),
        "parent_near_cross_source_pairs": sum(
            parents[int(a)]["source"] != parents[int(b)]["source"] for a, b, _ in parent_pairs
        ),
        "filename_candidate_families": len(name_families),
        "source_groups_all": len(groups),
        "oversized_groups": sum(g["oversized"] for g in groups),
        "uncertain_multi_parent_groups": sum(g["parent_count"] > 1 for g in groups),
        "human_decisions": sum(d["reviewer_type"] == "human" for d in decisions),
        "agent_decisions": sum(d["reviewer_type"] == "agent" for d in decisions),
    }
    return sorted(groups, key=lambda g: g["id"]), stats


def select_targets(targets, settings, decisions):
    """Explicit high-risk quarantine; similarity itself never selects a representative."""
    for target in targets:
        if target["exclusion_reason"]:
            continue
        flags = set(target["flags"])
        actual_accept = target.get("review", {}).get("decision") in ("accept", "correct")
        if "exact_label_conflict" in flags:
            target["exclusion_reason"] = "unresolved_label_conflict"
        elif not actual_accept and flags & {"heavy_clipping", "other_team_ambiguity"}:
            target["exclusion_reason"] = (
                "unresolved_" + sorted(flags & {"heavy_clipping", "other_team_ambiguity"})[0]
            )
        elif target.get("oversized_group"):
            target["exclusion_reason"] = "unresolved_oversized_group"
    valid = [t for t in targets if not t["exclusion_reason"]]
    excluded_pixels = {
        t["crop_pixel_sha256"]
        for t in targets
        if t["exclusion_reason"] in ("review_excluded", "review_family_excluded")
        and "crop_pixel_sha256" in t
    }
    for target in valid:
        if target["crop_pixel_sha256"] in excluded_pixels:
            target["exclusion_reason"] = "review_exact_alias_excluded"
    valid = [t for t in valid if not t["exclusion_reason"]]
    for members in exact_groups(valid, "crop_pixel_sha256"):
        ranked = sorted(members, key=lambda i: (len(valid[i]["flags"]), valid[i]["sample_id"]))
        keeper = valid[ranked[0]]
        keeper["aliases"] = [valid[i]["target_id"] for i in ranked]
        for i in ranked[1:]:
            valid[i]["exclusion_reason"] = "exact_target_duplicate"
            valid[i]["representative_id"] = keeper["sample_id"]
    # Only genuinely authored target correspondences establish augmentation redundancy.
    lookup = {t["target_id"]: t for t in targets}
    for decision in decisions:
        if decision.get("kind") != "family" or decision["decision"] != "augmentation_family":
            continue
        for family in decision.get("target_families", []):
            if any(t not in lookup for t in family):
                raise ValueError("Unknown augmentation target correspondence")
            eligible = [lookup[t] for t in family if not lookup[t]["exclusion_reason"]]
            if len({t["team"] for t in eligible}) > 1:
                raise ValueError("Conflicting augmentation family labels")
            eligible.sort(key=lambda t: (len(t["flags"]), -t["area_fraction"], t["sample_id"]))
            if eligible:
                eligible[0]["aliases"] = sorted(
                    {
                        alias
                        for target in eligible
                        for alias in target.get("aliases", [target["target_id"]])
                    }
                )
            for target in eligible[1:]:
                target["exclusion_reason"] = "confirmed_augmentation_variant"
                target["representative_id"] = eligible[0]["sample_id"]
    retained = [t for t in targets if not t["exclusion_reason"]]
    return retained, dict(Counter(t["exclusion_reason"] for t in targets if t["exclusion_reason"]))
