# Design

## Context

See `proposal.md` for roadmap scope and the three delta specs for behavior. The foundation is committed as `9e84028` and archived under `openspec/changes/archive/2026-12-04-establish-reproducible-foundation/`. Its main specs, installed CLI, safe YAML loader, seed helpers, standard logging/run records, offline tests and raw SHA-256 inventory script are available. There are no data-processing modules yet. The loader currently rejects additional keys, so a recognized optional curation section must be added explicitly rather than passing unvalidated dictionaries through it.

The academic PDF permits a custom dataset and synthetic descriptions and requires CNN/RNN comparisons, concatenation fusion, tuning/cross-validation and mathematical explanation. This change supplies a common evaluation dataset, not any of those later experiments.

Prior read-only exploration established the following, not final curated counts:
- Folder export: 812 images, ten classes, all stretched to 640x640. No exact duplicates, but inspected near-identical photos cross supplied splits.
- Detection export: 19,503 images, 73 mixed semantic classes, and 28,644 annotation rows: 16,167 boxes and 12,477 polygons; 6,104 files mix both forms. There are 440 empty label files, and four coordinate rows slightly exceed normalized bounds.
- Ten explicit team classes provide 19,061 raw target annotations. These include duplicates/variants and are not an independent sample count. Several images contain multiple teams.
- Detection images contain 251 exact duplicate groups and 252 redundant copies; 121 groups cross supplied splits. Cross-export photographs were visually confirmed despite unequal bytes. Generic filename prefixes collided on different cars; perceptual matches also collided on differently colored team renders.
- Detection documentation reports random crop/noise export augmentation with three versions per source. Complete source-photo/augmentation/season lineage is absent. Both exports declare CC BY 4.0; preserve their supplied evidence without asserting independently verified upstream rights.

These observations must be recomputed and reconciled during implementation. They justify review and grouping, not a fabricated final dataset size.

## Goals / Non-Goals

**Goals:** A replayable CPU pipeline, simple files and CLI stages, one identified target per sample, explicit automated dispositions and targeted visual decisions where evidence is weak, ten-class feasibility measured on source groups, and frozen grouped partitions shared by later modalities.

**Non-Goals:** A labeling web application, database, distributed processing, learned visual embeddings/detectors, image downloads, reconstruction of unavailable originals, generated training augmentation, captions, training, tuning, or final academic deliverables. Curation reports are inputs for those deliverables. No accuracy or fusion-performance claim is made.

## Decisions

### 1. Extend the foundation, keep stages explicit

Use small `src/gridvision/data/` modules for ingestion/geometry, quality/review, duplicates/groups, manifests/splits and reports, plus a thin CLI. Reuse Pillow, NumPy, scikit-learn, PyYAML and the standard library. Implement the 64-bit difference hash directly with documented resize/grayscale rules; no new model or dependency is needed. Cache compact fingerprints, not decoded full image collections. Sorted file discovery and bounded batches/workers fit 32 GB RAM; the GPU is unnecessary.

Extend the typed YAML configuration with an optional validated `curation` section. Add `configs/dataset.yaml` with explicit `device: cpu`, the existing two raw roots, output paths, label mapping, threshold policy, review files, seed and split settings. Existing default YAML/commands remain valid; unknown keys still fail. Use foundation path checks and logging/run metadata; record the effective curation policy in release metadata as well as run logs. Do not introduce a configuration framework or generic filesystem abstraction.

Proposed CLI stages, using `--project-root` and `--config configs/dataset.yaml`:

```text
gridvision dataset inspect       inventory, parse, candidate crops, quality/similarity queues
gridvision dataset review        apply decision files, rebuild affected crops/groups and queues
gridvision dataset finalize      require safe risk dispositions, choose representatives and split
gridvision dataset validate      independently verify a specified release and its artifacts
```

`review` is deterministic replay, not an interactive application. Optional human or agent visual decisions are authored in documented JSONL files with contact-sheet references and truthful reviewer origin. Automated policy decisions are recorded separately and never presented as human approval. `finalize` emits a blocked draft report if prerequisites fail; it cannot invent approvals. Implementing code and applying the declared conservative risk policy and reporting QA limitations are separate acceptance milestones within this change.

### 2. Source, target and sample identities are distinct

Inventory every raw file and preserve source dataset ID/version, root-relative POSIX path, original split, byte size and SHA-256. Do not put absolute laptop paths into portable identities. Capture the source READMEs and detection YAML verbatim with checksums, attribution, declared license and URLs in `sources.json`.

A parent identity is tied to dataset-relative path and image checksum; exact-pixel evidence includes decoded RGB shape plus pixels. Keep exact-parent aliases rather than discarding source provenance. A target identity also includes its annotation-file checksum and row index, or folder target definition. Effective reviewed coordinates/label revisions yield a new derived sample identity. Raw and annotation records remain available even for excluded candidates.

Persist at least: parent/target/sample IDs, source aliases, original/canonical labels and class IDs, raw image/annotation checksums, original numeric geometry or its integrity-checked provenance reference, normalized enclosing rectangle, effective integer crop, padding/clipping/orientation policy, decoded/crop checksums, review IDs, flags/reasons, augmentation-family ID if known, and source-group ID. These identifiers never come from run UUIDs or the selected partition.

Use one explicit canonical mapping with class IDs in this fixed order:

| ID | Canonical label | Folder label | Detection class ID / name |
|---|---|---|---|
| 0 | alfaromeo | alfaromeo | 0 / Alfa Romeo Racing |
| 1 | alphatauri | alphatauri | 1 / Alpha Tauri |
| 2 | alpine | alpine | 2 / Alpine F1 Team |
| 3 | astonmartin | astonmartin | 6 / Aston Martin F1 car |
| 4 | ferrari | ferrari | 22 / Ferrari |
| 5 | haas | haas | 27 / Haas F1 Team |
| 6 | mclaren | mclaren | 37 / Mclaren |
| 7 | mercedes | mercedes | 38 / Mercedes |
| 8 | redbull | redbull | 55 / Redbull |
| 9 | williams | williams | 65 / Williams Racing |

Validate detection IDs against the actual YAML names, not an assumed ordering. Record unrelated class counts and unknown/malformed records separately. Do not infer labels from driver identities or map historical names to current rebrands. Label conflicts require genuine correction or conservative exclusion, never majority vote.

### 3. Geometry and consistent target crops

Parse each annotation row: four values after the class ID mean normalized center/width/height; an even number of at least six values means polygon vertices. Validate finite values, allowed class ID, positive box size or at least three distinct polygon points with nonzero area. Keep original rows. Missing labels/images, unsupported forms and empty labels get separate outcomes; an empty detection label does not become a team-classification sample.

Use the exported pixel orientation. Both exports report auto-orientation; if a nontrivial EXIF orientation remains, quarantine for a coordinated geometry correction rather than silently rotating the pixels independently. Reopen/fully decode each image; preserve its dimensions and file format evidence.

Convert valid geometry to an enclosing rectangle in the original exported pixel grid. Clip to image bounds, recording the unclipped box and retained area. Round left/top down and right/bottom up; clamp final integer coordinates. Default padding is 5% of target width/height on each side, clipped to bounds. Check quality on the unpadded target; padding must not make a tiny target pass. Save RGB lossless PNG crops without resizing or color augmentation. The already stretched folder images cannot be restored to an unknown original aspect ratio.

Use folder labels as initial dominant-car identity and detection geometry as initial targets. Sample ten targets per team per source for routine QA rather than inspecting every folder image or warning. Known ambiguous/multiple-car frames are corrected if an actual decision exists, otherwise excluded as unresolved high risk; do not guess boxes. Keep multiple correctly identified targets from one frame but assign them the same parent/source group. Record render/photo/unknown domain tags when visible; do not infer missing season metadata.

### 4. Configurable quality defaults are warnings where appropriate

These are proposed defaults to review, not claims that a scientific optimum is known:

| Setting | Default | Rationale/action |
|---|---:|---|
| Raw normalized-coordinate repair tolerance | 0.005 | Covers observed slight overshoot; clamp only within tolerance and record repair; larger malformed values require correction or exclusion |
| Minimum target side warning | 64 px | Small targets may lack livery/text detail; flag for review, not automatic deletion |
| Minimum target/frame area warning | 0.01 | Highlights small distant targets, independent of pixel dimensions |
| Boundary contact tolerance | 1 px | Review cue only; contact does not prove heavy truncation |
| Unpadded box area lost through clipping | greater than 10% | Flag likely truncation; visual evidence determines retention |
| Other-team target area inside crop / crop area | greater than 10% | Flag possible target ambiguity where other team annotations exist |
| Crop padding | 0.05 per side | Modest consistent context without arbitrary resizing |
| Unflagged detection audit | 10 targets per team, seeded | A manageable initial coverage check; expand review if systematic issues appear |

Zero-size/nonfinite geometry and undecodable images are hard failures unless explicitly corrected. A valid box can extend beyond the image even when its center/size values are valid; clip and measure this separately from malformed raw coordinates. Do not claim that clipping statistics detect a car already truncated in the photo. Semantic truncation, ambiguity and incorrect labels require visual judgment.

Review records contain stable IDs, expected checksums/policy revision, decision, corrected target/label when relevant, reason, reviewer and timestamp. Decisions include accept, correct, exclude and unresolved; relationship decisions have their own vocabulary below. Reject stale references and contradictory corrections. Deterministic checks run on all targets. Routine size/area/boundary warnings are reported and sampled rather than made manual gates. Ambiguous targets, conflicting labels and heavily clipped targets without actual corrections are excluded explicitly as unresolved high risk. Findings of systematic error expand the review set and are recorded; do not silently lower thresholds to meet a sample target. Policy is settled before test selection, with no model/caption performance feedback.

### 5. Duplicate evidence and grouping without blind deletion

Work jointly across both exports, retaining raw identities even when a target is excluded. Steps:
1. Index SHA-256 bytes and normalized decoded RGB pixels for parents and targets. These establish exact evidence, not all-purpose target equivalence.
2. Compute 64-bit dHash for full parents, identified target crops and a fixed centered 80% image view to improve crop-variant recall. Candidate threshold: Hamming distance at most 5 on any comparable view. Record the view and score; do not filter by team, since that would hide label conflicts.
3. Use filename stems before `.rf.` only as additional family candidates. Record all family members and emit representative family contact sheets rather than assuming generic names such as `100` identify the same source. Supplement with image shape/color thumbnails for inspection, not automatic rejection. Process comparisons in bounded blocks, not one dense all-pairs image matrix; do not silently truncate candidate results.
4. Review candidates as same-photo, same-target augmentation-family, other-related, unrelated or uncertain. Family-level decisions can resolve many pairs by listing explicit members; confirmed paths can mark redundant candidate edges covered by that evidence. Automated conservative grouping is the default disposition for unreviewed similarity/name families; do not require individual pair approvals. Report complete candidate/family counts and estimated workload before asking for review. Uncertain edges connect groups without declaring duplicate identity.
5. Build connected source groups from exact-parent and exact-target evidence, every parent-to-crop link, confirmed related edges and conservative uncertain edges. Keep excluded bridge nodes in the graph so omitting a redundant record cannot break a relation between retained samples. Use stable IDs from sorted member identities.

Whole-image similarity alone cannot prove crop correspondence or retrieve every partial overlap. The full-image/crop/center-view passes and explicit cross-source review address confirmed exploration examples, but no exhaustive shared-photo guarantee is made. Report candidate coverage, unresolved uncertainty and group-size outliers; oversized groups are prioritized for optional family-level review or quarantined under the declared policy rather than split to improve balance.

Deduplicate at the target level after grouping. For identical targets with consistent labels, choose a stable representative while retaining aliases. A reviewed augmentation family also identifies corresponding car targets: prefer a known unaugmented source when documented; otherwise rank valid candidates by usable target area and quality flags, breaking ties by checksum/ID. Do not claim an unknown representative is the original. Default to one target representative per confirmed export-augmentation family; count omissions as redundant variants, not quality failures. Retain distinct photographs/burst frames and distinct cars even within a common group; no class-size cap or undersampling is introduced. Unmatched/uncertain variants remain grouped and are reported, not automatically collapsed.

Alternative: automatically removing pHash/dHash matches is cheap but already produced false matches in exploration. Learned embeddings or an approximate-neighbor service would add dependencies without replacing human evidence; start with this CPU/file workflow.

### 6. Portable files and reproducible release identities

Use plain JSON/JSONL and CSV, not a database:

```text
data/interim/<input-policy-id>/     inventories, candidate/provenance tables, queues (ignored)
data/reviews/                      authored target/relationship decision JSONL (versionable)
data/processed/<release-id>/        crops, detailed provenance and contact sheets (ignored)
data/manifests/<release-id>/        compact samples/groups/sources/release records (versionable)
runs/<timestamp-uuid>/             operational logs/metadata from the foundation (ignored)
```

The retained sample manifest has one row per sample including partition and fold; source/group tables explain membership and aliases, and detailed provenance references retain original polygon rows without requiring bulky coordinate duplication in every compact table. Store explicit relative artifact paths and hashes. No image bytes/contact sheets enter Git. Source license evidence remains recoverable from the release source records and raw inventory.

Release identity hashes canonicalized input inventory, class map, quality/similarity/representative/split policy, review-file digests, seed, dependency-lock digest and curation implementation identity (Git revision plus a source digest when dirty). Sort records and use deterministic coordinate rounding and PNG encoding under pinned Pillow. Exclude timestamps, run UUIDs and absolute root paths from semantic identity. Changing an input or a review produces a new version; replaying the same inputs reproduces the same semantic manifests/crops/groups/splits. Operational run records can differ.

Keep draft status separate from `validated` release status. Finalization writes the valid release marker only after independent checks and raw-integrity comparison. An existing validated ID must match content for idempotent validation; different content is an error, not an overwrite. No silent modification of a frozen test set. New cross-partition relations invalidate the old evaluation release and require a reviewed replacement version.

### 7. Measured ten-class feasibility and grouped partitions

Proposed feasibility defaults: at least 30 distinct source groups containing each class overall, at least 5 in test and at least 5 in each development validation fold. These are pragmatic minimum support warnings/gates for a small academic study, not a power analysis or a final size target. Thirty groups roughly allow six held-out groups and eight groups per development validation fold at the intended ratios. Multi-class groups count toward each class they contain but remain indivisible. Also require both sources to contribute to retained-sample provenance, counting preserved aliases and reporting representative-source and alias-source coverage separately; do not keep a redundant inferior target just to force an origin quota. If actual groups cannot satisfy these rules, block finalization and discuss the evidence; never silently drop a class, invent samples, merge unrelated groups, or weaken a threshold.

After the review policy and grouping are fixed, use seeded `StratifiedGroupKFold` with five splits to propose five possible held-out partitions. Choose deterministically among feasible candidates using test fraction error plus mean absolute per-class fraction error; break ties by candidate index. This uses labels/counts only, never model/caption scores. Target 0.20 of retained samples, with default absolute tolerance 0.05 (15-25%) to accommodate whole groups; report actual sample and group fractions and each class fraction. No candidate meeting size/support constraints means blocked finalization, not repeated seed hunting or splitting a group.

Apply three-fold `StratifiedGroupKFold` to development only using the recorded seed (default foundation seed 42). Each sample has `partition=test` with no fold, or `partition=development` and exactly one validation fold 0/1/2. For fold k, train on the other two development folds. Validate group/class support rather than assuming stratification succeeds; this splitter only attempts balance and can be imperfect with indivisible groups. Preserve natural retained imbalance and report it, leaving weighting/sampling experiments to later model changes.

Independent validation reloads artifacts rather than trusting in-memory splitter results: unique sample IDs, all ten labels, both sources, membership completeness, valid fold values, class support, target/artifact checksums, and disjoint source-group, parent-identity, exact-target/parent alias and confirmed-family membership across test/development and each train/validation pair. Verify no retained unhandled high-risk cases or missing automated relationship dispositions. Add negative synthetic examples that intentionally leak shared parents/cross-source variants. State that passing these checks proves isolation under recorded grouping evidence, not that no undiscovered relationship exists.

References: [scikit-learn grouped stratification](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html), [Pillow image decoding/cropping](https://pillow.readthedocs.io/en/stable/reference/Image.html).

### 8. Reports and acceptance workflow

Produce JSON/CSV statistics plus a short Markdown report and indexed contact sheets. Count source files, images, rows, team targets, unrelated rows, invalid/empty entries, review flags, excluded targets, exact/near candidates, reviewed relations, augmentation representatives/omissions, source groups and retained samples distinctly. Reconcile one terminal status per candidate, with multiple reason flags allowed. Include before/after class/source distributions, per-partition and per-fold sample/group support, imbalance ratios, domain tags, group-size outliers, cross-export photograph findings, split validation and raw checksum results.

Generate prioritized family-level risk queues plus seeded per-team/per-source contact sheets, showing parent, target outline/crop, IDs, original/canonical label and flags. Before split freezing, visual QA applies uniformly to the pool. After freezing, test contact sheets/reporting are integrity documentation only, not a means to choose caption prompts, models, thresholds or test membership. Missing season/event lineage and transformed originals must remain limitations in the report.

Unit/integration tests remain synthetic and offline: folder/mixed-box-polygon fixtures, geometry and clipping, unrelated classes, explicit review corrections, false similarity matches, aliases, augmentation families with multiple cars, excluded bridge nodes, deterministic replay, multi-class groups, impossible class support and deliberately leaking manifests. Reuse the foundation CPU tests/Ruff and verify existing CLI/default configuration remains compatible. Real-data acceptance includes risk-disposition completeness and sampled QA reporting and before/after raw SHA-256 comparisons; tests and automated policies never fabricate human decisions.

### Approved practical review refinement (5 December 2026)

All original numerical quality and split defaults remain configurable. Routine target side/area/boundary warnings do not mandate individual review. Use ten seeded QA samples per team per source (up to 200). Actual contact-sheet observations by an agent are labelled agent observations, never human review. Exclude unresolved label conflicts, annotated cross-team ambiguity and clipping-loss >10% with explicit reasons unless an actual decision corrects/accepts them. Do not automatically delete samples merely for a near-hash match: conservatively group all unreviewed similarity and weak filename-family links, preserving their uncertain status. Grouping and redundancy are distinct; collapse only exact same-label target copies or genuinely confirmed target variants.

A source group with more than 100 parent images is initially classed as oversized high risk and quarantined without inventing a reviewer decision. This configurable initial limit flags a large chain spanning over thirty three-version exports; it is a risk policy, not proof of duplication. Report its impact, uncertainty and excluded class counts, and never shrink groups to make splits pass. Human family decisions can later recover false-positive links/crops in a new version. Review estimates use 5-15 seconds per routine QA sample and 30-90 seconds per prioritized family, with actual counts measured first. These estimates are not measured reviewer throughput. No manual gate is added until this workload report is presented. A release can be finalized with zero human decisions when all retained risk cases have safe automated dispositions and the report clearly states the remaining semantic-label/crop and undiscovered-photo risks. Known issues found in sampled QA must be dispositioned, and systematic defects require expanded investigation rather than claims of exhaustive validation.

## Risks / Trade-offs

- [Unknown independent support per team] -> Measure source groups after curation; block the release with evidence if proposed support cannot be met. No promised final size.
- [Review workload from variants and filename collisions] -> Family contact sheets, stable IDs and replayable grouped decisions; no silent truncation or blind automatic deduplication.
- [Uncertain edges create large groups] -> Conservative grouping protects isolation but can prevent balanced splits; inspect links rather than weakening isolation.
- [dHash misses crops or collides on team renders] -> Full/crop/center-view comparisons, source overlap review and explicit false-match decisions; document residual leakage risk.
- [Crop quality/source style differs] -> One-target review, consistent padding, no additional stretching, domain tags and distribution reports; later evaluation must discuss renders/background shortcuts.
- [Truncation cannot be inferred reliably from coordinates] -> Treat boundary/area rules as review cues and record semantic visual decisions.
- [Ten-class support floor is not statistical assurance] -> Report actual support/uncertainty; adjust proposed policy only explicitly before freezing, without model/test feedback.
- [Manual input changes alter grouping and splits] -> Hash decision inputs, invalidate dependent drafts and create a new release version after freezing.

## Migration Plan

After separate implementation approval, add data modules/config/tests/docs without changing raw data or foundation contracts. Run inspect to produce evidence, report measured workload, apply conservative automated dispositions and any actual review inputs, then regenerate affected queues, then attempt finalization and independent validation. Preserve the existing raw baseline and take a fresh input inventory. Keep images and bulk outputs ignored while explicitly reviewing compact records for version control.

There is no migration of a prior curated release. Do not overwrite or delete original exports or frozen releases. If feasibility/review is blocked, retain draft reports and code with truthful task status; do not describe the dataset as ready. Captions and models start only under later authorized changes.

## Open Questions

- Actual retained counts, group support and class imbalance are measured outputs of this change; the proposed thresholds above provide an explicit default decision policy.
- The number of additional unflagged targets requiring inspection depends on what the initial seeded audit reveals; expand evidence collection if systematic problems appear.
- Original photographs, full augmentation lineage and season/event metadata may be unrecoverable from the exports. Record unknowns rather than infer facts or download replacements.
