# Dataset curation implementation results

Change: `curate-team-classification-dataset` (approved and archived 5 December 2026).

Validated release identity: `2e499524895fae75035d0722`. Finalization independently reloaded and verified the saved artifacts before publishing validated status.

## Input and processed counts

Both exports were processed locally on CPU without new dependencies, model downloads, captions or training.

| Source | Raw images | Candidate car targets | Retained crops |
|---|---:|---:|---:|
| F1 Car Teams.v1i.folder | 812 | 812 | 807 |
| Formula One Car Detection.v3i.yolov8 | 19,503 | 19,061 | 17,292 |
| Total | 20,315 | 19,873 | 18,099 |

All 19,873 candidate crops were materialized; the release contains 18,099 retained RGB PNGs. Raw images and car targets are different units because a frame can have several annotations. The detection export contains 28,644 rows (16,167 boxes, 12,477 polygons), including 9,583 unrelated rows and 440 empty annotation files. The mapped car rows comprise 9,006 boxes and 10,055 polygons.

## Class distributions

Before means mapped candidate targets, not independent photographs. Group counts can overlap across teams when a group contains multiple classes.

| Team | Before | Retained | Retained source groups | Test samples |
|---|---:|---:|---:|---:|
| alfaromeo | 833 | 672 | 277 | 134 |
| alphatauri | 1,516 | 1,356 | 473 | 271 |
| alpine | 1,575 | 1,358 | 429 | 272 |
| astonmartin | 724 | 569 | 262 | 114 |
| ferrari | 3,054 | 2,878 | 930 | 575 |
| haas | 1,567 | 1,408 | 471 | 282 |
| mclaren | 3,099 | 2,858 | 892 | 572 |
| mercedes | 3,409 | 3,186 | 1,097 | 637 |
| redbull | 2,774 | 2,683 | 913 | 537 |
| williams | 1,322 | 1,131 | 420 | 226 |

Natural retained imbalance is 5.60:1 (Mercedes/Aston Martin). No balancing by deletion or target size cap was applied. Both sources contribute to all ten classes. Both source READMEs declare CC BY 4.0; their complete text, checksums, Roboflow attribution/version information and label mapping are preserved in `sources.json`. Upstream image rights are not independently verified.

## Exact and near-duplicate evidence

- 251 exact parent byte groups, also 251 decoded-pixel groups; 252 extra copies. 121 exact groups cross the supplied splits. No cross-source exact parent or exact-target group was found.
- 185 identical target-pixel groups with 185 extra copies. 173 target copies receive the terminal exact-duplicate exclusion; the other 12 copies already have quality/risk exclusions. These categories are not added twice.
- 10,777 parent near-candidate pairs (10,524 nonexact), including 66 cross-source pairs; 16,299 crop near-candidate pairs, including exact pairs. Threshold is dHash distance at most 5 on the recorded full/center or target views.
- 3,520 weak filename-family candidates; 4,828 source groups before final sample selection. 3,334 have multiple parents. Similarity and generic names are not proof of duplicate identity.
- Final retained evidence spans 4,324 conservative source groups, including 3,010 multi-parent groups; largest retained group has 93 parents. These are not proven independent physical photographs.
- Three shared AlphaTauri render pairs and one shared race photograph were visually inspected across exports. Different stretching can defeat byte identity; their source groups keep them together. No unreviewed near matches were deleted as duplicates.

## Quality outcomes

| Terminal exclusion | Targets |
|---|---:|
| exact_target_duplicate | 173 |
| review_excluded | 5 |
| review_family_excluded | 17 |
| unresolved_other_team_ambiguity | 261 |
| unresolved_oversized_group | 1,318 |

The 1,774 exclusions plus 18,099 retained samples reconcile to 19,873 candidates. Soft flags overlap: 675 small-side, 217 small-area, 9,348 boundary-contact, 812 folder QA flags and four slight coordinate repairs. No undecodable real images, malformed team geometry or missing image/label partners were observed. Semantic truncation cannot be inferred reliably from coordinates.

The three oversized groups have 104, 197 and 1,065 parents. Their 1,318 excluded targets are quarantined conservatively; the largest example visibly combines different scenes through transitive weak links. This costs useful data and does not establish that all members are duplicates or mislabeled.

## Actual review workload and decisions

- Initial measured workload: 200 stratified QA cells, 675 priority family cases, 261 high-risk target cases and three oversized groups. Estimated routine effort 16.7–50 minutes; reviewing every priority family would be 337.5–1,012.5 minutes (5.6–16.9 hours). These planning estimates were reported before any manual gate, and are not measured human throughput.
- Actual agent QA: all 200 routine cells, 40 additional detection targets (20 McLaren/20 Red Bull), 20 retained representative cells, representative shared-source comparisons and risk/group sheets. These are observations, not exhaustive ground truth; representative checks may overlap other samples.
- Seven genuine agent records: five ambiguous/composite folder target exclusions, and two suspicious label-family exclusions (8 parents/8 targets and 3 parents/9 targets). Together they exclude 22 targets. No speculative relabeling was performed. Zero human decisions; no fabricated human approvals.
- The 261 unresolved cross-team ambiguities and three oversized groups are excluded by explicit automated policy. No unresolved high-risk target is eligible for release. Remaining unreviewed relationships are conservatively grouped and reported as uncertainty. There is no mandatory pair-by-pair review of the thousands of low-risk candidates.

## Partitions

Test: 3,620 samples (20.0011%), 863 groups. Development: 14,479 samples, 3,461 groups. All five fixed-seed holdout candidates were feasible; deterministic count/size scoring selected candidate 1, without caption/model scores.

| Validation fold | Training samples | Validation samples | Training groups | Validation groups |
|---|---:|---:|---:|---:|
| 0 | 9,652 | 4,827 | 2,313 | 1,148 |
| 1 | 9,653 | 4,826 | 2,301 | 1,160 |
| 2 | 9,653 | 4,826 | 2,308 | 1,153 |

Every class appears in test and each validation fold. Minimum per-class group support is 54 in test and 66 across validation folds, above the configured minimum 5; overall class support ranges from 262 to 1,097 (minimum required 30). For fold k, training uses the other two development folds; the test set is excluded from all folds. Complete class/group tables are in the release `partitions.json` and `validation.json`.

## Validation and integrity

- Final offline CPU suite: **34 passed, 3 GPU tests deselected**. Curation uses CPU and no CUDA operation is required. Existing CLI/configuration tests passed.
- Ruff lint and format checks passed (24 Python files). No dependency or lock changes.
- Tests exercise mixed rows, clipping, malformed/oriented inputs, review corrections, stale decisions, exact cross-source evidence, preserved distinct cars, label conflicts, conservative bridges, confirmed augmentation aliases, multi-class group isolation, blocked feasibility, corrupt crop rejection, new-review invalidation and independent semantic replay.
- External raw inventory verification: **39,823 files unchanged** (814 folder-source files; 39,009 detection-source files). No additions, removals or changed sizes/SHA-256. Baseline: `.cache/integrity/curation-before.json`.
- Real-data finalization passed independent reload validation: zero source-group, parent or exact-pixel overlap across test/development or train/validation boundaries; saved relationship evidence and excluded bridge nodes remain isolated. Raw inventory, provenance and every retained crop checksum passed. Finalization took approximately 387 seconds, including native PNG copies and full integrity checks.
- First uncached inspection: 166.8 seconds; review replay after the actual decisions: 150.0 seconds; cached final review: 25.0 seconds; separate uncached reconstruction: 189.6 seconds (concurrent disk activity). Retained release crops occupy about 4.19 GB.
- Full separate release rebuild passed: identical release ID, byte-identical sample/group/source manifests, parent/target/review/inventory records and partitions; identical relationship arrays. Both releases independently validated every one of their 18,099 crop files against the identical recorded SHA-256 values. The separate release is at `data/interim/replay-manifests/2e499524895fae75035d0722`, with crops under `data/processed/replay/`. Detailed result: release `reproducibility.json`. Replay finalization took approximately 320 seconds.

## Contact sheets and evidence

Bulk evidence root: `data/processed/2e499524895fae75035d0722`. Compact versionable manifest root: `data/manifests/2e499524895fae75035d0722`.

- `contact_sheets/qa/01.jpg` through `10.jpg`: all 200 indexed routine cells.
- `contact_sheets/expanded/01.jpg` and `02.jpg`: additional targeted QA.
- `contact_sheets/retained/01.jpg`: 20 representative retained cells.
- `contact_sheets/high-risk/01.jpg`: sampled ambiguous-target examples.
- `contact_sheets/families/`: twelve prioritized representative group sheets with full membership in `groups.jsonl`.
- `contact_sheets/shared_sources.jpg` and `shared_photograph.jpg`: observed cross-source overlap.
- `report.json`, `report.md`, `class_distributions.csv`, `exclusions.csv`, `review_workload.json`, full candidate/provenance tables, raw inventory and compressed relationship edges retain the detailed evidence.

## Files created or modified

Created:

- `configs/dataset.yaml`.
- `src/gridvision/data/{__init__,common,settings,ingest,grouping,reporting,splits,pipeline}.py`.
- `tests/test_curation.py`.
- `docs/dataset-curation.md` and this results report.
- `data/reviews/curation.jsonl` and `data/reviews/qa-observations.json` (actual observed cell IDs and evidence references).
- `data/manifests/2e499524895fae75035d0722/{samples.jsonl,groups.jsonl,sources.json,release.json}`.
- Seven planning/tracking artifacts under `openspec/changes/curate-team-classification-dataset/` (proposal, design, tasks, metadata and three delta specifications).

Modified: `src/gridvision/config.py`, `src/gridvision/cli.py`, `README.md`, `docs/development.md`.

Bulk crops, processing reports, inventories, sheets, replay output, run metadata and caches were generated only in ignored derived locations. Existing ignore rules were verified for raw/processed/interim data, virtual environments, caches, runs and model weights; no rule change was needed. `openspec.zip` was left untouched. At initial delivery, archive/commit were deferred. Following explicit user approval,
the change was synchronized/archived on 5 December 2026 and committed as `7ac75f4`.

## Limitations and review boundary

Conservative grouping can over-group, while unknown original/video/augmentation lineage and missed partial overlaps can leave residual leakage. Unconfirmed variants remain correlated samples inside groups. Passing isolation validates the recorded evidence, not perfect real-world independence. Original export augmentations/stretching and mixed photos/renders/game screenshots/graphics remain; domain/season proportions are unknown. Sampled QA cannot guarantee every retained label or unique-car interpretation. Licensing evidence is preserved, not independently cleared. Source-aware per-group uncertainty and the natural class imbalance must be discussed in later academic evaluation.

The test set is now reserved for final evaluation. Do not select caption prompts, thresholds or models using test examples or results. New labels/grouping/review evidence or policy changes require a replacement release and invalidate compatibility with the current one. Captions, pretrained assets and training remain outside this change.

OpenSpec strict validation: all four active items passed (the change and three foundation specifications). All 19 implementation tasks are complete; the change was subsequently approved, synchronized and archived on 5 December 2026.
