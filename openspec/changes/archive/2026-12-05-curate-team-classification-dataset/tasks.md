# Tasks

Implementation is authorized for this curation change only. Use the three delta specs as acceptance contracts and `design.md` for proposed defaults. Code readiness does not substitute for real-data review or a validated release. Do not generate captions, download pretrained assets, train models, modify raw data, or implement another roadmap step.

## 1. Configuration, inventory and source labels

- [x] 1.1 Add the optional typed curation configuration and `configs/dataset.yaml` with CPU execution, the design's explicit label map, quality/similarity/split defaults and output/review paths; verify focused validation tests, compatibility with existing YAML/CLI commands, and documented threshold rationale.
- [x] 1.2 Reuse the raw-integrity inventory to capture both exports, original split locations, file hashes/sizes, source READMEs/YAML and licensing evidence; add ingestion records and ten-label normalization, verifying synthetic folder/detection mappings, unrelated-class counts, missing pairs and malformed/empty entries. Document source and provenance fields.

## 2. Geometry and sample quality

- [x] 2.1 Parse boxes and polygons row-by-row, including mixed files, and produce finite nondegenerate target extents with explicit clipping/orientation handling; verify synthetic mixed geometry, slight overshoot, invalid rows, edge clipping and nontrivial orientation cases while preserving original annotations.
- [x] 2.2 Extract deterministic RGB PNG target crops using declared rounding/padding without resizing, compute quality measurements/flags and retain reason-coded outcomes; verify tiny/area/boundary/truncation/other-team examples, crop checksums and retained provenance. Document hard failures versus review warnings.
- [x] 2.3 Define target review records for targeted sampled-QA findings, manual rectangles, label corrections and accept/exclude/unresolved outcomes; verify stale/conflicting decisions are detected and corrected samples get traceable stable identities without changing raw files. Document example review entries and one-car semantics.

## 3. Duplicate evidence and source groups

- [x] 3.1 Implement joint parent/target byte and decoded-pixel duplicate indexes with complete alias evidence; verify cross-source exact matches, identical parents with multiple distinct cars, and conflicting labels without silently discarding valid targets. Document duplicate-count units.
- [x] 3.2 Implement deterministic 64-bit dHash candidate generation for full images, target crops and centered views, plus weak filename-family hints using bounded comparisons; verify threshold/view records, cross-source transformed examples, false matches and generic filename collisions. Document candidate limitations and ensure no implicit deletion or result truncation.
- [x] 3.3 Implement relationship decision replay, transitive grouping including excluded bridge nodes, and deterministic same-target exact/augmentation representative selection; verify uncertain links group without deduplicating, unrelated matches remain eligible, multi-car families preserve distinct targets, and family aliases/reasons are reproducible. Document the distinction between source groups and redundant-target families.

## 4. Visual review workflow and CLI stages

- [x] 4.1 Generate indexed parent/outline/crop contact sheets for stratified team/source QA samples and prioritized label-conflict, ambiguous-target, suspicious-family and oversized-group cases, reporting measured counts/workload estimates before manual gates; verify IDs/labels/flags match decision records, image pages are readable, and audit selection is repeatable. Document JSONL authoring with no labeling service dependency.
- [x] 4.2 Add `dataset inspect` and `dataset review` orchestration reusing foundation configuration, logs and run metadata; verify synthetic end-to-end replay, new candidates after crop corrections, pending-review reporting and blocked readiness without fabricated decisions. Update README with implemented-stage commands and review responsibilities.

## 5. Manifest construction, splitting and independent validation

- [x] 5.1 Add portable candidate/retained/source/group/provenance records and deterministic release identity from inputs, policies, review digests and implementation/lock identity; verify order/root-independent rebuilds, alias recovery, source license evidence, changed-input versioning and immutable existing releases. Document compact versionable records versus ignored bulk artifacts.
- [x] 5.2 Implement measured ten-class/both-source feasibility, the fixed five-candidate grouped test selection policy and three grouped development folds using the configured seed; verify class/group minima, 20% target/tolerance, natural imbalance, multi-class groups, deterministic tie-breaking and explicit blocked output when constraints cannot be satisfied. Document that no model or caption metric enters splitting.
- [x] 5.3 Add `dataset finalize` and independent `dataset validate` checks that reload artifacts and verify sample coverage, checksums, review status, class support and group/parent/alias/family isolation for every partition/fold; verify intentionally leaking manifests fail and valid synthetic releases pass. Confirm no release marker is published before all gates and raw-integrity and automated risk-disposition checks succeed.

## 6. Reconciled reporting and regression checks

- [x] 6.1 Produce JSON/CSV statistics and a Markdown dataset report covering before/after distributions, source/domain composition, sample and group support per fold/partition, duplicate/family/exclusion counts, review/contact-sheet indexes, uncertainty, raw integrity and split integrity; verify outcome totals reconcile on synthetic fixtures and the report distinguishes raw files from independent source evidence.
- [x] 6.2 Complete the curation workflow/schema/default-policy documentation and run the existing plus new offline CPU suite and Ruff checks; verify default foundation commands and Git ignore behavior remain intact, no dependency/model downloads are introduced, and tests use synthetic data rather than real exports.

## 7. Real-data review and release acceptance

- [x] 7.1 Run the implemented inspect stage on both immutable exports and reconcile actual image/annotation/class/duplicate statistics with the exploration findings; verify valid provenance/licensing records, bounded processing and complete candidate/review reports. Record measured runtime and any differences without asserting a final sample size yet.
- [x] 7.2 Report actual candidate/family counts and estimated workload before imposing review, inspect stratified QA sheets and investigate representative shared photos; replay only genuine human/agent inputs and apply explicit conservative grouping/quarantine to unresolved high-risk cases. Verify that no exhaustive low-risk review or fabricated human decision is required and report remaining uncertainty.
- [x] 7.3 Attempt finalization on risk-dispositioned data and verify the actual ten-class/both-source support, approximately 20% frozen grouped test set, three supported development folds, independent split checks and complete reports/contact sheets; if infeasible, retain blocked evidence and leave release acceptance incomplete rather than dropping classes or relaxing policy silently.
- [x] 7.4 Rebuild with the same inputs/reviews/seed into a separate derived location and compare semantic manifest IDs, crops/checksums, representative choices, groups and splits; verify raw membership/sizes/SHA-256 remain unchanged, inspect versionable versus ignored outputs, and run strict OpenSpec validation. Present final counts, review limitations and release integrity for user approval without starting captions or training.
