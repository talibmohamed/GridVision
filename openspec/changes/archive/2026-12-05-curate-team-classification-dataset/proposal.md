# Proposal

## Why

GridVision's raw exports contain shared photographs, augmented variants, mixed box/polygon annotations, and leakage in their supplied splits. Roadmap step 2 must turn them into an auditable, car-centric dataset before captions or model comparisons can yield scientifically meaningful results.

## What Changes

- Ingest both immutable Roboflow exports, normalize ten historical team labels, parse boxes and polygons row-by-row, exclude unrelated classes, and derive one identified-car sample per target.
- Validate image decoding and geometry; apply configurable quality flags and record explicit review/exclusion reasons. Automate deterministic checks, produce stratified QA samples and prioritized family-level queues, and support replayable decisions/crop corrections only where useful. Report measured workload before requesting manual review.
- Detect byte/pixel duplicates jointly across sources; flag perceptual matches, shared photographs, and possible augmentation families for review. Keep all related parents and crops in source groups without treating similarity or generic filenames as proof of duplication.
- Preserve source paths, original labels/annotations, checksums, crop coordinates, transformations, and licensing/attribution. Select deterministic representatives for confirmed redundant targets while retaining useful distinct photographs and reporting imbalance.
- Publish a reproducible manifest only after declared automated risk dispositions, sampled QA reporting and ten-class feasibility checks. Reserve approximately 20% grouped test data and assign three stratified, group-aware development folds; verify group/parent/duplicate separation.
- Report class/sample/group distributions, processing and exclusion counts, duplicate statistics, inspection sheets, raw integrity, and split integrity. Determine final size from usable samples, without class-size caps or balancing by deletion.

## Capabilities

### New Capabilities

- `car-sample-curation`: Immutable two-source ingestion, normalized identified-car samples, geometry/quality review, exclusions, and sample provenance.
- `source-grouping`: Joint duplicate evidence, reviewed near-duplicate/augmentation relationships, deterministic redundant-target handling, and conservative source groups.
- `grouped-dataset-release`: Reproducible manifests, ten-class feasibility gates, frozen group-aware splits, and dataset quality/integrity reports.

### Modified Capabilities

None. Reuse the archived foundation's environment, runtime, configuration validation, logging, testing, and repository-hygiene contracts. Extending the known YAML schema and CLI does not change those contracts.

## Impact

Future implementation extends `src/gridvision` with small data modules and dataset CLI commands, adds a dedicated YAML configuration and synthetic tests, and documents the manual-review and release workflow. Small review/provenance/split records remain versionable; images, caches, contact sheets and full processing outputs remain ignored. Existing Pillow, NumPy, scikit-learn and YAML support are sufficient for the proposed CPU workflow; no GPU/model download or new service is required.

This proposal writes planning artifacts only. Implementation may inventory, crop, review, group and split data, but never changes raw files or their annotations. Caption generation/selection, embeddings, augmentation for training, model training/tuning, and the final academic report/presentation remain later roadmap steps. A clean ten-class release is conditional on actual unique-source support and review; no final sample count is promised.
