# car-sample-curation Specification

## Purpose

Convert the two downloaded Formula 1 exports into validated, identified-car samples with replayable quality decisions and complete source provenance.

## Requirements

### Requirement: Immutable two-source inventory
Curation SHALL inventory both configured downloaded exports, record original split locations and raw file checksums, and write derived artifacts outside raw storage. Finalization SHALL fail if raw file membership, sizes or checksums differ from the input inventory.

#### Scenario: Both sources processed
- **WHEN** ingestion runs on the folder and detection exports
- **THEN** both appear in the inventory with source-relative paths and checksums, without reusing original split assignments for evaluation

#### Scenario: Raw input changes
- **WHEN** raw integrity verification detects a changed, added or removed file
- **THEN** finalization fails and reports the discrepancy rather than publishing a valid release

### Requirement: Explicit historical team mapping
Ingestion SHALL normalize the ten approved historical teams through a versioned explicit label map while preserving original labels and class IDs. Non-team annotations SHALL be counted and excluded; driver names SHALL NOT be converted to teams without explicit reviewed evidence.

#### Scenario: Mixed team and unrelated classes
- **WHEN** an image contains team, driver, safety-car and track annotations
- **THEN** only explicitly mapped team targets become candidate samples and other annotations retain exclusion/count records

### Requirement: Mixed geometry support
Ingestion SHALL distinguish bounding boxes from polygons per annotation row, including mixed files, and preserve the original numeric annotation. Malformed rows, unknown class IDs, missing image/label pairs, and empty annotation files SHALL be reported without inventing target labels.

#### Scenario: Mixed annotation file
- **WHEN** a label file contains a valid team box and a valid team polygon
- **THEN** both yield traceable target candidates using their respective geometry

### Requirement: One identified car per sample
Every retained sample SHALL identify one target car and its canonical team. Detection targets SHALL use bounded rectangular crops derived from their annotations. Folder labels SHALL supply initial target identity, assessed by stratified sampled QA; known ambiguous frames SHALL require correction or conservative exclusion.

#### Scenario: Multiple cars in a frame
- **WHEN** a frame contains cars from several teams
- **THEN** separate identified targets can be retained without assigning a single team label to the whole ambiguous frame

### Requirement: Validated image and crop geometry
Curation SHALL fully decode images, validate finite annotation coordinates and nondegenerate target extents, and record any permitted clipping or correction. Invalid geometry SHALL be quarantined or excluded with a reason; image orientation changes SHALL NOT silently invalidate annotation coordinates.

#### Scenario: Slight coordinate overshoot
- **WHEN** a finite coordinate exceeds a boundary within the configured repair tolerance
- **THEN** its original and corrected geometry and clipping amount are recorded and the resulting crop is revalidated

#### Scenario: Unusable target
- **WHEN** a crop has invalid coordinates, zero extent or an undecodable parent
- **THEN** it cannot enter the retained sample set without a valid explicit correction

### Requirement: Configurable quality policy
Curation SHALL validate and record quality thresholds and their rationale. Tiny, suspiciously small-area, boundary-touching, truncated or ambiguous targets SHALL receive explicit flags. Routine warnings SHALL use stratified sampled QA; unresolved high-risk cases SHALL be grouped or excluded with an explicit automated reason.

#### Scenario: Small boundary target
- **WHEN** a candidate violates a configurable size or boundary warning threshold
- **THEN** its measurements and flags are reported; routine warnings use sampled QA while high-risk cases receive a documented disposition

### Requirement: Replayable visual review
Curation SHALL produce identified parent/crop contact sheets and accept versioned review records for target acceptance, correction, exclusion and unresolved cases. The system SHALL report actual queue sizes and estimated workload before imposing review. Decisions SHALL identify their human, agent or automated origin; stale/conflicting decisions SHALL block affected samples.

#### Scenario: Reviewer corrects a target
- **WHEN** a reviewer supplies a valid crop correction for a folder-labeled image
- **THEN** the correction is reapplied reproducibly while the raw image and original label remain unchanged

### Requirement: Complete sample provenance
Candidate and retained records SHALL preserve source dataset/version/path, original split/labels, raw image and annotation checksums, geometry, effective crop, derived checksum, transformation history, quality/review status, and licensing/attribution evidence. Exclusions SHALL retain stable IDs and reason codes.

#### Scenario: Trace a derived crop
- **WHEN** a retained sample is selected by its stable ID
- **THEN** its parent, annotation or manual target definition, transformations, decisions and source licensing can be recovered
