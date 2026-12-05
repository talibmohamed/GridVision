# source-grouping Specification

## Purpose

Identify redundant or related source material jointly across datasets and prevent correlated photographs, variants and car crops from crossing evaluation boundaries.

## Requirements

### Requirement: Joint exact duplicate evidence
Grouping SHALL detect identical raw bytes and identical normalized decoded pixels within and across both sources and candidate crops. Duplicate evidence SHALL preserve every source alias. Identical parent photographs SHALL NOT imply that every car target in them is the same sample.

#### Scenario: Duplicate parent with multiple targets
- **WHEN** identical parent images contain distinct annotated cars
- **THEN** their aliases share parent evidence while distinct valid targets remain separately eligible

### Requirement: Perceptual similarity is candidate evidence
Grouping SHALL produce deterministic configurable near-duplicate candidates for whole images and target crops, including cross-dataset comparisons. Similarity scores and filename-family hints SHALL NOT automatically delete samples or establish confirmed duplicate identity.

#### Scenario: Similar renders of different cars
- **WHEN** a perceptual match flags visually similar but different team renders
- **THEN** a reviewer can mark them unrelated and both remain eligible

### Requirement: Explicit relationship resolution
Candidate relationships SHALL record confirmed same-photo, augmentation-family, other-related, unrelated or uncertain decisions with evidence. Family-level automated conservative grouping SHALL suffice for unreviewed candidates; manual pair-by-pair decisions SHALL NOT be required. Unresolved high-risk groups SHALL be explicitly quarantined when the configured risk policy requires it.

#### Scenario: Shared photograph across exports
- **WHEN** review confirms that a stretched folder image and a detection image derive from the same photograph
- **THEN** their parents and descendants receive a common source group despite different file checksums

#### Scenario: Relationship remains uncertain
- **WHEN** a candidate relationship has not been manually resolved
- **THEN** both endpoints are grouped conservatively and reported as automated uncertainty; a high-risk group can be quarantined with a stated reason

### Requirement: Transitive parent and crop isolation
Source groups SHALL include every crop of a parent, exact-parent and exact-target aliases, and transitive confirmed or conservatively unresolved relationships. Groups SHALL be derived before final sample selection so removing a redundant bridge record cannot separate related retained samples.

#### Scenario: Removed bridge connects retained samples
- **WHEN** two retained parents are linked through a redundant variant omitted from the final manifest
- **THEN** both remain in the same source group

### Requirement: Redundant target selection preserves useful diversity
Confirmed exact target duplicates and identified augmentation variants of the same target SHALL use a deterministic representative policy with alias and omission reasons. Distinct photographs and distinct cars SHALL NOT be removed merely to equalize class sizes or because they share a source group. Unresolved conflicting labels for the same target SHALL be conservatively excluded pending review.

#### Scenario: Several exported variants of one car target
- **WHEN** review confirms that variants represent the same original target
- **THEN** a reproducible representative is retained and omitted variants remain traceable, without claiming their count represents independent observations

### Requirement: Auditable source groups
Grouping SHALL publish stable group IDs, member IDs, relationship decisions and evidence, duplicate/augmentation counts, cross-source overlap findings, and unresolved uncertainty. The report SHALL state detection limits rather than claim exhaustive identification of all shared photographs or video frames.

#### Scenario: Rebuild grouping evidence
- **WHEN** the same source inventory, similarity policy and relationship decisions are replayed
- **THEN** the same group membership and representative choices are obtained with an explanation for every link and omission
