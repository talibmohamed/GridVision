# grouped-dataset-release Specification

## Purpose

Publish an auditable ten-team classification dataset whose manifests, source groups, evaluation partitions and processing reports can be independently reproduced and verified.

## Requirements

### Requirement: Reproducible release manifest
A release SHALL contain one row per retained identified-car sample with stable IDs, canonical class, parent/provenance references, crop artifact/checksum, source group, partition and development-fold assignment. Its identity SHALL cover raw inputs, label mapping, policies, review inputs and implementation version. Wall-clock run identifiers SHALL NOT change semantic sample or split identities.

#### Scenario: Equivalent rebuild
- **WHEN** unchanged input bytes, policies, reviews and implementation are rebuilt with the same seed
- **THEN** sample IDs, retained content, group membership and split assignments match, independent of absolute checkout location or processing order

### Requirement: Ten-class feasibility gate
Finalization SHALL require all ten mapped teams, support from both source datasets, and configured minimum distinct source-group support for each class and evaluation partition. It SHALL retain all usable nonredundant samples without arbitrary target sizes or balancing by deletion. Infeasibility SHALL produce an explicit blocked report rather than silently reducing scope.

#### Scenario: A class lacks independent groups
- **WHEN** curated samples cannot satisfy the declared per-class group-support rules
- **THEN** no valid ten-class release is published and the deficient classes/partitions are identified for discussion

### Requirement: Untouched grouped test partition
The pipeline SHALL reserve approximately 20% of retained samples for a group-separated test partition under a declared size tolerance. Assignment SHALL use only frozen curation/grouping inputs, class counts and the recorded split policy/seed. Test membership SHALL remain fixed after release and SHALL NOT be optimized using model or caption results.

#### Scenario: Test set allocation
- **WHEN** a feasible curated dataset is partitioned
- **THEN** test samples meet declared size/support constraints and share no source group with development samples

### Requirement: Three stratified grouped development folds
Development samples SHALL receive exactly one validation-fold index among three stratified, group-aware folds. For each fold, training SHALL consist of the other development folds, and test samples SHALL participate in neither training nor validation. Every fold SHALL satisfy declared class-support constraints.

#### Scenario: Select a development fold
- **WHEN** fold 1 is used for validation
- **THEN** validation contains only development-fold-1 samples, training contains development folds 0 and 2, and all test samples remain excluded

### Requirement: Independent split integrity validation
Finalization SHALL independently check sample coverage/uniqueness, valid labels and folds, artifact checksums, minimum support, and separation of source groups, parent identities and confirmed duplicate/family relationships. Unresolved high-risk cases without a safe automated disposition, stale decisions, or integrity failures SHALL block release. Exhaustive manual review of low-risk samples SHALL NOT be required.

#### Scenario: Leakage is introduced
- **WHEN** a manifest places related source members in different test/development or train/validation partitions
- **THEN** validation fails with the offending IDs and relationship evidence

### Requirement: Reconciled quality and distribution reports
Curation SHALL report before/after counts by class/source, samples and distinct groups per partition/fold, quality measurements, exclusions and duplicate/variant statistics, contact-sheet indexes, actual review workload/estimates, disposition origins, residual leakage risks, raw integrity and split validation. Counts SHALL distinguish parents, annotations, candidate targets, aliases and retained samples, with reconcilable outcome totals.

#### Scenario: Inspect class imbalance
- **WHEN** the final report is produced
- **THEN** it shows actual retained counts and independent group support without disguising augmented files as unique observations or discarding examples to force balance

### Requirement: Frozen release lifecycle
The pipeline SHALL distinguish draft outputs from validated frozen releases, refuse to overwrite a different release, and retain versioned review/split records. A later change to source groups, labels, quality policy or retained content SHALL require a new release identity and explicit invalidation of dependent experiment compatibility.

#### Scenario: New shared-source evidence after freezing
- **WHEN** new evidence connects groups across a frozen split
- **THEN** the existing release is reported invalid for affected evaluation and a reviewed replacement version is required, rather than silently editing its test membership
