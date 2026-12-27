# Spec Delta

## Purpose

Publish aligned raw and de-identified English captions with a frozen generation policy, complete provenance and independently checked coverage of the unchanged curated dataset.

## ADDED Requirements

### Requirement: Separate raw and cleaned captions
The corpus SHALL preserve raw generated captions unchanged and store cleaned English primary-experiment captions separately. Cleanup SHALL be deterministic, versioned and traceable, retaining useful visible color, pattern, bodywork and component descriptions. Failed, non-English, empty or unusable cleaned text SHALL be explicitly reported rather than silently replaced or dropped.

#### Scenario: Cleaning removes all informative content
- **WHEN** a caption becomes empty or identifier-only after cleaning
- **THEN** its raw caption remains available and the unusable primary caption is flagged without claiming complete usable coverage

### Requirement: Consistent explicit identifier masking
Primary captions SHALL mask explicit team names, driver names and directly identifying sponsor names using one frozen global policy independent of each sample's true class. Alias matching and replacement behavior SHALL be versioned and audited. Generic visual words SHALL remain usable. Masking SHALL NOT be described as proof that all class information has been removed.

#### Scenario: Identifier overlaps a visual word
- **WHEN** a caption contains a visual color word and a known team or sponsor identifier
- **THEN** cleaning masks identifying spans consistently while preserving the visual description and recording the matched rules

### Requirement: Frozen policy before held-out generation
Held-out test captioning SHALL require a frozen selection covering the model/processor revisions, prompts, generation and preprocessing profiles, cleaning rules and environment identity. Test evidence SHALL NOT select or revise that policy. Unfrozen or mismatching requests SHALL fail before test inference.

#### Scenario: Test request uses a changed prompt
- **WHEN** a test generation request differs from the accepted frozen configuration
- **THEN** it is rejected and no test caption is generated under the changed policy

### Requirement: Complete caption-to-sample alignment
A complete corpus SHALL provide exactly one successful raw caption and one usable cleaned caption per retained sample, retaining existing group, partition and fold references without mutation. Partial runs SHALL identify all missing, failed or unusable rows and SHALL NOT claim completion. Duplicate content reuse SHALL preserve separate sample records and provenance.

#### Scenario: One sample fails generation
- **WHEN** all other samples finish but one remains failed
- **THEN** the manifest reports partial coverage and identifies the failed sample without dropping it from the dataset or substituting another sample

### Requirement: Immutable independent caption release
Caption releases SHALL be separate from raw and curated dataset artifacts and identify the source release, frozen policy and caption content. Independent validation SHALL reload records, verify coverage, checksums, policy consistency and unchanged dataset/split identities before marking a corpus complete. Different caption policies SHALL NOT overwrite previous releases.

#### Scenario: Caption output targets a dataset directory
- **WHEN** a caption destination resolves inside raw storage or the frozen curated release
- **THEN** the request fails before writing and reports the protected destination

#### Scenario: Incompatible join or policy
- **WHEN** a caption manifest contains a stale crop checksum, duplicate ID or a row from a different policy
- **THEN** independent validation rejects completion with the offending record identified

### Requirement: Quality and correlation reports
Reports SHALL reconcile generated/failed/unusable counts, raw/cleaned lengths and identifiers, masking effects, repetitive/generic text, and repeated captions within and across source groups. They SHALL preserve grouped evaluation boundaries and document synthetic-caption dependence, sampling limitations, residual identifier risk and unknown pretraining overlap. Text similarity alone SHALL NOT rewrite image groups.

#### Scenario: Frozen test diagnostics find a problem
- **WHEN** post-generation test integrity diagnostics find an unknown identifier or quality anomaly
- **THEN** the report records the issue and release status without using that test evidence to tune the model, prompt or cleaning policy


### Requirement: Preserve failed policies and guard follow-up acceptance
The follow-up SHALL preserve all earlier benchmark, raw-caption, review and failed-cleaning evidence. It SHALL keep raw and minimally sanitized text separate, audit identifiers/numbers/placeholders and flag violations or insufficient visual content without escalating semantic cleanup or invented replacements. Screening success SHALL NOT waive full usable coverage, modify the frozen release or imply renewed production permission.

#### Scenario: A model passes screening by abstaining on low-information crops
- **WHEN** safe abstentions improve hallucination metrics but retained samples still lack usable captions
- **THEN** the report retains total-population coverage deficits and requests a later reviewed policy decision instead of publishing a complete corpus or silently excluding those samples

#### Scenario: Follow-up exploration finishes
- **WHEN** feasibility and planning artifacts are ready for review
- **THEN** implementation, downloads, inference, production freeze, full/test generation, classifier training and archive remain unexecuted

### Requirement: Diagnostic captions preserve imperfect coverage
The diagnostic SHALL retain every selected sample and separate raw/clean text, including failed/empty/unusable rows. Qwen3 SHALL use minimal global identifier/number deletion independent of true labels; Florence SHALL use unchanged v6. Reports SHALL audit identifiers/placeholders/shortcuts without escalating semantic cleaning or claiming full usable coverage. Diagnostic artifacts SHALL remain separate from datasets and earlier results.

#### Scenario: Diagnostic cleaning removes all text
- **WHEN** identifier filtering or v6 cleaning yields an empty document
- **THEN** its raw caption and edit/failure evidence remain preserved and the classifier evaluates the sample without fabricated fallback text

### Requirement: Utility-selected operational corpus completion
The accepted Qwen3 corpus SHALL retain all 18,099 samples with separate raw/clean text and unchanged source groups/folds/partitions. Independent validation SHALL check coverage, mappings, crop checksums, frozen identifiers/cleaning and raw/release integrity. Reports SHALL distinguish operational usable-proxy coverage from unverified semantic perfection, preserving every failure/retry and earlier failed experiment. No test-driven optimization is permitted.

#### Scenario: A retained sample lacks usable text
- **WHEN** raw generation fails or cleaned text is empty/unusable
- **THEN** its row remains present, complete-usable status is withheld and the reported partial result does not silently exclude or replace it
