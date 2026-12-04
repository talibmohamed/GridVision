# developer-workflow Specification

## Purpose

Provide a documented, testable development workflow that protects source datasets and carries the approved academic and experimental constraints into future changes.

## Requirements

### Requirement: Installable modular project
The project SHALL provide an installable package whose foundation commands work outside the repository working directory. Imports SHALL NOT start experiments, inspect datasets, create output files, or download external assets.

#### Scenario: Installed package use
- **WHEN** a developer invokes a documented foundation command from another directory using the project environment and explicit project root
- **THEN** the installed package is discoverable without editing the module search path

#### Scenario: Import without side effects
- **WHEN** the installed package is imported
- **THEN** no dataset access, run creation, external download, or training occurs

### Requirement: Offline default verification
The default test suite SHALL use focused synthetic checks and run without a GPU, network access, raw datasets, pretrained models, or embedding files. Hardware-dependent tests SHALL be separately selectable and SHALL NOT turn missing GPU hardware into a misleading verification success.

#### Scenario: CPU-only developer tests
- **WHEN** the documented default test command runs on a CPU-only host with installed dependencies
- **THEN** foundation tests run using synthetic inputs and temporary outputs without external resources

#### Scenario: Required hardware check
- **WHEN** a developer requests required-GPU verification on a CPU-only host
- **THEN** it fails even if the default CPU tests passed

### Requirement: Repository hygiene
Version-control rules SHALL exclude environments, caches, datasets, model/embedding assets, build products, test artifacts, and run outputs while keeping source, dependency locks, configuration, tests, documentation, OpenSpec artifacts, and small provenance/split manifests trackable.

#### Scenario: Generated and reviewable files
- **WHEN** representative environment, dataset, cache, run, lockfile, configuration, and manifest paths are checked against ignore rules
- **THEN** generated assets are ignored and the reviewable project records are not ignored

### Requirement: Documented setup and development
The README and development conventions SHALL document supported Windows hardware/software, isolated frozen setup, GPU diagnosis and recovery guidance, configuration, seed/determinism limits, logs, tests, and dependency updates. Commands SHALL distinguish already-implemented foundation behavior from future project work.

#### Scenario: New developer onboarding
- **WHEN** a developer follows documented PowerShell commands on the supported laptop
- **THEN** they can install the locked environment, verify CUDA, run offline tests, and inspect a foundation smoke-run record without accessing raw data

### Requirement: Approved project direction remains visible
Project documentation SHALL record the academic PDF as the primary requirement source and preserve the approved seven-change roadmap. It SHALL distinguish approved experimental choices from caption-model selection and sufficient-unique-sample feasibility, which remain unresolved.

#### Scenario: Future model planning
- **WHEN** a contributor reads the project direction
- **THEN** they find the approved ten-class conditional scope, two source datasets, car-centric samples, box/polygon support, grouped evaluation, selected comparison architectures, and primary macro-F1 metric
- **AND** they find all approved caption benchmark candidates without an asserted winning generator or guaranteed fusion improvement

### Requirement: Project-wide OpenSpec conventions
The OpenSpec project configuration SHALL provide concise project context and artifact-specific development rules covering immutable raw data, provenance, leakage-aware evaluation, reproducibility, academic alignment, and separation of planning from implementation. It SHALL preserve the configured schema and SHALL NOT trigger implementation through lifecycle hooks.

#### Scenario: Subsequent change instructions
- **WHEN** OpenSpec instructions are requested after foundation implementation
- **THEN** they expose relevant project constraints and artifact rules while leaving the spec-driven schema intact

### Requirement: Foundation scope is verifiable
Foundation acceptance SHALL verify environment/runtime/development behavior without curating data, creating dataset splits, benchmarking captioners, downloading pretrained assets, or training models. Raw files SHALL remain unchanged.

#### Scenario: Foundation acceptance review
- **WHEN** the implementation tasks and checks are complete
- **THEN** all changes are attributable to foundation infrastructure and documentation, with no raw-data edits or later-roadmap experiment outputs
