# experiment-runtime Specification

## Purpose

Give later GridVision experiments a common configuration and execution record so results can be interpreted and repeated within documented environment limits.

## Requirements

### Requirement: Validated central configuration
The runtime SHALL load a versioned YAML configuration, reject unknown keys and invalid values, and expose the fully resolved settings before computation. Missing or malformed files SHALL fail with useful location and field information.

#### Scenario: Valid configuration
- **WHEN** a valid project configuration is loaded
- **THEN** defaults and explicitly supplied values produce one serializable resolved configuration

#### Scenario: Invalid configuration
- **WHEN** a configuration contains an unknown field, unsupported device policy, or invalid seed value
- **THEN** validation fails before a run directory or computation is started and identifies the offending field

### Requirement: Stable and safe path interpretation
Relative configured paths SHALL resolve against the project root rather than the calling directory. Output destinations SHALL be rejected if their resolved locations fall within raw dataset storage. Standard path resolution SHALL be sufficient; no custom filesystem abstraction is required.

#### Scenario: Different calling directory
- **WHEN** the same configuration is loaded from two working directories with the same project root
- **THEN** it resolves the same data and output paths

#### Scenario: Output targets raw data
- **WHEN** a configured output resolves inside or equal to a raw dataset root
- **THEN** validation rejects it before writing any output

### Requirement: Explicit device policy
The runtime SHALL distinguish required-CUDA execution from explicitly selected CPU execution. A CUDA request without usable CUDA SHALL fail before computation rather than changing the configured device.

#### Scenario: GPU requested but unavailable
- **WHEN** a CUDA-configured execution starts without usable CUDA
- **THEN** it fails clearly without running the workload on CPU

### Requirement: Repeatable random initialization
The runtime SHALL initialize standard-language, numerical-library, and framework CPU/CUDA random generators from a recorded integer seed. It SHALL provide reproducible data-loader generator and worker initialization behavior for future callers.

#### Scenario: Repeated initialization
- **WHEN** supported CPU random generators are initialized twice with the same seed in the same environment
- **THEN** their corresponding generated sequences match

#### Scenario: Independent reproducible workers
- **WHEN** a data-loader generator and its workers are recreated with the same run seed and configuration
- **THEN** they receive repeatable initialization without assigning every worker the same random stream

### Requirement: Declared determinism policy
The runtime SHALL expose strict deterministic and relaxed policies, default to relaxed execution for exploration, record the effective backend settings, and document that identical seeds do not guarantee identical results across hardware or dependency versions. Strict mode SHALL surface unsupported nondeterministic operations as failures.

#### Scenario: Strict execution
- **WHEN** strict determinism is selected
- **THEN** deterministic backend controls are enabled and unsupported nondeterministic operations are not silently accepted

### Requirement: Isolated traceable run records
Each initialized run SHALL use a timestamp and UUID directory without overwriting an existing run. It SHALL store resolved configuration, seed and determinism policy, environment/hardware information, dependency-lock digest, command arguments, code revision and dirty status when available, and execution status. Missing revision information SHALL be explicit.

#### Scenario: Repeated run name
- **WHEN** two runs request the same descriptive name
- **THEN** they receive distinct output directories and retain separate records

#### Scenario: Checkout without Git metadata
- **WHEN** a run starts from an exported source tree
- **THEN** its record marks revision information unavailable and preserves the remaining metadata

### Requirement: Consistent logging lifecycle
Runtime initialization SHALL configure timestamped leveled console and UTF-8 file logs, structured run metadata, and a run-local TensorBoard event destination. Standard Python logging SHALL be used without duplicate handlers for sequential runs. Completion or failure SHALL flush and close managed resources and record the outcome.

#### Scenario: Successful foundation smoke run
- **WHEN** a foundation smoke run completes
- **THEN** its metadata indicates success and its logs and TensorBoard startup event can be read

#### Scenario: Failed managed run
- **WHEN** an exception occurs inside an initialized run
- **THEN** its failure is logged and recorded, resources are closed, and the error propagates to a nonzero command exit
