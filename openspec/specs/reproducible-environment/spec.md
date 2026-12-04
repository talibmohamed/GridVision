# reproducible-environment Specification

## Purpose

Make the supported local execution environment reproducible and distinguish a usable GPU environment from an installation that only imports successfully.

## Requirements

### Requirement: Isolated supported interpreter
The project SHALL provide a documented setup that uses Python 3.12 in a repository-local virtual environment without modifying global Python packages.

#### Scenario: Clean Windows setup
- **WHEN** a developer follows setup from a checkout with Python 3.12 and the documented package manager available
- **THEN** the project is installed in its dedicated environment and its interpreter reports Python 3.12
- **AND** global Python packages remain unchanged

### Requirement: Locked dependency reproduction
The project SHALL version a dependency declaration and lockfile that fix resolved versions, artifact integrity information, and package sources. The documented frozen installation SHALL reject declaration/lockfile drift instead of silently resolving new versions.

#### Scenario: Reinstall from the lock
- **WHEN** a developer installs on the supported Windows platform from an unchanged lockfile
- **THEN** the resolved dependency versions and sources match the lockfile

#### Scenario: Declaration has drifted
- **WHEN** dependencies are changed without updating the lockfile and frozen setup is requested
- **THEN** setup fails with an instruction to deliberately regenerate and review the lockfile

### Requirement: Compatible GPU dependency distribution
The supported GPU installation SHALL install a mutually compatible CUDA-enabled deep-learning framework and vision package for Python 3.12 and the target NVIDIA hardware. It SHALL explicitly identify their package source and CUDA build and SHALL NOT silently substitute a CPU-only build.

#### Scenario: GPU environment installation
- **WHEN** the locked GPU environment is installed on the supported target
- **THEN** framework and vision imports succeed and the framework reports a CUDA build
- **AND** the dependency record identifies their compatible versions and source

### Requirement: Hardware diagnostic report
The project SHALL provide a diagnostic that reports interpreter, OS, framework and vision versions, framework CUDA build, CUDA availability, GPU name, total GPU memory, and NVIDIA driver version when available. Missing optional system information SHALL be represented explicitly rather than fabricated.

#### Scenario: Target laptop diagnostic
- **WHEN** the diagnostic runs in the project environment on the target laptop
- **THEN** it emits human-readable results and an equivalent machine-readable report
- **AND** reports the detected GPU and its measured memory without assuming a hard-coded model name

### Requirement: Verified device execution
The diagnostic SHALL distinguish inspection from required-GPU verification. Required-GPU verification SHALL perform and synchronize a small CUDA tensor operation, check its result, and exit nonzero if CUDA is unavailable or execution fails. It SHALL NOT fall back to CPU silently.

#### Scenario: Usable CUDA device
- **WHEN** required-GPU verification is requested with working CUDA support
- **THEN** the operation executes on CUDA, its result is correct, and verification succeeds

#### Scenario: CPU-only or unusable installation
- **WHEN** required-GPU verification is requested without working CUDA execution
- **THEN** verification fails with actionable environment or driver diagnostics

#### Scenario: CPU inspection
- **WHEN** inspection runs on a CPU-only host without requiring GPU execution
- **THEN** it reports GPU unavailability without claiming GPU verification succeeded

### Requirement: Setup preserves source data
Environment installation and hardware verification SHALL NOT modify raw datasets, generate captions, download pretrained model or embedding assets, or start training.

#### Scenario: Foundation verification only
- **WHEN** setup and hardware verification complete
- **THEN** raw dataset contents remain unchanged and no pretrained assets or training outputs have been generated
