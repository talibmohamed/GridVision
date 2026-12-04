# Tasks

Implementation is authorized for this foundation only. Keep both raw datasets immutable. Do not curate data, benchmark captioners, download pretrained assets, train models, or archive this change.

## 1. Reproducible package and environment

- [x] 1.1 Record repository status and a complete raw-file membership, size, and SHA-256 inventory outside raw storage; verify both datasets are covered for the final comparison.
- [x] 1.2 Add the installable source package, CLI help, Python 3.12 pin, explicit compatible CUDA PyTorch/Torchvision sources, approved dependencies, uv lock and isolated environment; verify imports, frozen resync and stale-lock rejection, and document exact versions/setup in README.

## 2. Central configuration

- [x] 2.1 Implement safe YAML configuration with typed defaults, root-relative paths, device/determinism settings, and basic rejection of outputs inside raw storage; verify focused valid/invalid input and path tests.
- [x] 2.2 Expose configuration validation and document its fields and commands; verify installed CLI success/failure from outside the checkout using synthetic configuration.

## 3. Hardware diagnostics

- [x] 3.1 Implement human/JSON hardware reports and required-CUDA calculation with synchronization and no CPU fallback; verify focused CPU/unavailable-CUDA tests and safe output destinations.
- [x] 3.2 Add separately selected GPU tests and diagnostic/troubleshooting documentation; verify default test selection excludes GPU checks and reserve actual hardware execution for integration acceptance.

## 4. Randomness and determinism

- [x] 4.1 Implement Python/NumPy/framework seeding, generator and worker helpers, and relaxed-default/strict-opt-in policies; verify repeatable sequences, distinct worker seeds, and effective backend flags with synthetic tests.
- [x] 4.2 Document seed limits, optional process-start hash seeding and Windows worker conventions; verify both determinism policies remain selectable without requiring extra exploratory startup machinery.

## 5. Run metadata and standard logging

- [x] 5.1 Implement timestamp/UUID run directories, resolved config and metadata, standard Python console/file logging, TensorBoard events, and success/failure cleanup; verify readable records, sequential runs without duplicate logs, and propagated failures using temporary outputs.
- [x] 5.2 Expose synthetic smoke execution on the configured device and document outputs/TensorBoard viewing; verify a CPU CLI smoke run records results without data or pretrained assets and rejects unavailable requested CUDA.

## 6. Repository and development conventions

- [x] 6.1 Extend ignore rules while keeping source/config/locks/docs/OpenSpec and small manifests trackable; verify representative paths with Git ignore checks.
- [x] 6.2 Complete README/development documentation and concise OpenSpec context/rules, preserving all approved academic/roadmap decisions; verify YAML, OpenSpec instructions, and documented pytest/Ruff/dependency workflows without introducing lifecycle hooks.

## 7. Integration acceptance

- [x] 7.1 Run frozen setup, installed CLI/config validation, offline CPU tests and Ruff lint/format checks; verify successful commands with the spaced Windows checkout path and an unchanged lockfile.
- [x] 7.2 Run GPU tests, required-CUDA diagnostics and strict/relaxed CUDA smoke runs on the target laptop; verify real synchronized results and record exact hardware/software versions and readable run outputs.
- [x] 7.3 Compare the complete raw inventory before/after and inspect repository outputs; verify unchanged membership/sizes/checksums, no later-roadmap work, strict OpenSpec validation, and a final implementation report. Leave the change unarchived for user review.
