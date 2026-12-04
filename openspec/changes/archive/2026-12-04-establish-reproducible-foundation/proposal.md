# Proposal

## Why

GridVision has approved its academic scope but currently has no Python package, isolated CUDA environment, or shared experiment infrastructure. A reproducible foundation is needed before dataset curation and model comparisons so later results can be traced to their configuration, dependencies, hardware, and randomness settings.

## What Changes

- Establish an installable Python 3.12 package using a modular `src/gridvision` layout, a dedicated `.venv`, and documented Windows PowerShell commands.
- Adopt uv-managed dependency resolution and a committed lockfile, explicitly sourcing compatible CUDA-enabled PyTorch and Torchvision wheels; include scikit-learn, Optuna, TensorBoard, and lightweight configuration/test dependencies.
- Add a hardware diagnostic with machine-readable output, CUDA tensor-operation verification, and clear failure when GPU execution is required but unavailable.
- Introduce validated centralized YAML configuration, explicit seed/determinism policies (relaxed by default, strict opt-in), and timestamp/UUID run directories with metadata, standard Python logs, and TensorBoard conventions.
- Establish offline CPU tests and separately selected GPU smoke tests without reading raw datasets or downloading pretrained assets.
- Extend ignore rules while keeping source, configuration, lockfiles, provenance manifests, and OpenSpec artifacts versionable.
- Document setup, verification, development commands, academic scope, and the remaining six roadmap changes in the README and development conventions. Populate project-wide OpenSpec context and artifact rules during implementation.

## Capabilities

### New Capabilities

- `reproducible-environment`: Isolated Python dependency installation and explicit verification of the supported CUDA execution environment.
- `experiment-runtime`: Validated configuration, repeatable random initialization, and traceable local run records.
- `developer-workflow`: Installable package structure, offline verification, repository hygiene, and documented project/OpenSpec development conventions.

### Modified Capabilities

None. The project currently has no durable specifications.

## Impact

Implementation will introduce package/configuration/test/documentation files and update `.gitignore` and `openspec/config.yaml`. It will create a local environment and ignored diagnostic/run outputs when the documented commands are executed. This proposal creates planning artifacts only; setup and configuration changes remain implementation tasks.

Raw datasets and their annotations remain unchanged. Dataset normalization, cropping, deduplication, source grouping, split generation, caption benchmarking/generation, embedding/model downloads, training, tuning, and academic deliverables belong to subsequent changes. No caption generator is selected: BLIP Base, Florence-2 Base, and Florence-2 Large remain benchmark candidates, with Qwen2.5-VL 3B conditional on hardware feasibility.
