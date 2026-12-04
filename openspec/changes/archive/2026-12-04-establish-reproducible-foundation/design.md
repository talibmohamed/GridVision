# Design

## Context

See `proposal.md` for motivation and the three delta specifications for acceptance behavior. Repository inspection found only the academic PDF, two ignored raw dataset exports, `.gitignore`, and a default spec-driven OpenSpec configuration; no source, tests, README, or dependency declaration exists. The target is Windows with 32 GB RAM and an RTX 3070 Laptop GPU reporting 8192 MiB VRAM and driver 576.52. The inspected global interpreter has CPU-only PyTorch; it must not be reused as the project environment.

The academic PDF is authoritative. The approved experiment direction is recorded in section 8 below; this foundation provides infrastructure, not data or model implementations. Existing exported splits are unsuitable for direct reuse, and both sources contain shared-image risks.

The immutable source roots are `data/raw/F1 Car Teams.v1i.folder` and `data/raw/Formula One Car Detection.v3i.yolov8`. Preserve their bundled attribution and licensing metadata; later curation must carry it into provenance manifests.

## Goals / Non-Goals

**Goals:** Provide one documented environment workflow, small composable runtime utilities, real GPU verification, and offline infrastructure checks. Make run provenance useful before expensive experiments begin. Keep acceptance executable with synthetic tensors and temporary files.

**Non-Goals:** Implement future data/model modules, select a caption generator, guarantee bitwise reproducibility across environments, add deployment or distributed training, or implement hyperparameter searches merely because Optuna is installed. No raw-data transformation, model-weight download, or caption generation is part of this change.

## Decisions

### 1. Installable source layout and small CLI

Use a `src/gridvision` package with Hatchling as the build backend and a `gridvision` console entry point using the standard-library argument parser. Require Python `>=3.12,<3.13`. Keep foundational modules small: `cli`, `config`, `hardware`, `reproducibility`, and `runtime` (run metadata and logging). Defer data, captioning, model, training, and evaluation implementations until their changes.

Planned tracked files/directories:

```text
pyproject.toml                 package, dependencies, commands, test/lint settings
uv.lock                        generated dependency lock
.python-version                Python 3.12 interpreter selection
README.md                      PowerShell setup and project entry points
docs/development.md            detailed conventions and approved roadmap
configs/default.yaml           foundation defaults only
src/gridvision/                import-safe foundation modules
tests/                         synthetic CPU tests and marked CUDA checks
openspec/config.yaml           concise context and artifact rules, applied later
```

Planned ignored local locations: `.venv/`, `runs/`, `data/processed/`, `data/cache/`, `.cache/`, build and test outputs. `data/manifests/` remains trackable when later changes create small provenance and split records. Do not add placeholder modules implying future capabilities already work.

Alternative: notebooks and top-level scripts are quick to start but encourage working-directory assumptions and duplicated configuration. An installable package provides a stable base for both scripts and future notebooks without path manipulation.

### 2. uv project management with explicit CUDA sources

Use `pyproject.toml` plus a committed generated `uv.lock`, with development dependencies in a dedicated group. Create `.venv` with the selected Python 3.12 interpreter and use `uv sync --locked --group dev` for onboarding; verification commands use `uv run --locked` so they cannot silently repair a stale lockfile. Pin and document the uv version used to generate the lock and record it in environment metadata. Pin an available Python 3.12 patch release in `.python-version` during implementation and document that exact value.

Runtime dependencies: PyTorch, Torchvision, NumPy, Pillow, scikit-learn, Optuna, TensorBoard, and PyYAML. Development dependencies: pytest and Ruff; add no captioning or embedding runtime yet. Use safe YAML loading and an explicit typed schema built with standard-library facilities rather than introducing a configuration framework.

Select CUDA 12.6 wheels as the initial target for the observed driver and hardware. Configure the official `https://download.pytorch.org/whl/cu126` index as explicit, binding only `torch` and `torchvision` to it; obtain other dependencies from their normal source. Select an exact officially paired stable framework/vision release with Windows Python 3.12 wheels, then generate the lock during implementation. Record the selected pair and compatibility reference in development documentation. Do not fabricate a lockfile or promise untested exact package pins at proposal time. Actual tensor execution on this laptop is the acceptance gate; resolver success alone is insufficient.

Do not install a standalone CUDA toolkit, change the NVIDIA driver, or alter global Python to make acceptance pass. If the selected pair cannot execute on the observed target, diagnose and adjust compatible wheels within this design; report any required system-level change before making it. The lockfile describes the supported Windows environment; universal cross-platform support is not promised.

Alternatives: `pip freeze` alone does not capture intent or an explicit GPU source policy. Conda is viable but adds a second environment system. Unrestricted additional indexes or automatic backend selection make the selected GPU distribution less explicit.

References checked during planning:
- [PyTorch version-pair/CUDA installation matrix](https://pytorch.org/get-started/previous-versions/)
- [uv's explicit PyTorch index configuration](https://docs.astral.sh/uv/guides/integration/pytorch/)

### 3. Simple central configuration

Use safe YAML loading and a small dataclass schema. `configs/default.yaml` holds schema version, seed (42 by default, integer 0 through 2^32-1), device (`cuda`, or explicit `cpu`), determinism (`relaxed` by default, or `strict`), two raw roots, run root (`runs`), and log level. Reject unknown keys, invalid types, unsupported values, and missing/malformed files with useful messages. Resolve relative paths against an explicit project root (default current directory), including when called from elsewhere.

Use `Path.resolve()` and ordinary containment checks to prevent outputs inside raw storage. Do not build a filesystem service, link/junction framework, race-proof path machinery, or extensive adversarial filesystem tests. No configuration layering framework is needed. Serialize the effective settings for each run.

### 4. Hardware diagnostics and small CLI

Expose `gridvision config validate`, `gridvision doctor`, and `gridvision smoke`; each accepts `--project-root`, and commands reading configuration accept `--config`. `doctor` accepts `--require-cuda` and `--json-output`.

Report Python/platform/package versions, framework CUDA build, CUDA availability, GPU name/memory, and driver version through a bounded optional `nvidia-smi` query. Use explicit null/unavailable fields for missing information. Required-CUDA verification imports framework and vision, allocates a small GPU tensor, performs and checks a deterministic calculation, and synchronizes. Failure returns nonzero with actionable diagnostics and never falls back to CPU. Inspection alone can succeed on CPU while marking CUDA execution unverified. A requested JSON report preserves failure results outside raw storage.

Use no images, pretrained models, or network for diagnostics. A real GPU operation is stronger evidence than import or availability checks; training would add irrelevant complexity.

### 5. Reproducibility without obstructing exploration

Seed Python, NumPy, framework CPU and available CUDA RNGs. Provide a seeded generator and standard top-level worker initializer based on `torch.initial_seed()` for future Windows data loaders. Document the Windows entry-point guard.

Relaxed mode seeds RNGs but does not enforce deterministic algorithms; strict mode enables deterministic algorithms, disables cuDNN benchmarking, and sets required cuBLAS environment settings before CUDA use. Record actual backend flags and process `PYTHONHASHSEED`. Document optional PowerShell startup hash seeding; do not reject exploratory runs simply because it was not set. Strict unsupported operations raise; relaxed mode permits normal exploratory operations. Do not claim identical results across different hardware, library versions, or training pipelines. Test repeatable CPU RNG sequences and effective policy flags, with a small GPU repeatability check.

### 6. Standard logging and small run context

Create `runs/<UTC timestamp>-<uuid4>/` with ordinary exclusive directory creation. Do not add collision retry services or arbitrary run-name/path abstractions. Use a standard named Python logger with console and UTF-8 file handlers, replacing/closing its own handlers for sequential runs. Use a context manager to close logs and TensorBoard resources on success or exception; record status and propagate errors. Metadata JSON can be written normally; no atomic replacement layer is necessary for this local project.

Store `config.resolved.yaml`, `metadata.json`, `run.log`, and `tensorboard/`. Metadata includes schema version, run ID and timestamps/status, seed/policy and effective flags, CLI arguments, environment/package/hardware information, lockfile SHA-256, Git revision/dirty status when available, and explicit unavailable values. UTC timestamps and UUIDs identify runs; seeds identify random initialization, not run names.

The `smoke` command initializes the run context, performs a tiny synthetic operation on the configured device and writes a diagnostic scalar. It is not training. Keep imports free of IO, downloads, and execution. Abrupt termination can leave `running` metadata; explain this limitation instead of adding crash recovery.

### 7. Essential tests and repository conventions

Use pytest with synthetic fixtures and temporary directories. Default tests exclude a registered `gpu` marker. Cover valid/invalid config and basic raw-output rejection, repeatable seeds and policy flags, generator/worker seeding, diagnostic CPU/failure behavior, installed CLI invocation from outside the root, run metadata/log/TensorBoard output, and success/failure cleanup. Omit identifier collision injection, exhaustive missing-package/subprocess permutations, link/junction matrices, and other low-value infrastructure edge cases.

GPU tests are separately selected and run on the target laptop; a skip is not acceptance. Use the same locked environment for CPU tests, configure basic Ruff lint/format checks, and keep test execution offline and independent of real datasets. No CI platform, pre-commit hooks, coverage targets, or future model tests are introduced.

Extend `.gitignore` narrowly for environments, build metadata, test/lint outputs, caches, intermediate data, downloaded model/embedding assets, and runs. Keep source, docs, config, locks, OpenSpec, and future small `data/manifests` records trackable. Verify raw data through before/after membership, size, and SHA-256 inventories outside raw roots; this integrity check is not curation.

### 8. README and project-wide OpenSpec context are applied later

README provides working PowerShell commands for exact Python/uv prerequisites, frozen setup without activation dependence, diagnostic JSON and required-CUDA checks, CPU tests, lint/format checks, deterministic smoke execution, TensorBoard viewing, and intentional lock updates. Quote paths and support a checkout path containing spaces. Document recovery for accidentally using global CPU-only PyTorch without modifying that installation. Detailed conventions live in `docs/development.md`.

During implementation, replace the template-only `openspec/config.yaml` context with a concise account of the user-approved constraints, while preserving `schema: spec-driven`. Keep discoverable setup facts in the README. Do not introduce lifecycle hooks. Context and documentation must preserve:
- Academic PDF primacy; mathematical report, documented source, and final presentation.
- Ten historical team classes conditional on sufficient unique curated samples; use both named downloaded datasets; one identified car per sample; support boxes and polygons.
- Immutable raw data, retained provenance/licensing, joint cross-dataset deduplication/source grouping, and rebuilt splits.
- Python 3.12, CUDA PyTorch, Torchvision, scikit-learn, Optuna, TensorBoard; ResNet18/EfficientNet-B0 and GloVe LSTM/GRU comparisons; feature-concatenation fusion.
- Initially three grouped development folds and approximately 20% untouched grouped test data; macro-F1 for model selection, accuracy and other metrics for reporting; no tuning on held-out test data.
- Benchmark BLIP Base, Florence-2 Base, and Florence-2 Large; consider Qwen2.5-VL 3B only if hardware permits. Compare quality, visual informativeness, label leakage, throughput, and GPU memory before selection. No default winner or caption masking policy has been approved.
- Synthetic captions are derived representations; no promised fusion advantage.

Add short artifact-specific rules: proposals delimit the current roadmap step; specs use observable acceptance scenarios; designs address hardware/data/reproducibility risks; tasks identify relevant validation and preserve raw data. Planning does not authorize applying a change. Record the seven approved change names in development documentation, in order, and describe this change as foundation only.

Approved roadmap:
1. `establish-reproducible-foundation`
2. `curate-team-classification-dataset`
3. `generate-local-image-captions` (benchmark and select the generator before full generation)
4. `benchmark-image-classifiers`
5. `benchmark-recurrent-text-classifiers`
6. `evaluate-concatenation-fusion`
7. `produce-academic-deliverables`

Alternative: putting all implementation details in OpenSpec context would duplicate files and make future instructions noisy. Keep context concise and durable, with operational instructions in development docs.

## Risks / Trade-offs

- [CUDA wheel/driver incompatibility] -> Explicit official source and paired versions, followed by real execution on the laptop; no silent CPU acceptance or unapproved system changes.
- [Dependency and captioner compatibility evolves] -> Lock the foundation environment now; extend and revalidate dependencies during caption benchmarking rather than installing speculative model stacks.
- [Determinism reduces speed or rejects operations] -> Default relaxed mode and documented opt-in strict mode; record both policy and actual settings.
- [8 GiB GPU limits later models] -> Keep foundation checks tiny; caption benchmark decisions remain in their own change and may reject large candidates.
- [Raw paths and spaces on Windows] -> Root-relative interpretation, path quoting, ordinary path validation and a few representative path checks.
- [Locking cannot freeze drivers or hardware] -> Record those separately and limit reproducibility claims to the tested environment.
- [Abrupt process termination bypasses cleanup] -> Preserve incomplete run status and never count it as a successful run.

## Migration Plan

No application migration is required. After implementation is separately authorized: add tracked package/config/test/docs files, generate and review the dependency lock, create the isolated environment, verify CPU workflow and target GPU, then update README and OpenSpec context with the verified setup. Compare repository status and raw-data inventory before/after; perform no writes under raw roots. Do not use destructive cleanup of datasets or user environments for rollback.

If the implementation is rejected, revert only the foundation's tracked edits and leave raw data and pre-existing user files intact. Recreating `.venv` is optional and must target only the verified project environment. Planning artifacts remain available for review; this proposal itself performs none of these implementation steps.

## Open Questions

- Resolved during implementation: Python 3.12.16, uv 0.13.13, PyTorch 2.14.1+cu126 and Torchvision 0.29.1+cu126. Real CUDA execution on driver 576.52 passed. Exact resolved dependencies are in `uv.lock`; see `docs/foundation-validation.md` for acceptance evidence.
- Adequate unique samples per class and the caption benchmark winner remain later-roadmap decisions, not blockers to foundation implementation.
