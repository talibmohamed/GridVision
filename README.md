# GridVision

See [HANDOVER.md](HANDOVER.md) for teammate setup, the caption ZIP restoration
instructions, exact text-model inputs and the remaining roadmap.

## Image classifier milestone

`configs/images.yaml` selects the frozen crop release and development-only image
benchmark. Both ResNet18 and EfficientNet-B0 use ten-class heads, 224-pixel inputs,
their ImageNet normalization/interpolation and mild spatial augmentation only in
training. Each original validation fold is paired with the other two development
folds; held-out images and captions are never loaded. Cross-entropy class weights
are `N / (10 * training_class_count)`, computed separately for each training fold.
See [the image milestone](docs/image-classifiers.md) for the recipe and mathematics.

Run `.venv/Scripts/python.exe -m gridvision images smoke`, then
`./scripts/start_image_benchmark.ps1` for the six sequential independent experiments.
The launcher prints a `Get-Content ... -Tail 30 -Wait` monitoring command. Use
`./scripts/start_image_benchmark.ps1 -Resume` after an interrupted process has exited.
`images report` regenerates metrics and figures from saved predictions. These image
commands are implemented; the dated results report distinguishes preflight from
actual completed experiments. The test suite can use a fresh project-local
`--basetemp runs/<unique-test-directory> -p no:cacheprovider` when system temporary
directories are restricted.

Academic Formula 1 team classification from images and generated descriptions.
The primary requirements are in `DeepLearning-Project-2025.pdf`.

The reproducible foundation and dataset curation commands are implemented.
The frozen Qwen3 synthetic caption corpus is generated; see the
[corpus validation and results report](docs/caption-corpus.md) and
[caption workflow](docs/caption-workflow.md). All six image-classifier experiments
are complete: EfficientNet-B0 reaches mean grouped development macro-F1 0.9653,
compared with 0.9394 for ResNet18. See the [image milestone](docs/image-classifiers.md)
for fold variability, measured costs and limitations. Held-out images remain unused.
The user approved EfficientNet-B0 and the completed benchmark; specifications are
synchronized and the change is archived at
`openspec/changes/archive/2026-12-28-benchmark-image-classifiers/`.
See [dataset curation workflow](docs/dataset-curation.md) for commands, configurable
quality defaults, review provenance and grouped release validation.
The [real-data curation results](docs/dataset-curation-results.md) record measured
counts, sampled QA, split support and remaining limitations.

## Environment

Target: Windows x64, Python 3.12.16, NVIDIA RTX 3070 Laptop GPU (8 GiB).
Use uv 0.13.13 and the committed `uv.lock`; do not install into global Python.
PyTorch and Torchvision use their explicit official CUDA 12.6 package index.

Verified: Python **3.12.16**, uv **0.13.13**, PyTorch **2.14.1+cu126**,
Torchvision **0.29.1+cu126**, framework CUDA runtime **12.6**, NVIDIA driver
**576.52**. The lock targets Windows x64 and records wheel sources and hashes.
No separate CUDA toolkit, global Python changes, or pretrained assets are needed.

## PowerShell setup and verification

```powershell
$projectRoot = (Get-Location).Path
# Optional project-local bootstrap if uv is not already installed:
python -m pip install --target .tools uv==0.13.13 --cache-dir .cache/pip
$uv = Join-Path $projectRoot '.tools/bin/uv.exe'
$env:UV_CACHE_DIR = Join-Path $projectRoot '.cache/uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $projectRoot '.cache/python'
& $uv sync --locked --group dev --python 3.12.16
& $uv run --locked gridvision config validate --project-root $projectRoot
& $uv run --locked gridvision doctor --project-root $projectRoot --require-cuda --json-output runs/hardware.json
& $uv run --locked pytest -q
& $uv run --locked pytest -q -m gpu
& $uv run --locked ruff check .
& $uv run --locked ruff format --check .
& $uv run --locked gridvision smoke --project-root $projectRoot
& $uv run --locked tensorboard --logdir runs
```

If uv is already available at the pinned version, set `$uv = 'uv'` instead.
An existing Python 3.12.16 executable can be selected with `--python 'C:/path/to/python.exe'`.
Initial implementation used Codex's available bundled interpreter; uv can provision
the pinned version on other machines. Initial setup needs network; tests and diagnostics
do not. Activation is unnecessary. The installed command also works from elsewhere:
`& "$projectRoot/.venv/Scripts/gridvision.exe" config validate --project-root $projectRoot`.

The default pytest suite uses synthetic inputs and temporary files, blocks Python
socket connections, and excludes GPU tests. A GPU test skip is not acceptance.
`doctor --require-cuda` runs and synchronizes a real tensor calculation and fails
without CPU fallback. Without that flag, inspection does not claim execution passed.
Missing optional system/Git information is recorded as unavailable. If CPU-only
PyTorch appears, check the interpreter path, frozen sync, and CUDA wheel versions
before considering driver changes; do not modify global Python to fix the project.

## YAML settings and run records

`configs/default.yaml` is the single entry point. Relative paths, including `--config`,
resolve against `--project-root` (current directory by default). Invalid settings
fail before output creation. The schema contains:

| Field | Default / accepted values |
|---|---|
| `schema_version` | `1` |
| `seed` | `42`; integer 0 through 2^32-1 |
| `device` | `cuda` or explicit `cpu`; no silent fallback |
| `determinism` | `relaxed` (default) or `strict` |
| `raw_roots` | Two downloaded source directories |
| `run_root` | `runs`; output inside raw storage is rejected |
| `log_level` | `INFO`; standard Python log levels supported |

Copy the YAML outside raw storage, change fields, and pass `--config <file>` for
explorations. Both policies seed Python, NumPy and PyTorch. Strict mode enforces
deterministic algorithms and disables cuDNN benchmarking; unsupported operations
raise. Relaxed mode permits exploratory operations. Seeds do not guarantee identical
results across hardware, versions, or future training pipelines.

Optionally set `$env:PYTHONHASHSEED = '42'` before starting Python for repeatable hash
randomization. Setting it inside Python has no retroactive effect. Actual startup
settings and backend flags are recorded without blocking exploration.

Each smoke invocation creates a timestamp/UUID directory containing resolved YAML,
`metadata.json` (versions, device, seed/backend flags, arguments, lock digest, Git
state and outcome), standard `run.log`, and TensorBoard events. It only computes a
synthetic sum of squares. Abrupt termination may leave status `running`, which is
incomplete evidence. Run contexts are intended for sequential use.

## Raw integrity and dependency updates

Keep both downloaded exports unchanged. Snapshot all raw filenames, sizes and SHA-256
values before work and verify afterward; never replace the baseline to make checks pass:

```powershell
& $uv run --locked python scripts/verify_raw_integrity.py snapshot --manifest .cache/integrity/before.json
& $uv run --locked python scripts/verify_raw_integrity.py verify --manifest .cache/integrity/before.json
```

Verification is read-only for raw data and fails on added, removed or changed files.
Acceptance results are recorded in `docs/foundation-validation.md`; full manifests
and diagnostic/run records remain local ignored artifacts.

To update dependencies intentionally, edit `pyproject.toml`, run `& $uv lock`, review
the declaration and lock changes, then sync and repeat CPU/GPU verification. Routine
setup uses `--locked`, which rejects stale declarations instead of updating the lock.
Do not hand-edit `uv.lock` or add untracked pip packages to `.venv`. Apply style fixes
with `ruff check . --fix` and `ruff format .` through uv.

See [development conventions and approved roadmap](docs/development.md).
The approved foundation change is archived at
`openspec/changes/archive/2026-12-04-establish-reproducible-foundation/`.
Its requirements are synchronized into `openspec/specs/`. Foundation and dataset
curation are archived. The caption change is archived at
`openspec/changes/archive/2026-12-27-generate-local-image-captions/`, with its
specifications synchronized and the two unexecuted historical conditional tasks preserved. The
[saved-pilot assessment](docs/caption-quality-final.md) stopped Florence generation;
the [bounded quantized benchmark](docs/caption-gguf-benchmark.md) also found no
candidate passing all quality gates. The isolated portable CUDA backend leaves the
Python lock unchanged. A separately approved [text feasibility diagnostic](docs/caption-text-feasibility.md)
obtained macro-F1 0.769 for Qwen3 and 0.660 for Florence v6 on 1,000 grouped
development samples. Following explicit utility-based acceptance and a final reserved
confirmation, the exact Qwen3 policy produced all 18,099 captions. Earlier quality
failures remain preserved; operational coverage does not establish semantic perfection. See the
[caption workflow](docs/caption-workflow.md) for commands and authorization boundaries.
