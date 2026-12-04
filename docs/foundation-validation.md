# Foundation implementation validation

Validated on 4 December 2026 on the target Windows laptop. Change:
`establish-reproducible-foundation`, spec-driven. The implementation was approved
and archived on 4 December 2026. No dataset curation, caption generation, pretrained
model/embedding downloads, hyperparameter search, or training was performed.

## Installed environment

| Component | Observed version/value |
|---|---|
| Python | 3.12.16, isolated `.venv` |
| uv | 0.13.13 |
| PyTorch | 2.14.1+cu126 |
| Torchvision | 0.29.1+cu126 |
| Framework CUDA build | 12.6 |
| NVIDIA driver | 576.52, unchanged |
| GPU | NVIDIA GeForce RTX 3070 Laptop GPU |
| Reported GPU memory | 8,589,410,304 bytes, approximately 8 GiB |
| NumPy | 2.5.5 |
| scikit-learn | 1.9.1 |
| Optuna | 5.1.0 |
| TensorBoard | 2.22.0 |
| Pytest / Ruff | 9.2.0 / 0.17.6 |

The environment uses the available Codex-bundled Python 3.12.16 as its base;
`sys.prefix` points to the project `.venv`, and `sys.base_prefix` to that interpreter.
Global Python packages and system CUDA/driver installations were not changed.
uv was bootstrapped into ignored `.tools/`; caches are project-local.

`uv sync --locked --group dev --python 3.12.16` succeeds on resynchronization without
changing the lock. A copied manifest with an extra dependency was rejected by
`uv lock --check`: requirements differ and the lock needs updating. That check did
not edit the project declaration or lock. Runtime package pins, sources and hashes
are recorded in `uv.lock`.

## Checks and execution evidence

| Check | Result |
|---|---|
| Offline default CPU suite (`pytest -q`) | 19 passed; 3 GPU cases deselected |
| Explicit GPU suite (`pytest -q -m gpu`) | 3 passed; 19 CPU cases deselected; no skips |
| Ruff lint / format checks | Passed |
| Installed CLI configuration validation from outside checkout | Passed |
| Required-CUDA diagnostic | Passed, synchronized GPU result 1240.0 |
| Relaxed CUDA smoke | Completed on `cuda:0`, result 1240.0 |
| Strict CUDA smoke | Completed on `cuda:0`, result 1240.0 |
| Config, metadata, logs and TensorBoard event readback | Passed |
| Strict OpenSpec validation | Passed |

The diagnostic computes the sum of squares of integers 0 through 15 on CUDA,
compares it with 1240.0, and synchronizes. GPU tests additionally check repeatable
seeded GPU random sequences under both determinism policies. CPU tests exercise
configuration, RNG/backend settings, unavailable-CUDA failure without fallback,
run lifecycle and CLI behavior using synthetic inputs. Python socket connections
are disabled in tests; no raw datasets or pretrained assets are test fixtures.

Local evidence is ignored by Git: `runs/hardware.json`, the strict/relaxed timestamp
and UUID run directories under `runs/`, and `.cache/integrity/verification.json`.
The run records include configuration, lock digest, installed versions, hardware,
seed/backend flags, code-state availability, outcome, and readable TensorBoard events.

## Raw dataset integrity

All raw files were inventoried before implementation using relative path, byte size
and SHA-256, then reread and compared after the implementation:

| Dataset | Files checked | Added | Removed | Changed |
|---|---:|---:|---:|---:|
| F1 Car Teams.v1i.folder | 814 | 0 | 0 | 0 |
| Formula One Car Detection.v3i.yolov8 | 39,009 | 0 | 0 | 0 |
| Total | 39,823 | 0 | 0 | 0 |

These counts include every annotation and metadata file, not just images.
The baseline is `.cache/integrity/before.json`; do not overwrite it. The reusable
integrity script also refuses to overwrite an existing snapshot. Both raw exports
remain byte-for-byte unchanged relative to the baseline.

## Files created or modified

Created:

- `.python-version`, `pyproject.toml`, `uv.lock`, `README.md`, `configs/default.yaml`.
- `src/gridvision/__init__.py`, `__main__.py`, `cli.py`, `config.py`, `hardware.py`,
  `reproducibility.py`, `runtime.py`.
- `tests/conftest.py`, `test_cli.py`, `test_config.py`, `test_gpu.py`,
  `test_hardware.py`, `test_reproducibility.py`, `test_runtime.py`.
- `scripts/verify_raw_integrity.py`.
- `docs/development.md` and this validation record.
- Ignored local environment/tools/caches, integrity records, and synthetic run outputs.

Modified:

- `.gitignore` and `openspec/config.yaml`.
- Existing change `proposal.md`, `design.md`, `tasks.md`, and the
  `experiment-runtime` / `developer-workflow` delta specs, consistently simplifying
  the plan. The environment delta spec and change metadata were retained.

## Remaining limitations

- The supported lock target is Windows x64; other platforms are not validated.
- The acceptance runs predate the initial Git commit, so their metadata correctly
  records `revision: null` and `dirty: true`. Preserve those historical records;
  subsequent runs can record the committed foundation revision.
- Tests establish foundation behavior, not determinism or throughput for future
  training/captioning workloads. Strict mode can reject unsupported operations;
  relaxed mode remains the default. Cross-hardware/version bitwise equality is not promised.
- Run contexts are sequential; abrupt termination can leave incomplete metadata.
- Unique samples per team and caption-model quality/VRAM feasibility remain later
  roadmap decisions. No caption generator or masking policy has been selected.
