# GridVision handover

Private repository: https://github.com/talibmohamed/GridVision. The `cnn-complete`
tag marks this handover. This is a university project: keep ordinary, explainable
PyTorch code and the existing OpenSpec roadmap. **RNN implementation has not started.**

## Current status

- Foundation, two-source dataset curation, frozen captions and CNN benchmarking are complete and archived.
- Dataset release: `2e499524895fae75035d0722`; 18,099 samples, 4,324 source groups,
  14,479 development samples and 3,620 untouched held-out samples.
- Original development validation-fold sizes: **4,827 / 4,826 / 4,826**. Never
  regenerate partitions, group IDs, class mappings or captions.
- Six actual RTX 3070 experiments selected **EfficientNet-B0**: macro-F1
  **0.9653 ± 0.0051**, versus ResNet18 **0.9394 ± 0.0049**, over the same three
  grouped folds. Batch 32; 4.86 hours wall time. These are development results.
- [CNN report and mathematics](docs/image-classifiers.md),
  [compact results](results/image-classifiers/baseline-v1/summary.json),
  [caption completion report](docs/caption-corpus.md),
  [dataset report](docs/dataset-curation-results.md).
- Qwen3 captions are operationally complete, with known visual mistakes and
  preserved earlier failed quality gates. Downstream utility does not prove caption correctness.

## Windows repository setup

Repository access must be granted by the owner. Authenticate using GitHub CLI;
never copy credentials, `.env`, a virtual environment or model caches into Git.

```powershell
gh auth login
gh repo clone talibmohamed/GridVision
Set-Location GridVision
git checkout cnn-complete
# Pinned project-local uv bootstrap; do not install project packages globally:
python -m pip install --target .tools uv==0.13.13
$uv = Join-Path (Get-Location) '.tools/bin/uv.exe'
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.cache/uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location) '.cache/python'
& $uv sync --locked --group dev --python 3.12.16
```

The lock targets Windows x64, Python 3.12 and CUDA PyTorch/Torchvision. Verified
training used PyTorch 2.14.1+cu126, Torchvision 0.29.1+cu126 and an RTX 3070 Laptop
GPU with 8 GiB. See [README](README.md) for hardware diagnostics and environment
troubleshooting. The optional `captions` Python extra and caption-model/runtime
downloads are unnecessary for text-only work using saved captions.

## Restore the small caption ZIP

Obtain **`GridVision-captions-2e499524895fae75035d0722.zip`** privately from the owner.
It is prepared locally in `handover/` and deliberately excluded from Git. It contains
only the byte-identical combined caption export plus a transfer checksum manifest.
The combined export already contains `raw_caption` and the primary
`cleaned_caption`; separate raw/clean exports would duplicate the same text.
All necessary dataset labels, partitions and group metadata are already in Git.
No images, caption model, pretrained CNN, embeddings, cache or environment is in the ZIP.

ZIP SHA-256:
`6fb086b52ce9a14dbc56aec6e526fd984ab4d0a10e8092ab6bc1d2b25f491c22`

From the repository root, place the ZIP inside `handover/`, then:

```powershell
$zip = 'handover/GridVision-captions-2e499524895fae75035d0722.zip'
Get-FileHash -Algorithm SHA256 -LiteralPath $zip
# Verify the ZIP and tracked metadata before extracting:
.venv/Scripts/python.exe scripts/verify_handover.py --zip $zip
Expand-Archive -LiteralPath $zip -DestinationPath .
.venv/Scripts/python.exe scripts/verify_handover.py
```

Use a fresh clone for extraction; do not overwrite a different local corpus.
The verifier uses the original completion receipt and source metadata, checks all
18,099 unique joins and unchanged folds/groups, and opens **zero images**. It is an
integrity check, not a new semantic quality review or model evaluation.
`.gitattributes` preserves frozen metadata bytes across Windows checkouts.

## Exact inputs for the next RNN milestone

| File, relative to repository root | Source / purpose |
|---|---|
| `results/caption-corpus/qwen3-2e499524895fae75035d0722/corpus/captions.jsonl` | ZIP: all validated raw/clean captions and their sample/group/partition/fold references |
| `data/manifests/2e499524895fae75035d0722/samples.jsonl` | Git: authoritative `sample_id`, `class_id`, team, group, partition and fold |
| `data/manifests/2e499524895fae75035d0722/groups.jsonl` | Git: frozen grouping/provenance evidence |
| `data/manifests/2e499524895fae75035d0722/release.json` | Git: release identity and metadata checksums |
| `data/manifests/2e499524895fae75035d0722/sources.json` | Git: source attribution and licensing evidence |
| `results/caption-corpus/qwen3-2e499524895fae75035d0722/completed.json` | Git: accepted candidate and exact combined-corpus checksum |
| `pyproject.toml`, `uv.lock`, `src/gridvision/`, `configs/default.yaml` | Git: existing environment, run/seed helpers and project conventions |

Join by **`sample_id`** and use **`cleaned_caption` only** as the text feature.
Use `class_id` from the frozen sample manifest as the target; never feed team,
class ID, paths, sample/group IDs or other metadata into model features. Filter to
`partition == 'development'` **before** tokenization, vocabulary fitting or model
selection. For validation fold `k`, train on development folds other than `k`.
Fit vocabulary/sequence-length policy and learned preprocessing on training folds
only. Retain the test rows unchanged and exclude them from development work.

RNN source, configuration and a training command do **not** exist yet. The next
approved change must implement the planned GloVe LSTM/GRU comparison. GloVe assets
are not supplied and will need separate preparation in ignored `data/embeddings/`.
Reuse `src/gridvision/reproducibility.py`, `runtime.py` and the simple metric/loop
patterns from the CNN implementation where practical. Do not copy its image loader
into the text pipeline: it expects local cropped images and full curation metadata.
Do not run dataset finalization, caption generation or full image-dependent corpus
validation to prepare an RNN. The ZIP plus listed Git files are sufficient data inputs.

## Local assets outside Git

On the original machine, cropped RGB images are in
`data/processed/2e499524895fae75035d0722/crops/`; raw exports are in
`data/raw/F1 Car Teams.v1i.folder/` and `data/raw/Formula One Car Detection.v3i.yolov8/`.
The original raw/cropped image collections are separate backups, unnecessary for
text-only RNNs but needed for later image/fusion work. Do not rebuild their splits.

CNN checkpoints and full validation predictions remain in
`results/image-classifiers/baseline-v1/{resnet18,efficientnet-b0}/fold-{0,1,2}/`.
Checkpoint hashes are in the tracked `checkpoint-index.json`; full local captions,
generation caches and TensorBoard/run logs remain on the original machine. Small
JSON/CSV summaries and supporting CNN figures are committed. The ZIP does not copy
CNN checkpoints or any dataset images.

## Remaining roadmap and checks

1. Propose/approve `benchmark-recurrent-text-classifiers`: GloVe LSTM versus GRU,
   using the existing grouped folds and macro-F1 selection.
2. `evaluate-concatenation-fusion`: image/text feature concatenation, later tuning
   and ablations. Synthetic captions are derived representations; no improvement is assumed.
3. `produce-academic-deliverables`: final mathematical report and presentation;
   held-out evaluation only under the later frozen evaluation protocol.

The CNN change is already archived at
`openspec/changes/archive/2026-12-28-benchmark-image-classifiers/`; both image
capabilities are synchronized into `openspec/specs/`. Do not rearchive it.

```powershell
openspec validate --all --strict
.venv/Scripts/python.exe -m pytest -q --basetemp runs/handover-tests -p no:cacheprovider
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ruff format --check .
```

The last completed CNN milestone passed 76 offline tests and real CUDA smoke/resume
checks. Default tests are offline and synthetic. No RNN training is part of this handover.
