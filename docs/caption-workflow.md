# Local caption workflow

Milestone: `generate-local-image-captions`, through authorized corpus validation.
The curation change was separately archived/synchronized and committed as `7ac75f4`.
The user explicitly accepted the utility-selected Qwen3 policy after the diagnostic;
the completed corpus and limitations are recorded in [the final report](caption-corpus.md).

## Setup and commands

Use the project-local uv executable and Python 3.12 environment from README:

```powershell
$uv = Join-Path (Get-Location) '.tools/bin/uv.exe'
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.cache/uv'
& $uv sync --locked --extra captions --group dev
& $uv run --locked --extra captions gridvision captions pilot
& $uv run --locked --extra captions gridvision captions prepare --model all
& $uv run --locked --extra captions gridvision captions benchmark --model all
& $uv run --locked --extra captions gridvision captions report
& $uv run --locked --extra captions pytest -m 'not gpu'
& $uv run --locked --extra captions pytest tests/test_captions.py -m gpu
```

Only `prepare` accesses the model Hub. Immutable revisions, licenses and SHA-256
asset hashes are saved in `data/manifests/captions/assets.json`; inference loads
those snapshots offline. No hosted inference or image upload is used. Importing
caption modules or running default tests never loads/downloads pretrained models.
Required assets are BLIP Base and the original Microsoft Florence Base/Large,
not BLIP-2 or silently substituted fine-tuned checkpoints. The selected legacy
Florence implementation is pinned custom code, using standard eager attention.
Transformers 4.49.0, timm 1.0.15 and einops 0.8.1 run with the existing CUDA pair;
the lock includes all exact transitive dependencies. No FlashAttention,
quantization library, CPU offloading or global package installation is required.

The optional typed `captioning` section rejects unknown fields. All paths resolve
against the project root. Caption outputs, logs and assets cannot intersect raw
storage or frozen curated manifest/crop directories. Outputs use sibling caption
directories. The source release and its sample/group/fold/test assignments are
read-only, including during independent caption validation.

## Pilot and generation methodology

Seed 42 selects five samples per team/source stratum, globally avoiding repeated
source groups and favoring coverage of folds, size/aspect bins and quality flags.
The frozen pilot has 100 development samples/100 groups, 50 from each source,
ten per class and development-fold counts 33/37/30. It includes 11 crops with a
side below 64 pixels and deliberately difficult rotated/tiny/graphic conditions.
It is a balanced stress/coverage pilot, not a random population accuracy sample.
Domain/viewpoint tags are unknown unless supported by genuine visual observations.

The generator takes newly reconstructed RGB pixels plus a fixed instruction/task.
No filename, PIL metadata, ground-truth label, annotation, sample/group ID or fold
is sent to the processor/model. Labels are used only outside inference to sample
and summarize strata. BLIP uses its native image-only task. Florence uses its
native task token. Initial profiles use greedy decoding, 96 new tokens and FP16.

Each required candidate runs in a fresh process. One image warms up the model;
the same 12 development images probe batch sizes 1/2/4. The fastest measured
successful probe with headroom selects the batch for the 100-image run. This is
the best observed batch among the declared sizes, not a global memory/performance
optimum. CUDA synchronization brackets generation. Reports separate loading,
uncached generation, preprocessing/IO and cache hits, and record allocated/reserved
GPU peaks. The initial benchmark used positive monotonic-clock durations; a later
synthetic zero-duration test motivated high-resolution `perf_counter` for future
runs. Original measurements were preserved, not retrospectively recomputed.

The richer Florence Large profiles are separate development experiments:
`configs/captions-more-detailed.yaml` uses `<MORE_DETAILED_CAPTION>`/96 tokens;
`configs/captions-more-detailed-160.yaml` raises the cap to 160 after 81/100 outputs
hit the first cap. Both reuse exactly the same 100 images, with no test data.
The five profiles produce 500 saved caption rows, not 500 independent images.

## Records, cleaning and recovery

`data/interim/captions/<model>/` holds profiles, raw/cleaned rows, actual batch
measurements, logs and benchmark statistics. Richer profiles have separate work
roots. JSON cache keys include crop content and effective revision/prompt/decoder/
processor/precision/batch/seed/code/lock identity. Completed entries are atomically
saved; interrupted temporary files are ignored. Missing/failed entries are retried;
OOM batches halve to one without inventing captions. Raw cache reuse is independent
of cleaning revisions. Different crops in one source group never share a caption
merely because their group matches.

The global rules in `configs/caption-identifiers.yaml` apply to every class/source
without looking at the row label. Raw decoded output and raw extracted caption are
preserved. Cleaned captions normalize whitespace, strip decoder-only padding/BOS/EOS
tokens and replace team/driver/direct sponsor/chassis identifiers with the same
`[identifier]` placeholder. Longest whole-phrase matches and recorded spans explain
each substitution. Contextual patterns preserve visual words such as “chrome”
outside quoted sponsor wording. Alias revisions come from domain knowledge and
development captions only. Earlier cleaning rows remain in `cleaning-history/`.

No masking scheme proves that class information is absent: numbers, color schemes,
unrecognized misspellings, placeholder patterns and model priors can remain. Wrong
weather, race results, locations, car classes and mechanical assertions are not
made correct by masking names. Empty/identifier-only and possible non-English text
are explicitly flagged; language/length checks are proxies, not semantic judgments.

Review records in `data/reviews/captions/` identify actual agent origin and image
evidence. The baseline has 300 visual assessments; the richer 160-token profile has
20 matched assessments, balanced one per class/source. Accuracy and supported detail
use the design's 0-3 rubric. Raw accuracy/hallucination and cleaned accuracy/detail
are distinct; unsupported assertions count as hallucination risk even when they
could coincidentally be true. Scores are subjective agent judgments, not independent
human consensus, classifier accuracy or a reference-caption metric.

## Frozen selection and deferred corpus commands

`captions freeze --selection <file>` accepts only a selection with actual user
acceptance/reference and an exact measured profile, assets, rules and environment
identity. An agent recommendation is rejected as approval. `captions generate
--scope development|all` additionally requires explicit full-generation authorization.
Changed prompts/limits/seed/rules/assets are rejected before test image decoding.
No real accepted selection or full-generation authorization record was created here.

The full-stage capability is implemented/tested on synthetic data only. It writes
separate draft caption manifests, resumes saved work and independently reloads
source/crop/checksum/group/fold/policy/cleaning evidence before completion. Use
`captions validate --scope all` for a later authorized corpus, or `--model <name>`
without a scope for pilot validation. A partial corpus never silently drops samples
or claims 18,099 usable captions. No caption similarity operation resplits/regroups
images. Any reduced representative experiment needs a separate approved view.

## Academic evidence conventions

Concise milestone findings belong in `docs/`; structured measured configurations,
tables, JSON/JSONL evidence and selected figures are preserved under `results/`.
Generated comparison images are ignored by Git; small evidence records remain
trackable. Raw crops, assets, caches and TensorBoard event files remain ignored.
Document changed decisions and failed experiments as they happen. Never infer a
human review, model result or accepted policy from absence of a response.

For fixed image $x$ and prompt $p$, caption inference models
$P_\theta(c\mid x,p)=\prod_t P_\theta(c_t\mid c_{<t},x,p)$ and greedy decoding
chooses the largest next-token probability until EOS or the declared length cap.
Primary text is $z=m_\phi(c)$ under a frozen global cleaning policy $\phi$.
Holding generator/policy fixed, $z$ is a derived representation of $x$; it adds no
independent observation. For deterministic decoding, $I(Y;Z\mid X,\theta,\phi)=0$.
Its usefulness to finite CNN/RNN/fusion models must be tested rather than assumed.
Later learned vocabulary/embedding fitting remains training-fold-only.

Mean rubric score is $\bar q=n^{-1}\sum_i q_i$; unsupported-caption rate is
$n^{-1}\sum_i\mathbf{1}[h_i]$. With one pilot sample per group, pilot sample- and
group-weighted means coincide. Full-generation time estimates use $T\approx N/r$
for measured throughput $r$, plus startup/IO/retry overhead; these are projections,
not full-dataset runs or confidence intervals.

References: the academic PDF (custom synthetic datasets, CNN/RNN and fusion,
pages 2-3); [BLIP paper](https://arxiv.org/abs/2201.12086),
[Florence-2 paper](https://arxiv.org/abs/2311.06242), and the revision-pinned model
cards linked in the benchmark report. The later final report/presentation must
include unsuccessful experiments, cost, selection rationale and residual leakage.


## Final development quality gate (12 December 2026)

See [complete 100-image cleaning comparison](caption-quality-final.md). `configs/caption-visual-candidate.yaml` is a development-only deletion candidate, not an accepted production policy. It preserves edit evidence and reports empty text honestly. No corpus selection was frozen because major subject errors remain and one cleaned row is empty. The assessment scripts reuse saved raw outputs without inference. Do not run full/test generation from these findings.

## Separate portable GGUF follow-up (12 December 2026)

See [measured bounded benchmark](caption-gguf-benchmark.md): all three quantized
screens failed quality gates. The 100-image extensions and fresh confirmation
remain unexecuted. No production model/profile is accepted.

The existing locked Python environment is unchanged. `configs/captions-gguf.yaml`
pins the separate runtime and models, with weights on D:. The standard-library
client talks only to its managed local server, which is stopped after each run.
These commands are reproducible entry points, not approval to extend the benchmark:

```powershell
uv run --locked --extra captions python -m gridvision.captions.gguf_assets preflight --model qwen3
# Explicit preparation downloads pinned archives/weights; never occurs on import.
uv run --locked --extra captions python -m gridvision.captions.gguf_assets prepare --model qwen3
uv run --locked --extra captions python -m gridvision.captions.gguf screen --model qwen3
uv run --locked --extra captions python -m gridvision.captions.gguf_review sheets --model qwen3
# Summarization requires genuine saved review records, not generated ratings.
uv run --locked --extra captions python -m gridvision.captions.gguf_review summarize --model qwen3
uv run --locked --extra captions python scripts/report_gguf_benchmark.py
uv run --locked --extra captions python scripts/validate_gguf_benchmark.py
```

Replace the model key with `qwen25` or `smol` for those existing screens. Generation
reuses content/profile-addressed cache records, so resumed/cached throughput is not
an uncached benchmark. Atomic completed records survive interruption. The pilot and
confirmation stages reject missing quality/provisional-selection prerequisites
before image decoding. The GGUF module has no full-corpus execution command.
Runtime/model assets, caches and generated image sheets are ignored; small raw
caption manifests, profiles, reviews and measurements remain versionable.

## Approved downstream diagnostic (13 December 2026)

The [text feasibility milestone](caption-text-feasibility.md) records the approved
methodology transition, fixed 1,000-sample manifest, actual two-model CUDA runs and
TF-IDF/Logistic Regression results. Commands are listed there. The experiment is
development-only and preserves the reserved confirmation groups. Completed
generation/classification commands return saved results without repeating model
inference or overwriting original costs. Reporting independently replays mappings,
cleaning, metrics and training-only vocabulary/IDF statistics.

That diagnostic recommended Qwen3 based on utility, with all earlier quality failures
preserved. The subsequent explicit approval, locked final confirmation and production
acceptance are documented in [the corpus report](caption-corpus.md). The diagnostic
entry point remains bounded; the separate production module implements the accepted
full/test scope. No new caption models/downloads are planned.

## Accepted frozen corpus

The frozen candidate and operational completion marker live in
`results/caption-corpus/qwen3-2e499524895fae75035d0722/`. Do not rerun benchmarks,
confirmation or replay now that their evidence is saved. The corpus command returns
the verified completed receipt without starting a model. Historical stage commands
are reproducibility references, not instructions to generate another corpus:

```powershell
# Fixed candidate/confirmation/acceptance stages were executed once before production.
& $uv run --locked --extra captions python -m gridvision.captions.production corpus
# Read-only for source images; reports are written outside frozen dataset directories.
& $uv run --locked --extra captions python scripts/verify_caption_source.py after
& $uv run --locked --extra captions python scripts/validate_caption_corpus.py
& $uv run --locked --extra captions python scripts/report_caption_corpus.py
```

Use `corpus/cleaned-captions.jsonl` for the primary text modality, joined by sample ID;
keep `raw-captions.jsonl` for audit. Preserve original folds/groups/partitions. Learned
text preprocessing must later fit training folds only. No CNN/RNN/fusion training or
caption-change archive is authorized.
