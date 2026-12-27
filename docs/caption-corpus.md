# Qwen3 synthetic caption corpus — completion report

Production finished on 27 December 2026 at 19:07:14 UTC. Independent validation
passed for **18,099/18,099 successful raw and operationally usable cleaned captions**.
No captions were regenerated during final validation. This is a complete derived
text corpus, with known semantic inaccuracies and all historical failed gates retained.

## Explicit selection decision

The user accepted Qwen3-VL-4B-Instruct Q4_K_M for its measured downstream
classification usefulness: grouped development macro-F1 0.769 versus Florence v6
0.660, with shuffled controls near chance. See [the feasibility report](caption-text-feasibility.md).
This decision does **not** claim that Qwen3 passed the original visual-quality gates.
Those failed results, cleaning experiments and deferred 6A.4/6A.5 tasks remain intact.
No additional models, dependencies or classifier training are part of this phase.

The user explicitly authorized a locked final development confirmation followed,
unless invalidated by serious integrity/identifier/generation failures, by local CUDA
captions for all 18,099 retained samples. This is the recorded production authorization,
not an inferred approval from a recommendation.

Evidence root (R): `results/caption-corpus/qwen3-2e499524895fae75035d0722/`.
Candidate identity: `e0f830d780e0357f1ccd41e1`. `candidate.json` locks the tested
configuration before confirmation; `acceptance.json` records acceptance afterward,
referencing the actual confirmation assessment hash and the user's conditional approval.

## Exact fixed policy

- Official `Qwen/Qwen3-VL-4B-Instruct-GGUF` revision
  `1cd86afb9a95c410a6038ab3b40d8b578c892266`, text Q4_K_M and matching F16 vision projector.
- Text SHA-256 `66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a`;
  projector `256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331`.
- llama.cpp b13171/source `88405c1afe4557e6e90e078650d94d61a3a568aa`, separate Windows
  CUDA 12.4 portable runtime. Every runtime binary/archive hash and native template
  is retained in the candidate's generation profile, inherited from the real feasibility run.
- Greedy temperature 0, seed 42, 128 generated tokens, 2,048 context tokens, F16 KV,
  full CUDA text/vision offload, image batch one, token prefill batch 512/microbatch 128,
  automatic fitting disabled and prompt caching disabled.
- Metadata-free RGB PNG pixels, longest edge 768 without external enlargement or
  rotation, Qwen image-token range 128–512 and pinned model-native framing.
- Exactly the feasibility prompt:

> Describe only the visible racing car in this image. Focus on dominant and secondary colors, livery patterns, wheels, wings and bodywork. Do not mention team names, driver names, sponsors, logos or racing numbers. Do not speculate about details that are not clearly visible. If a feature is unclear, omit it. Write two concise English sentences.

Cleaning remains **minimal-global-delete-v1**: the same global existing alias/chassis
rules, deletion of neutral placeholders and numeric tokens, and whitespace normalization.
No semantic repair, class-specific policy, confirmation-driven aliases or test-driven
changes are allowed. The exact rule file and code identities are copied/hashed in R.
Model-facing requests contain no paths, sample/group IDs, annotations, labels or history.

The source dataset remains release `2e499524895fae75035d0722`, with 18,099 samples,
4,324 conservative groups, 14,479 development and 3,620 test samples. Original
sample mappings, partitions, folds and provenance are preserved.

## Final reserved confirmation

The pre-reserved 20 development samples were used once, after candidate locking.
Their groups were excluded from the preceding 1,000-sample diagnostic. No configuration
or model ranking was tuned from these results. One separate warm-up used an already
seen diagnostic development image rather than repeating a reserved confirmation image.

All 20 produced successful, nonempty cleaned captions, with valid joins and zero
known alias/digit/placeholder audit violations. A single unblinded agent genuinely
inspected all four image-caption sheets and recorded notes for all 20; no human
ratings or independent-rater agreement are claimed.

| Confirmation measure | Actual result |
|---|---:|
| Successful generation / retained nonempty captions | 20/20 |
| Manually observed explicit identifier leakage | 0/20 |
| Accuracy mean, 0–3 | 2.0 |
| Supported detail mean, 0–3 | 2.4 |
| Major subject errors | 0/20 |
| Captions with at least one unsupported/unestablished assertion | 19/20 |

The last result remains a serious **caption correctness limitation**, especially
confusing colored tire markings with rims, inventing component visibility and
extrapolating beyond tight crops. It is not concealed by a successful operational
check. The old unsupported-assertion gate is not passed. A two-car collage and a
tight bodywork crop also expose residual dataset target ambiguity; the dataset is
not silently recropped or relabeled here.

Under the user's explicit utility-based selection, these known visual imperfections
do not independently revoke production authorization. No serious mapping/generation
or explicit-identifier failure was found, so operational acceptance was recorded.
See R/confirmation/reviews.jsonl, assessment.json, images/ and the actual attempt
measurements, GPU samples and runtime logs. Confirmation cannot prove zero population
error or absence of unknown/misspelled identifiers.

## Production and recovery method

The scoped entry point is `python -m gridvision.captions.production`. It validates
candidate, Python lock, semantic adapter/cleaner, asset, image and acceptance identities
before corpus work, and rechecks acceptance at the development-to-test boundary.
Existing captions are reused only when crop SHA-256, exact semantic generation
identity and raw-response/runtime identities match. Confirmation captions are reused
in the corpus rather than generated a second time. Scope/writer changes do not
authorize changes to inference or cleaning semantics.

Atomic content-addressed raw records survive interruption. Each process attempt has
a timestamp/UUID, append-only measurement events, separate warm-up/load costs and
its writer-source hash. One technical same-policy retry is permitted; terminal
failures, corrupt mappings and unusable/residual-identifier text stop the run with
partial status and preserved rows. No fallback caption, missing sample exclusion,
CPU fallback or smaller semantic configuration is silently substituted.

A deliberate first checkpoint generated 25 new corpus images and retained **1,053
sample/content records**, then stopped normally with partial status. The resumed
attempt reuses them. `resume-before.json` preserves their raw/content hashes for a
later independent preservation check. During active GPU work a process-scoped
Windows execution-state request prevents automatic system sleep; it is released on
exit and does not change the persistent power plan or require the display to stay on.

Combined audit manifests retain raw and cleaned fields; independent final validation
also emits separate raw/clean manifests. Tests and validation never alter frozen
image directories. Held-out processing is limited to fixed generation, deterministic
filtering and predeclared coverage/integrity/length diagnostics: no held-out image
contact sheets, model comparisons, quality optimization or classifier evaluation.

## Integrity and scientific reporting

Before production, read-only inventories verified **39,823 raw files and 18,149
frozen-release files**, with no added/missing/changed files. Full curation validation
also passed, including relationships, retained-target provenance and grouped splits.
Its legacy report write was redirected to R/integrity/ rather than modifying the
frozen release. The already measured raw inventory was reused in that validation,
not replaced with an assumed success. Repeat these checks after generation.

Independent corpus validation reloads all source/caption joins, group/fold/partition,
file and pixel checksums (including image dimensions), accepted policy, cached raw
responses and deterministic filtering. It reports all missing/failed/flagged rows,
raw/cleaned lengths, token caps, exact text repetition across source groups and
operational usable-proxy coverage. It does not claim exhaustive semantic correctness.
Only a completely covered, validated corpus receives an operational completion marker.

For fixed image x, instruction p and quantized parameters θ,q,

$$P_{\theta,q}(c\mid x,p)=\prod_t P_{\theta,q}(c_t\mid c_{<t},x,p),\qquad
z=m_\phi(c).$$

The primary text z is a deterministic derived image representation under the fixed
cleaner φ, not an independent observation. No CNN/RNN/fusion advantage is established
by completing captions. Inference throughput uses new uncached attempts only; cache
reuse, loading, warm-up, checkpoints, pauses and retries are reported separately.
NVIDIA device used/free is sampled every 0.5 seconds, can miss short peaks and includes
other Windows processes; it is not a PyTorch allocator peak. Projected time N/r is
not reported as an executed duration. Semantic quality remains unknown outside the
reviewed development examples and unknown pretraining overlap remains a limitation.

References: the [approved text diagnostic](caption-text-feasibility.md),
[preserved failed quantized screen](caption-gguf-benchmark.md),
[failed cleaning experiments](caption-quality-final.md),
[pinned Qwen3 model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/1cd86afb9a95c410a6038ab3b40d8b578c892266),
[pinned runtime](https://github.com/ggml-org/llama.cpp/releases/tag/b13171), archived
curation/foundation specifications and DeepLearning-Project-2025.pdf. Model and dataset
provenance/licenses from prior evidence remain preserved. The final mathematical
report/presentation must retain negative results as well as downstream utility.

## Completed corpus and measured costs

| Measure | Actual result |
|---|---:|
| Successful raw / nonempty, unflagged cleaned samples | 18,099 / 18,099 (100%) |
| Development samples / independent source groups | 14,479 / 3,461 |
| Held-out test samples / independent source groups | 3,620 / 863 |
| Original development fold sizes | 4,827 / 4,826 / 4,826 |
| Newly inferred production sample IDs / attempts | 17,071 / 17,071 |
| Compatible earlier captions reused | 1,028 |
| Terminal generation failures / technical retries | 0 / 0 |
| Outputs reaching the 128-token cap | 0 |
| Cleaned mean / median / 5th–95th percentile words | 37.66 / 37 / 31–45 |
| Cleaned word-count range | 20–55 |
| Mean / median / maximum generated tokens | 46.64 / 46 / 72 |
| Distinct cleaned texts | 16,543 |
| Exact cleaned texts occurring in multiple source groups | 512 |

The 1,028 reused rows comprise 1,008 compatible earlier development captions and
20 final confirmation captions. They are not counted as new production throughput.
Source group counts, ten-class distributions and original fold membership match
the frozen image release exactly; complete class and partition tables are in
R/corpus/validation.json. Repeated captions indicate generic/correlated descriptions,
not grounds to regroup images or treat captions as independent observations.

| Production attempt | New captions | Summed request seconds | Measured active wall seconds |
|---|---:|---:|---:|
| Deliberate first checkpoint, 13 December | 25 | 16.05 | 27.08 |
| User-interrupted attempt, 13 December | 606 | 442.50 | unavailable |
| Resumed completion, 27 December | 16,440 | 13,780.12 | 14,749.62 |

All 17,071 new corpus requests total **14,238.67 seconds (3 h 57 min 18.67 s)**,
or **1.199 images/second (4,316/hour)**. Request latency median/p95 was
0.815/1.061 seconds. This includes pixel preparation, HTTP generation and filtering;
it excludes model load/warm-up, atomic cache writes and manifest checkpoints.
The sustained final attempt took **4 h 05 min 49.62 s**, including those costs,
for **1.115 new images/second (4,013/hour)**. Its model load took 3.51 seconds.
Separate confirmation cost was 20 requests / 14.53 request seconds / 25.03 wall
seconds; it is not added to the production request denominator. Earlier benchmark
and diagnostic costs remain in their original evidence trees.

Exact total active wall time across all three attempts is unavailable: the interrupted
attempt has 606 durable request timings but no final wall summary. The complete
attempts alone total 14,776.71 wall seconds, and the interrupted attempt was observed
through 460.60 seconds after start. The roughly two-week user pause is calendar time,
not computational cost. No missing wall time or GPU peak is reconstructed as a measurement.

Peak sampled total device use was **6,913 MiB**, with minimum sampled free memory
**1,108 MiB** on the RTX 3070 Laptop. The final attempt's baseline was 2,841 MiB,
so its observed increase was 4,072 MiB. Samples include unrelated Windows processes
and can miss peaks; the interrupted attempt has no final GPU record. These are
NVIDIA device observations, not isolated model allocation or a guaranteed all-attempt peak.
Runtime, exact profiles, load/warm-up, request timings, GPU samples and writer-source
snapshots are retained under R/corpus/attempts/ and R/source/.

## Final filtering, integrity and acceptance checks

Frozen global rules matched explicit identifiers in **40 raw captions** (34 development,
6 test); numeric-token deletion affected **one caption**. Independent deterministic
cleaning replay and full-corpus audit found **zero residual known alias, digit or
identifier-placeholder violations**, zero empty/degenerate flags and no missing rows.
Raw text remains unchanged. This does not establish absence of unknown names, misspellings,
indirect identifying phrases or visual shortcuts; no lexicon was tuned from test outputs.

Post-generation checks passed for all **39,823 raw files and 18,149 frozen-release
files**, with zero added, removed or changed files. Full dataset validation reports
zero source-group, parent or exact-pixel overlap across evaluation boundaries and
valid relationships/provenance. All 18,099 caption rows independently match source
IDs, crop file/pixel checksums, target/group/fold/partition and the accepted policy.
All **375 previously preserved evidence hashes** still match. Caption reports were
written outside raw and frozen-release directories.

The deliberate 1,053-record checkpoint and all **1,659 records present at the user pause**
retain identical content-cache bytes and raw-caption hashes after resumption.
R/resume-validation.json records both comparisons. A three-image uncached development
replay, already executed before this final completion request, matched **3/3 raw
and 3/3 cleaned captions**. It touched no confirmation or test samples and was not
repeated during final checks. This small same-machine observation is not a
cross-hardware or cross-runtime bitwise guarantee.

The final offline suite passed **68 tests**, with **six GPU tests deselected** (37.96 s).
Ruff lint and formatting passed (103 files). Required BLIP/Florence CUDA checks were
previously executed successfully and their evidence remains preserved; they were not
repeated. Actual accepted-backend CUDA acceptance is the saved final confirmation,
full production run and development replay. Git exclusions were checked for raw and
processed data, virtual environments, caches, portable runtime, runs and model weights.
Final strict OpenSpec results and task status are recorded in R/checks/final-validation.json.

Primary artifacts:

- R/completed.json: operational completion with caption/validation/integrity digests.
- R/corpus/captions.jsonl: full audit manifest, exactly one row per retained sample.
- R/corpus/raw-captions.jsonl and cleaned-captions.jsonl: separate raw/primary text.
- R/corpus/validation.json and summary.json: coverage, filtering, distributions and costs.
- R/integrity/after.json: raw/frozen checks and complete grouped-release validation.
- R/confirmation/: genuine reviews, captions and representative development image-caption sheets.
- R/figures/caption-lengths.png, .pdf and .svg: reusable caption-length figure.
- R/evidence-index.json: final file hashes; large content caches remain separate/ignored.

Remaining limitations are the documented unsupported visual assertions (19/20 final
confirmation captions), small single unblinded reviewer sample, generic repeated text,
unknown residual identifiers/pretraining overlap, conservative rather than proven source
lineage and incomplete telemetry for the user-interrupted attempt. Operational usable
coverage is not 100% semantic correctness. Downstream utility was measured only in an
exploratory balanced development diagnostic, not final test classification or fusion.
Tasks 7.2, 7.3 and 8.1 can complete on this evidence; historical 6A.4/6A.5 remain
unchecked. At completion delivery the change remained unarchived. The user subsequently
approved archiving on 27 December 2026 with these two tasks documented as unexecuted,
superseded for production selection by the approved downstream-utility pathway.
CNN/LSTM/GRU/fusion work has not started.

Archive: `openspec/changes/archive/2026-12-27-generate-local-image-captions/`.
Implementation, configuration, tests, reports and compact structured evidence are
versioned. Full corpus exports, verbose backend logs, image sheets, caches, datasets,
model assets and virtual environments remain local and excluded from Git. Existing
evidence indices retain their content hashes; archival bookkeeping is separate from
immutable experiment records, including the original completion-report snapshot.

## User-requested pause

The user paused execution on 13 December 2026. All owned caption/GPU processes were verified stopped. The frozen policy and confirmation acceptance remain intact. **1,659/18,099 sample captions** are durably preserved; **16,440 remain**. The manifest was rebuilt from validated completed atomic records, recovering six records beyond the last regular checkpoint. No corpus completion is claimed. Resume only after the user asks to continue.

The interrupt ended the process before its final telemetry flush. Append-only per-request measurements and raw cache records remain; the interrupted attempt lacks a final wall/peak-GPU summary. This is a user interruption, not evidence of model failure. Record this limitation and persist periodic telemetry on the next authorized resumed run. See `pause.json` and the attempt `interrupted.json`.

## Resumption on 27 December 2026

The user explicitly resumed the paused work. All 1,659 completed captions passed policy/cache/filter checks and the fresh read-only integrity checks again verified 39,823 raw and 18,149 frozen files. Earlier receipts are retained under `integrity/history/`. The inference/cleaning policy is unchanged. The resumed writer durably appends GPU observations and periodic cost snapshots; final reporting preserves the earlier interrupted attempt’s missing-telemetry limitation rather than inventing measurements.
