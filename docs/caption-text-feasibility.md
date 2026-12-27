# Downstream caption feasibility — 13 December 2026

**Completed: Qwen3 reaches 0.769 macro-F1 / 77.3% accuracy, versus Florence v6 0.660 / 65.8%, with shuffled controls near chance. Recommend Qwen3 full generation for approval; nothing is frozen or generated beyond this development diagnostic.**

## Approved change in methodology

The user approved the bounded no-winner caption-quality result and authorized one
downstream text-classification diagnostic. The question is whether imperfect captions
retain useful discriminative information for the academic multimodal task. This is
separate evidence, **not a retrospective pass** of the failed visual-quality gates.
Tasks 6A.4/6A.5 remain unchecked. No additional caption models are downloaded or
investigated. Logistic Regression does not replace the required GloVe/LSTM/GRU work.

Evidence lives in `results/caption-diagnostic/development-1000/` (R below), separate
from the original BLIP/Florence runs, failed cleaning experiments and quantized screen.
The frozen YAML is `configs/caption-diagnostic.yaml`. Raw data, curated release
`2e499524895fae75035d0722` and its partitions are not modified.

## Population and selection

The frozen sample contains **1,000 development samples from 1,000 distinct source
groups, 100 per team**. Existing folds contain 334, 333 and 333 samples; each team
has 33/34 samples per fold. All 20 reserved confirmation groups are excluded, not
just their reserved sample IDs. Neither test nor confirmation pixels are decoded.
There are no duplicate crop SHA-256 values within the diagnostic sample.

Selection uses seed 42, stable hashed candidate ordering, the existing grouped folds,
scarce team/fold strata first and alternating sources when available. It selected
496 folder-source and 504 detection-source samples. This balanced view deliberately
differs from release-wide class/source frequencies and does not replace the release,
resplit its groups or estimate performance under its natural class prior.

Selection and classifier/filter settings were recorded before new inference. Earlier
development captions and model-selection experience can overlap this experiment, so
the scores are exploratory development evidence, not an unbiased nested-CV estimate.
The held-out test remains reserved for later approved final evaluation.

## Caption configurations and cleaning

Qwen3 uses the existing official Q4_K_M language model and matching F16 vision model:
revision `1cd86afb9a95c410a6038ab3b40d8b578c892266`, llama.cpp b13171/source
`88405c1afe4557e6e90e078650d94d61a3a568aa`, separate CUDA 12.4 portable process.
It retains the approved exact class-independent instruction, greedy decoding,
seed 42, 128 generated/2,048 context tokens, F16 KV, one image/request and the
same 768-long-edge / 128–512 image-token profile. Its failed quality screen is intact.

Florence Large uses revision/code `21a599d414c4d928c9032694c424fb94458e3594`,
`<MORE_DETAILED_CAPTION>`, 160 new tokens, FP16, greedy decoding, seed 42 and batch
size four. Its runtime adapter profile is checked against the earlier saved profile,
including native processor and generation defaults. It runs in the unchanged locked
PyTorch CUDA environment. No assets, dependencies, drivers or toolchains are added.

Model-facing input remains reconstructed RGB pixels plus fixed instructions only.
Labels, identifiers, paths, EXIF, annotations and partition/group/fold metadata are
external join/evaluation data. Compatible raw captions are reused by crop checksum
and original semantic generation profile; each row records its old/new cache origin.
New-run code identity is recorded separately rather than pretending old outputs came
from the new wrapper. One image warm-up per loaded model is separate from scored
generation. New raw caches/checkpoints never overwrite earlier ones.

Qwen cleaning `minimal-global-delete-v1` uses the existing global team/driver/sponsor
aliases and chassis patterns, deletes their neutral placeholders and numeric tokens,
then normalizes whitespace. It does not repair meaning, add visual descriptions or
use the true class. Removed spans/numbers remain recorded. Unknown/misspelled names
or spelled-out numbers can escape it and must be discussed, not secretly added to
the lexicon after examining classifier features.

Florence uses **unchanged v6** (`configs/caption-visual-candidate.yaml`), including its
previously documented deletion/empty-text limitations. Raw and cleaned text remain
separate. Every sample is retained in both caption manifests and all predictions.
Generation failures are explicit rows with empty text; empty documents map to zero
TF-IDF vectors and are classified using the fitted model's intercept. A nonempty or
unflagged caption is not proof of semantic correctness. No exhaustive new visual
assessment of all 2,000 captions is claimed.

## Fixed classification and controls

For each original development fold, train on the other two selected folds and validate
on that fold. No re-splitting, hyperparameter search, classifier selection grid or
confirmation/test tuning is performed. Metadata is never included in the text features.

The pipeline uses lowercase word unigrams/bigrams, `min_df=2`, `max_features=10000`,
`sublinear_tf=True`, default smooth IDF and L2 row normalization. Logistic Regression
uses `C=1`, `solver=lbfgs`, `max_iter=1000`, `random_state=42` and the installed
multiclass defaults. Vocabulary, document frequencies, IDF and classifier are fitted
**only on training-fold documents**. Saved vocabularies, IDF arrays and exact fitting
sample IDs permit independent replay. Predictions, probabilities, solver iteration
counts and per-fold timing are retained.

Controls are training-majority, empirical class-prior stochastic predictions and
uniform-random predictions, using seed 42 plus fold index for stochastic controls.
Each captioner also receives one training-label permutation per fold; validation
labels remain true. This checks for obvious leakage/accidental label use, but one
permutation is not a significance test or calibrated null distribution.

A fixed secondary sensitivity retains only this generic color allowlist before a
fresh train-only fit: black, white, red, blue, green, yellow, orange, pink, purple,
silver, grey, gray, teal, turquoise, cyan, navy, gold, brown, metallic, multicolored,
multicoloured. It removes identities, component/background vocabulary and most
potential lexical shortcuts, while also discarding legitimate pattern/bodywork
information. It is not a new primary cleaning policy or a tuned feature subset.

Report pooled out-of-fold accuracy, macro-F1 and balanced accuracy, per-class
precision/recall/F1/support, raw and row-normalized confusion matrices and fold mean
and **sample standard deviation across three folds**. Error bars are descriptive,
not confidence intervals. Because the pooled population has 100 samples/team,
pooled accuracy equals balanced accuracy. The three overlapping training sets do
not yield three independent final-test experiments.

## Mathematical formulation

For a training fold containing n documents, term count tf and document frequency df:

$$\operatorname{tf}'(t,d)=1+\log\operatorname{tf}(t,d),\quad
\operatorname{idf}(t)=\log\frac{1+n}{1+\operatorname{df}(t)}+1,\quad
x_d=\frac{\operatorname{tf}'\odot\operatorname{idf}}
{\lVert\operatorname{tf}'\odot\operatorname{idf}\rVert_2}.$$

Absent terms receive zero weight; the all-empty vector remains zero. For K=10 teams:

$$P(y=k\mid x)=\frac{\exp(w_k^Tx+b_k)}{\sum_{j=1}^{K}\exp(w_j^Tx+b_j)}.$$

The regularized multinomial negative log-likelihood balances the fitted data loss
against an L2 coefficient penalty, controlled by inverse regularization strength C.
Positive class coefficients identify influential terms conditional on other fitted
features; they do not prove causal visual grounding or absence of shortcuts.

$$\mathrm{F1}_{macro}=\frac1K\sum_k\frac{2P_kR_k}{P_k+R_k},\qquad
\mathrm{BA}=\frac1K\sum_k\frac{TP_k}{TP_k+FN_k}.$$

Undefined precision/F1 terms are reported as zero. Each selected sample has one
source group, so sample- and group-weighted diagnostic metrics coincide. Captions
are derived semantic representations of the images, not additional independent
observations; useful text classification cannot establish multimodal improvement.

## Interpretation and boundaries

The decision will consider effect size above prior/random/shuffled controls, fold
stability, class confusion, coverage and shortcut evidence alongside cost. There is
no newly invented post-hoc numerical acceptance gate. A promising result can justify
**requesting** full generation despite known caption flaws; it cannot freeze a policy,
authorize full/test generation, mark 6A conditional tasks passed or start CNN/RNN work.
Unknown pretraining overlap, residual aliases, crop ambiguity, source/year/style cues,
generic/hallucinated descriptions and shared photo lineage remain limitations.

Implementation entry points (no implicit download):

```powershell
uv run --locked --extra captions python -m gridvision.captions.diagnostic reserve
uv run --locked --extra captions python -m gridvision.captions.diagnostic_inference qwen3
uv run --locked --extra captions python -m gridvision.captions.diagnostic_inference florence
uv run --locked --extra captions python -m gridvision.captions.diagnostic evaluate
uv run --locked --extra captions python scripts/report_caption_diagnostic.py
```

Scientific references: [TF-IDF weighting](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting),
[Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html),
[DummyClassifier controls](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html),
the [preserved quantized benchmark](caption-gguf-benchmark.md) and
[failed Florence cleaning assessment](caption-quality-final.md). The academic PDF's
required embedding/RNN, CNN and concatenation-fusion experiments remain later work.

## Measured results and decision

**Recommendation: the captions justify full-corpus generation with Qwen3 and the tested minimal global filter, after explicit user approval.** Qwen3 has strong grouped development signal despite its preserved visual-quality failures. No production model or policy has been frozen and no full/test/confirmation generation occurred.

### Classification results

| Experiment | Accuracy | Macro-F1 | Balanced accuracy | Fold macro-F1 mean ± sample SD |
|---|---:|---:|---:|---:|
| qwen3 | 0.773 | 0.769 | 0.773 | 0.768 ± 0.030 |
| florence | 0.658 | 0.660 | 0.658 | 0.660 ± 0.015 |
| majority | 0.099 | 0.032 | 0.099 | 0.018 ± 0.000 |
| class-prior | 0.095 | 0.094 | 0.095 | 0.093 ± 0.017 |
| uniform | 0.103 | 0.103 | 0.103 | 0.103 ± 0.006 |
| qwen3-shuffled | 0.097 | 0.096 | 0.097 | 0.095 ± 0.030 |
| florence-shuffled | 0.093 | 0.092 | 0.093 | 0.092 ± 0.010 |
| qwen3-colors-only | 0.697 | 0.693 | 0.697 | 0.693 ± 0.032 |
| florence-colors-only | 0.593 | 0.596 | 0.593 | 0.596 ± 0.019 |

Qwen3 fold macro-F1: 0.7560, 0.7469, 0.8025. Florence: 0.6549, 0.6775, 0.6486. Qwen3 exceeds Florence in each fold. Majority-class ties vary across training folds, so pooled majority macro-F1 differs from the mean of fold macro-F1; these are distinct aggregation definitions, not an omitted class.

![Diagnostic and controls](../results/caption-diagnostic/development-1000/figures/diagnostic-controls.png)

### Per-class precision and recall

All supports are 100; full per-class F1/support and all fold reports are in `classification.json` and `per-class.csv`.
| Team | Qwen precision | Qwen recall | Florence precision | Florence recall |
|---|---:|---:|---:|---:|
| alfaromeo | 0.645 | 0.710 | 0.537 | 0.650 |
| alphatauri | 0.667 | 0.680 | 0.577 | 0.560 |
| alpine | 0.789 | 0.860 | 0.736 | 0.810 |
| astonmartin | 0.929 | 0.790 | 0.606 | 0.630 |
| ferrari | 0.828 | 0.960 | 0.737 | 0.730 |
| haas | 0.707 | 0.650 | 0.740 | 0.570 |
| mclaren | 0.938 | 0.900 | 0.871 | 0.810 |
| mercedes | 0.685 | 0.850 | 0.467 | 0.560 |
| redbull | 0.837 | 0.870 | 0.720 | 0.670 |
| williams | 0.742 | 0.460 | 0.686 | 0.590 |

Qwen3 is not better for every class: Williams recall is 0.46 versus Florence 0.59. Common Qwen errors include Williams→Alpine (21), Aston Martin→Mercedes (15) and Haas→Alfa Romeo (13). These are compatible with overlapping livery palettes; they are observations, not proof of the causes. All raw and row-normalized confusion matrices for all nine variants are exported as CSV.

![Out-of-fold confusion matrices](../results/caption-diagnostic/development-1000/figures/confusion-matrices.png)

### Source sensitivity and population limits

| Source | Qwen macro-F1 | Florence macro-F1 | Qwen colors-only | Florence colors-only |
|---|---:|---:|---:|---:|
| F1 Car Teams.v1i.folder | 0.747 | 0.593 | 0.687 | 0.537 |
| Formula One Car Detection.v3i.yolov8 | 0.784 | 0.714 | 0.696 | 0.645 |

The full development release has 645 folder and 13,834 detection samples (4.45%/95.55%), whereas this diagnostic is 49.6%/50.4%. Its aggregate score is not a release-weighted estimate. Qwen nevertheless retains strong signal within the detection source, so its advantage is not confined to folder images. Class/source/year/style distributions and augmented-image multiplicity still differ. The diagnostic shares 76 sample IDs and 91 groups with the earlier 100-image pilot; this exposure is disclosed rather than calling it a fresh final assessment. All reserved confirmation groups remain excluded.

### Caption coverage, identifiers and repetition

| Measure | Qwen3 | Florence v6 |
|---|---:|---:|
| Generation successes | 1000 | 1000 |
| Generation failures | 0 | 0 |
| Previously saved raw captions reused | 12 | 76 |
| Newly generated captions | 988 | 924 |
| Empty cleaned captions | 0 | 6 |
| Flagged cleaned captions | 0 | 6 |
| Raw captions with known identifier matches | 12 | 632 |
| Raw captions with digits | 0 | 445 |
| Distinct cleaned texts | 999 | 838 |
| Mean raw words | 38.085 | 98.079 |
| Mean cleaned words | 38.071 | 35.015 |

Raw and cleaned manifests each retain all 1,000 selected samples. Qwen nonempty coverage is 100%; Florence is 99.4%. All six empty Florence documents remain in the metrics. There were 1,912 new scored image inferences plus two separate real-image warm-ups, 88 raw-cache reuses and no generation failures or retries. Nonempty coverage is not exhaustively assessed semantic usability. No Qwen output reached the 128-token cap or consisted of a degenerate repeated-character string.

The frozen-alias/digit/placeholder audit found zero residual matches in both primary text sets. Qwen removed known spans in 12 rows (Pirelli ten occurrences, red bull two and ALPINE one; one row can contain multiple matches). Florence raw text contained known names in 632 rows and digits in 445. These lexical findings do not establish that unknown/misspelled identifiers are absent. No new aliases were learned from classifier features. Repeated captions remain separate group-linked records; text similarity did not regroup or resplit images.

### Influential features and shortcuts

Top positive coefficients from fold 0 are shown below; all 15 features/class/fold and vocabulary/IDF values are retained. Coefficients from differently fitted vocabularies are not averaged as if they shared identical scaling.
| Team | Qwen3 first five features | Florence first five features |
|---|---|---|
| alfaromeo | dominant red, red, white, red and, livery with | red and, red, white, black accents, and white |
| alphatauri | dark blue, white, dark, predominantly white, white and | is white, white, shows black, red accents, with black |
| alpine | dominant blue, blue body, blue, pink, white accents | shows blue, blue formula, blue, pink, pink formula |
| astonmartin | dominant teal, teal, teal body, teal and, dark green | green, is green, green and, shows formula, green in |
| ferrari | red body, dominant red, red with, car is, is predominantly | red formula, shows red, one car, red, is red |
| haas | features white, and blue, white, bold red, red and | with red, white with, is white, and blue, blue accents |
| mclaren | orange, dominant orange, orange body, orange and, with blue | orange, orange and, is orange, blue in, and blue |
| mercedes | teal, with teal, teal accents, teal accent, silver | is black, with green, shows formula, and green, green accents |
| redbull | bold, with bold, bold red, dominant black, and yellow | shows car, yellow, and yellow, yellow accents, and orange |
| williams | dominant blue, blue and, blue, livery with, stripes across | blue and, blue, is blue, shows blue, and white |

Palette terms dominate, and the predeclared colors-only Qwen result (macro-F1 0.693) demonstrates that explicit names are unnecessary for substantial signal. Primary text improves to 0.769, but that difference cannot be attributed solely to valid bodywork details: template phrases such as “car is,” “shows formula” and “with bold” can also be predictive. Generator style, repeated stock wording, background/year cues, implicit pretrained recognition and residual unknown identities remain possible shortcuts. The shuffled-label controls near chance support correct evaluation plumbing; they cannot prove identifier leakage is absent.

The [representative sheet](../results/caption-diagnostic/development-1000/images/representative-oof.jpg) uses the first sample by ID for each of Alfa Romeo, Alpine, Aston Martin and McLaren, displaying actual cleaned captions and out-of-fold predictions. These illustrative examples are not a new exhaustive visual-quality score.

### Actual computation

| Measure | Qwen3 | Florence Large |
|---|---:|---:|
| Uncached images/second | 1.080 | 1.747 |
| Uncached inference seconds | 914.753 | 528.808 |
| Measured stage wall seconds | 935.164 | 570.784 |
| Load seconds | 3.004 | 3.922 |
| Separate warm-up seconds | 1.039 | 4.467 |
| Sampled total GPU peak MiB | 6066.000 | 5511.000 |
| Minimum sampled free GPU MiB | 1955.000 | 2510.000 |
| Full 18,099-image request-time projection (hours) | 4.65 | 2.88 |
| Remaining 17,099-image request-time projection (hours) | 4.40 | 2.72 |

Both models ran sequentially on RTX 3070 Laptop (8,192 MiB, driver 576.52), without OOM or CPU fallback. GPU totals are NVIDIA samples at 0.5-second intervals, include background processes and can miss brief peaks. Qwen increment above idle baseline was 3,939 MiB; Florence was 3,377 MiB. Florence additionally measured PyTorch allocator peaks of 2,727.71 MiB allocated and 3,124 MiB reserved, which are different measures from device totals. Timing excludes cached rows from uncached throughput, separates loading/warm-up and reports stage checkpoint overhead. Projections exclude startup, additional writes/retries and quality review; these are not executed full jobs. The more substantial 1,000-row workload gives slower Qwen throughput than the old failure-enriched 20-image screen; no unmeasured thermal cause is asserted.

Fixed classification/control fitting and prediction took 2.106 timed seconds; complete classification Python startup/evaluation/artifact wall time was 5.567 seconds. Primary models used 1347, 1370, 1375 Qwen features and 1147, 1146, 1154 Florence features per fold. All primary fits converged within 20–27 solver iterations, well below 1,000; all variant iteration records are saved. There was no parameter search or repeated classifier optimization.

Exact environment: Python 3.12.16; torch 2.14.1+cu126; torchvision 0.29.1+cu126; framework CUDA 12.6; transformers 4.49.0; scikit-learn 1.9.1; NumPy 2.5.5; SciPy 1.18.1; Pillow 13.0.0. The portable backend remains llama.cpp b13171/CUDA 12.4. No packages/models were installed/downloaded. `effective-classifier-settings.json` records installed defaults (including the API’s deprecated penalty sentinel and effective `l1_ratio=0`); the estimator settings were not silently changed to current website defaults. Host process peak RSS and energy use were not measured.

### Validation, preservation and final recommendation

Independent validation passed: 9,000 out-of-fold predictions, pooled and fold metric replay, 18 training-only vocabulary/IDF re-fits, all 2,000 caption joins/cleaning replays, selected development crop byte checks and 281 source/environment/earlier-evidence checksum checks. All 266 previously indexed evidence files, their three indices, eight frozen release metadata artifacts, the Python project/lock and two earlier rule files remain unchanged. No fresh full raw/held-out-image hash audit was performed; earlier full integrity evidence is preserved, and this code wrote only separate diagnostic artifacts.

CPU regression suite: **62 passed, six GPU tests deselected, 25.19 seconds**. Ruff lint/format passed (50 Python files); strict OpenSpec validation passed all seven items. Actual GPU acceptance is the two real caption runs, not mocked/import-only success. The executed caption-runner snapshot matches the recorded run hash; the current wrapper subsequently adds a completed-run no-op guard so repeated commands preserve measured costs and avoid model loading. No generation/filter/classifier parameters changed after observing scores.

**Select Qwen3 as the recommended next caption generator for approval**, retaining this exact prompt/generation profile and minimal global filter, raw outputs, all failures/empty rows and the documented quality limitations. Its 0.109 macro-F1 advantage over Florence, strong results in both sources, meaningful color-only signal, stable fold advantage and complete nonempty diagnostic coverage justify spending the estimated roughly 4.65 inference hours for a full 18,099-image pass (roughly 4.40 hours for 17,099 additional images, plus overhead). Florence is faster but has weaker diagnostic signal and six empty cleaned documents.

This is a recommendation, not an accepted production configuration or a guarantee of full-population coverage. The failed visual-quality experiment remains valid; useful discriminative representations can contain errors. The class/source-balanced, development-exposed subset and three folds do not support claiming final test accuracy, statistical independence, absence of shortcuts, LSTM/GRU performance or multimodal gains. Production acceptance and any revision of full usable-caption criteria need an explicit later review decision. Stop here: no full corpus, confirmation/test captioning, CNN/RNN training, archive or new model exploration.

Implementation files: `configs/caption-diagnostic.yaml`,
`src/gridvision/captions/diagnostic.py`, `diagnostic_inference.py`,
`scripts/report_caption_diagnostic.py` and `tests/test_caption_diagnostic.py`.
README, workflow/development documentation, project OpenSpec context and the active
proposal/design/specifications/tasks were synchronized. Config/source snapshots,
resolved parameters, environment versions, raw/clean manifests, GPU logs, vocabulary
records, metrics, predictions, coefficient features, plots and validation receipts
are preserved in R. Repeating completed commands was checked to perform no new
inference or classifier fits and to preserve all original measured outputs.
The diagnostic GGUF entry point does not enable full/test generation; any approved
production run still needs its separate accepted policy and scoped implementation.
