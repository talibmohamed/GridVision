# Final saved-pilot caption quality assessment

12 December 2026. **Quality gate failed: do not freeze or generate the full corpus.**

All 100 saved Florence-2 Large richer/160 captions were visually assessed against their unchanged development crops. No new inference, model download, environment installation, held-out exposure or classifier training occurred. Dataset release `2e499524895fae75035d0722` remains the source of truth. OpenSpec remains at 15/19 tasks: real selection/full generation/acceptance tasks are not complete.

## Decision and scope

The preferred **development cleaning candidate** is `6-visual-focused`. It improves identifier hygiene and perceived accuracy over v5, but it is **not accepted as a production policy**. Major subject and geometry errors remain, one output becomes empty, and deletion removes useful livery/component details. The user's conditional permission to proceed therefore does not trigger. No user acceptance, frozen selection, full corpus or completion marker has been invented.

This decision does not reject the measured CUDA compatibility of Florence-2 Large. It rejects the assumption that this fixed generator plus these simple cleaners already supports 18,099 usable car descriptions. The report separates deterministic coverage and lexical checks from semantic correctness.

## Inputs and reproducibility

Pilot `62e1d06b50f79bb4a4dc311b`: 100 development samples, 100 distinct conservative source groups, ten teams, 50 images per source. Only saved profile `ec50fd829483da2a3cc31074` is used. Original model/processor revision: `microsoft/Florence-2-large@21a599d414c4d928c9032694c424fb94458e3594`. Task `<MORE_DETAILED_CAPTION>`, 160 new tokens, greedy FP16/eager inference, native preprocessing, batch 4, seed 42. The earlier measured 1.975 images/s and approximately 153-minute full-corpus projection remain historical estimates, not a new executed workload.

Pinned dependency and asset details are in the [original benchmark](caption-benchmark.md). Dependencies and assets were not changed during this assessment. The complete raw caption and raw model-output strings remain unchanged; new cleaning outputs live in a separate comparison manifest. Previous 20-image ratings and all earlier benchmark evidence are retained.

Run from the project root using the existing locked caption environment:

```powershell
& .tools/bin/uv.exe run --locked --extra captions python scripts/assess_caption_cleaning.py --sheets
& .tools/bin/uv.exe run --locked --extra captions python scripts/assess_caption_cleaning.py --candidate1-sheets
& .tools/bin/uv.exe run --locked --extra captions python scripts/summarize_caption_quality.py
& .tools/bin/uv.exe run --locked --extra captions python scripts/plot_caption_quality.py
```

The plot uses the existing separate `.cache/plotting` artifact runtime; it installs nothing. Review records are actual saved assessments, not automatically generated semantic labels. Rebuilding tables consumes those records; it does not pretend to conduct another visual review.

## Method and review limitations

The same agent inspected all 20 five-image comparison sheets (100 images), read the captions, and recorded image-specific notes. The final revised cleaner's complete 100-caption output was checked against that visual inspection; selected final sheets were checked for rendering. There are 100 assessments per policy, 300 policy/sample assessments in this round. The preserved previous 20 richer-caption ratings are a separate round and are not added to the denominator. No human review, blinded review or independent adjudication is claimed.

Accuracy: 0 wrong/unusable, 1 substantial errors, 2 mostly correct with uncertainties or minor errors, 3 visible assertions supported. Supported-detail scores: 0 no useful supported car detail, 1 coarse car/color, 2 several supported attributes, 3 distinctive livery/shape/component combination. An unsupported flag means at least one assertion is false **or cannot be established confidently from the crop**. It is not a verified-false-fact rate, nor a standard caption metric. Counts are per caption, not per assertion. Empty output receives accuracy/detail 0 and is not counted as hallucinating a fact.

This full-pilot review is deliberately conservative about unseen suits, hands, wheel condition, events and camera/context claims. In the repeated 20-image subset, unsupported flags changed from 16 to 20 and accuracy ratings changed on nine images. `review-repeatability.json` preserves that disagreement. Captions did not change: these differences expose the subjectivity and limited repeatability of a single-agent rubric. Do not compare the earlier 20-image mean with the current 100-image mean as if they were the same evaluation or treat the new scores as expert ground truth. The decisive failures below are concrete wrong subjects, incorrect geometry and empty output, rather than a threshold imposed retrospectively on the subjective mean.

## Policies and measured comparison

V5: unchanged whole-name/alias masking to `[identifier]`, retaining nearly all narrative. Candidate 1: a first deletion draft, preserved as a failed development experiment; it left grammatical fragments, AMG/other aliases and digits. V6: global sentence/branding-clause deletion, with recorded rule matches; it removes speculative/intent/context sentences, driver/person claims, identity text and numeric statements, rather than inventing replacement facts. Color/component sentences survive when separable. No image label, team-specific threshold or per-image exception controls cleaning.

V6 is a small regular-expression policy. It is intentionally not an image-grounded semantic verifier. Broad deletion can remove true details, photo/render context, driver helmet colors, useful logo shapes and even sentences containing `3D`; pronouns or subjective adjectives can survive. Rule development and evaluation use the same pilot, so measured improvement is optimistic and is not an unbiased generalization estimate.

| Policy (same 100 images) | Accuracy /3 | Supported detail /3 | Any unsupported assertion | Zero supported detail | Mean words | Lexically usable |
|---|---:|---:|---:|---:|---:|---:|
| v5 | 1.46 | 2.00 | 99 | 10 | 95.52 | 100 |
| Deletion draft | 1.86 | 1.83 | 73 | 11 | 53.88 | 100 |
| Visual-focused v6 | 2.23 | 1.44 | 47 | 20 | 36.15 | 99 |

Relative to v5, v6 removes about 62% of words and reduces supported detail by 28%. It improves the observed accuracy mean by 0.77 but doubles the count with no supported distinctive detail. All 100 v5 outputs passing a lexical proxy clearly did not mean all were scientifically useful descriptions. V6's 99/100 lexical coverage similarly must not be presented as semantic usable coverage.

![Cleaning comparison](../results/caption-quality-final/62e1d06b50f79bb4a4dc311b/images/cleaning-comparison.png)

## Identifier placeholders and racing-number shortcuts

| Diagnostic | v5 | Draft | V6 |
|---|---:|---:|---:|
| Captions with placeholders | 61 | 0 | 0 |
| Total placeholders | 127 | 0 | 0 |
| Captions with explicit numeric racing-number phrases | 27 | 0 | 0 |
| Captions with any digit | 38 | 10 | 0 |
| Matches to the additional development alias/branding audit | 20 | 10 | 0 |

The additional audit includes recognizable identity remnants and misspellings such as AMG, Alpiauri, ORLEN/ORLEX, TeamViewer and Aronco, plus quoted branding variants. It is a diagnostic lexicon built from observed development text, not proof every matched OCR-like word uniquely identifies a class. It does not change v5 or the generator. V5's previous zero count meant zero matches under its known rules, not zero possible identifiers; this fuller audit demonstrates the distinction.

Placeholder count itself varies by class: mean 0.1 for McLaren, 2.0 for Mercedes and 2.2 for Red Bull in this balanced pilot. Repeated neutral tokens can therefore expose recognition frequency, not just missing words. Racing numbers are potential driver/team/season proxies even when hallucinated; numbers such as 44 appearing on the wrong car do not make the feature statistically independent of class.

We measured descriptive categorical association without fitting classifiers. For a feature F and team Y, empirical mutual information is

$$\widehat I(F;Y)=\sum_{f,y}\widehat p(f,y)\log_2\frac{\widehat p(f,y)}{\widehat p(f)\widehat p(y)}.$$

Features are placeholder count and the ordered tuple of numbers in explicit `number N` phrases. All 100 groups are distinct. A 1,000-permutation reference shuffles class labels within source (seed 42), preserving class/source totals. V5 placeholder-count MI is **0.490 bits**, versus **0.373** mean under permutation (descriptive p=0.026). Racing-number MI is **0.881 bits**, versus **0.788** under permutation (p=0.001). The large null value for sparse number categories shows finite-sample bias: empirical MI is not a demonstrated classifier score. Hypotheses/features were selected during development, so p-values are exploratory, without confirmatory/multiple-testing claims. Full contingency summaries are saved.

For V6 both features are constant/absent and their empirical MI is zero. Other shortcuts remain: livery, remaining text structure, omission patterns, genericity, pretraining recognition and unknown aliases. Deleting placeholders/numbers cannot establish absence of leakage or statistical independence from team. No source group or partition was changed.

## Concrete failures and representative examples

Nine raw captions have conspicuous subject/narrative or geometry failures: pilot numbers **6, 20, 27, 48, 59, 60, 69, 70, 87**. These include flower, keyboard, chair/table/light-source, distressed-face, panda, imagined collision/prone driver, face/flower, airborne upside-down car and candle/jar narratives. This is a deliberately difficult pilot, so 9/100 is not an estimate of population failure prevalence. Tiny/partial crops and augmentation rotation contribute; the preserved crop release is not modified to hide them.

- **#3:** V5 retains car colors plus race-speed/intensity language and ORLEN text. V6 retains two white/red cars and striped curbing while deleting the identity/context statements: an informative improvement.
- **#36:** V5 guesses precise driver suit and helmet colors in a small front-view crop. V6 keeps only dark car with green/blue accents: safer but less informative.
- **#37:** Every sentence mixes identities, motion or logo descriptions; V6 becomes **empty**. No generic fallback or fabricated replacement was inserted.
- **#59:** Both retain a panda-face narrative for a tiny racing-car crop. Masking and sentence deletion cannot repair an incorrect subject.
- **#70:** Rotation is mistaken for an airborne car, with front/rear confusion. V6 still retains the false geometry.
- **#90:** V5 invents a hand resting on the rear wing. V6 removes it while retaining dark/red/yellow flame-like livery.

![Examples 36–40, including empty #37](../results/caption-quality-final/62e1d06b50f79bb4a4dc311b/images/08.jpg)

Raw captions, both final cleaned alternatives, the failed draft, all deletion evidence and sample/crop identities are saved in the comparison manifests. All 20 final and 20 draft contact sheets are preserved.

## Selection justification and stopping condition

V6 is preferred to v5 **for further development** because it removes the measured placeholder/number/branding proxies and reduces unsupported narrative without another model or inference pass. It is not production-ready: 47 captions retain an unsupported assertion, 20 have zero supported distinctive detail, one is empty, and several have major wrong subjects. Cleaning cannot identify the correct car when the underlying pixels/caption do not support it. The generator's fluency and CUDA throughput do not resolve this.

The stop is based on the user's explicit instruction to stop on significant quality/integrity problems. We do not waive complete usable coverage, generate the test set to investigate errors, drop problem samples, modify frozen partitions, accept a reduced corpus or fabricate user acceptance. The stricter cleaner fails the existing complete-usable-caption validation gate on #37, as expected. Syntax checks alone would miss wrong subjects.

Next review should resolve how low-information/partial/rotated crops and irreducibly wrong captions are to be handled before any production acceptance. Options requiring a review decision include a development-only crop/rotation investigation, a better clause-preserving cleaner, or explicit acceptance of a documented partial/noisy text modality. None has been implemented implicitly, and none authorizes changing this frozen release or training classifiers.

## Validation and experimental evidence

Offline CPU suite: **52 passed, six GPU tests deselected (29.66 seconds)**. Added tests cover preservation of useful colors while removing identifiers/numbers, idempotence, truthful empty-text flags and the inability of a cleaner to turn a wrong flower caption into a real car description. Ruff lint/format and strict OpenSpec results are recorded in `validation.json`. GPU/model tests were not repeated because inference code/assets were unchanged and the request prioritizes saved outputs. Earlier real CUDA tests remain historical evidence, not new measurements.

`results/caption-quality-final/62e1d06b50f79bb4a4dc311b/` preserves policy/config/lock/asset identities, immutable input references, 300 actual policy assessments, comparison JSONL, shortcut/permutation results, identifier audit, review-repeatability evidence, expected validation refusal, decision, contact sheets and PNG/PDF/SVG figures. `integrity.json` reports a fresh read-only comparison with the original raw/frozen-release baselines. No release completion is claimed. Full-run duration, throughput, retries, failures and corpus lengths are **not applicable: that run did not start**.

Caption representations remain derived from images, not additional independent observations. This pilot does not estimate within-group correlation because it includes one image per group; identical V6 captions across different groups indicate genericity, not permission to merge image groups. Quality policy is selected on development data; no held-out text/image evidence is used. Later learned text preprocessing must still be fitted on training folds only; multimodal improvement remains an empirical question.

## References

- `DeepLearning-Project-2025.pdf`, pages 2–3, and the archived foundation/curation specifications.
- [BLIP paper](https://arxiv.org/abs/2201.12086), [Florence-2 paper](https://arxiv.org/abs/2311.06242), and [pinned Florence-2 Large model](https://huggingface.co/microsoft/Florence-2-large/tree/21a599d414c4d928c9032694c424fb94458e3594).
- Original [benchmark methodology and measured evidence](caption-benchmark.md), [workflow mathematics](caption-workflow.md), and preserved Roboflow provenance/licensing records in the dataset release.
