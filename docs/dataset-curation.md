# Dataset curation workflow

This is roadmap change 2, `curate-team-classification-dataset`. It performs no
caption generation, pretrained downloads or model training. Both raw exports remain
immutable. The user's `openspec.zip` is unrelated and is left untouched.

## Commands

From the checkout, using the uv variable/setup in README:

```powershell
& $uv run --locked gridvision dataset inspect --config configs/dataset.yaml
& $uv run --locked gridvision dataset review --config configs/dataset.yaml
& $uv run --locked gridvision dataset finalize --config configs/dataset.yaml
# Use the actual manifest directory printed by finalization:
& $uv run --locked gridvision dataset validate --release data/manifests/RELEASE_ID
& $uv run --locked pytest -q
& $uv run --locked ruff check src tests scripts
& $uv run --locked ruff format --check src tests scripts
```

Every command accepts `--project-root`; all configuration paths are relative to it.
`inspect` inventories both sources, parses mixed box/polygon rows, writes crops,
finds exact and near candidates, groups related sources, and reports provisional
dispositions and actual review workload. It uses checksum-keyed ingestion and
fingerprint caches, validating input identities rather than trusting filenames.
`review` replays actual decision files and rebuilds affected derived evidence.
`finalize` returns exit 2 with a blocked report when ten-class/support/split
constraints are infeasible. It does not silently drop teams or weaken thresholds.
`validate` reloads the release and verifies raw/derived checksums, retained coverage,
source relationships and every test/development-fold boundary.

## Labels and geometry

Class IDs 0-9 are, in order: alfaromeo, alphatauri, alpine, astonmartin, ferrari,
haas, mclaren, mercedes, redbull, williams. Detection IDs are resolved from the
actual YAML class names through the explicit mapping in `data/settings.py`.
Drivers, safety/medical cars, incidents, flags and track features are not mapped.

Four coordinates mean center/width/height; even coordinate lists with at least
six entries mean polygons. Validate finite values and nonzero geometry per row,
including mixed files. Preserve raw paths, splits, hashes, row references and
numeric geometry. Nontrivial EXIF orientation is quarantined rather than rotating
pixels independently of annotations. Crops use enclosing rectangles, clipping,
5% padding per side and floor/ceil bounds with 1e-9 pixel rounding stabilization.
RGB PNG output preserves native exported resolution and introduces no augmentation.
Stretching already present in the folder export cannot be reversed reliably.

## Initial configurable policy

See `configs/dataset.yaml`. Soft warnings are target side below 64 pixels, area
below 1% of its frame, boundary contact within one pixel, and small coordinate
repairs within 0.005 normalized units. These do not imply automatic exclusion or
individual manual review. Clipping loss above 10%, annotated other-team overlap
above 10%, conflicting exact-target labels, and groups above 100 parents are
explicit unresolved high-risk cases and are conservatively quarantined unless
genuine decisions resolve them. This is risk management, not proof that excluded
images are wrong. Retained class sizes have no cap and are not balanced by deletion.

Byte and normalized RGB pixel hashes detect exact evidence, preserving aliases.
The 64-bit dHash threshold is 5; full/center parent views and target crops are
screened in bounded blocks without silently truncating candidates. Filename stems
are weak family hints. All uncertain related sources are grouped conservatively;
near hashes never automatically establish duplicate identity or choose which car
to delete. Only exact same-label target copies and actually confirmed augmentation
correspondences receive deterministic representatives. Same-parent different cars
remain distinct samples. Excluded bridge nodes remain in source groups.

## Practical review and truthful origins

The report shows actual pair/family counts, priority cases, and estimated effort
before imposing review. Routine QA samples up to ten targets per team per source
(200 maximum). Estimates use 5-15 seconds per routine image and 30-90 seconds per
priority family; these are planning estimates, not measured human throughput.
Family sheets show representative members; complete membership and edges are saved.
There is no mandatory pair-by-pair review of thousands of low-risk samples.

Optional JSONL decisions live at `data/reviews/curation.jsonl`. No fabricated human
approvals are created. Records require `reviewer_type: human` or `agent` and a reason.
Automated policy decisions are separately recorded in group origin/exclusion fields.
Target records use `kind: target`, the actual `target_id` as `id`, expected
`image_sha256`, and `decision: accept|correct|exclude|unresolved`. Corrections can
supply a canonical `team` and `[left,top,right,bottom]` normalized rectangle.
Annotation path/hash/row and `raw_geometry`/`raw_team` preserve original evidence; effective geometry and the
decision record explain the correction. Unknown/stale references are errors.

Family records use `kind: family`, sorted parent `members`, `id` equal to the
canonical membership identity, and `decision: unrelated|same_photo|related|uncertain|
augmentation_family|accept_group|exclude`. Augmentation decisions explicitly list
corresponding `target_families`, avoiding the false assumption that every car in a
multi-car frame is the same target. Rejecting a near relationship never overrides
mandatory exact-parent/target evidence. Actual agent visual observations are agent
QA, not human verification or exhaustive ground truth.

## Releases, evidence and limitations

Draft artifacts: `data/interim/curation/`, including raw inventory, all targets and
provenance, exact/near statistics, complete relationships, groups, reports, contact
sheets and workload. Bulk release crops/evidence: `data/processed/<id>/` (ignored).
Compact release manifests/source/group records: `data/manifests/<id>/` (versionable).
Run logs and environment metadata use the foundation's timestamp/UUID directories.

IDs depend on relative source paths, raw bytes, target definitions and effective
policies, not absolute checkout location or wall-clock UUIDs. Release identity also
covers review inputs, implementation/source digest and lock digest. Frozen test
membership cannot be silently edited; validation rejects changed active reviews or
curation policy as requiring a replacement release; changed source evidence requires a new release.

Keep the initial gates of 30 source groups per class, at least 5 in test and each
development validation fold, a 20% test target with 5 percentage-point tolerance,
and three grouped development folds. These are pragmatic support floors, not a
power analysis. A fixed-seed five-fold grouped allocation proposes five holdout
candidates; class counts and size alone choose among feasible candidates. No model
or caption metric is used. Preserve natural retained imbalance and report it.

Conservative groups are units under recorded evidence, not proof of independent
physical photographs. Weak hints can over-group and reduce support; partial crops,
unrecognized sequences or missing lineage can leave residual leakage. Unconfirmed
variants remain correlated samples inside their group. Routine sampled QA cannot
guarantee every folder label, crop identity or semantic truncation. Reports must
state these limitations and the actual excluded/retained counts, not promise that
passing split checks establishes perfect generalization.

## Review record example

Use actual IDs and hashes from `targets.jsonl`; placeholders below are explanatory:

```json
{"kind":"target","id":"ACTUAL_TARGET_ID","image_sha256":"ACTUAL_RAW_SHA256","decision":"exclude","reviewer_type":"human","reviewer":"REVIEWER_NAME","reason":"Two equally prominent cars; target cannot be identified"}
```

This is a schema example, not a recorded human decision. An agent must use
`reviewer_type: agent`. For a valid correction, use `decision: correct` and supply
`box_normalized: [left, top, right, bottom]` and/or a canonical `team`. Corrections
retain raw geometry and references while changing the effective sample/crop identity.

## Observed visual QA for this implementation

The agent inspected all 200 stratified QA cells (ten per team/source), the 20
retained representatives, and an additional 40 detection targets (20 McLaren and
20 Red Bull) after suspected label errors in those strata. These observations are
not human verification or an unbiased estimate of total label-error frequency.
Five folder targets with multiple/composite car views were excluded. Two suspicious
label families were quarantined together (8 parents/8 targets and 3 parents/9 targets)
rather than assigning unverified corrected labels. The seven authored records in
`data/reviews/curation.jsonl` truthfully identify the agent origin.

Full-size inspection confirmed that one apparently Ferrari-like QA thumbnail was
actually an Alfa Romeo Stake image; another suspected Renault image carried McLaren
branding. Neither received an invented exclusion or correction. Three cross-source
AlphaTauri pairs were visually checked: the underlying renders match despite aspect
ratio/stretch differences and unequal raw hashes. Their conservative groups already
keep them together. A fourth pair shows the same AlphaTauri race photograph,
including the matching background and car detail, with a stretched folder copy;
both parents are in group `cf6b4ed622ea064ed5cbdfa8`. Example evidence is in
`contact_sheets/shared_sources.jpg` and `contact_sheets/shared_photograph.jpg`.

Photos coexist with game/simulation screenshots, renders, graphics, rotated exports
and already stretched images. Domain proportions and capture seasons are not reliably
annotated; source-level counts are provided without pretending they measure these
domains. Sampled QA cannot guarantee every retained label or unique-car interpretation.
The high-risk and oversized groups are quarantined automatically; no exhaustive
human review of all similarity pairs or priority families is required for release.

The high-risk example sheet was also inspected: overlapping annotated teams can make
a geometrically valid crop ambiguous, and conservative exclusion does not mean every
flagged crop is unusable. The largest quarantined source-group sheet contains visibly
different scenes and teams, illustrating transitive over-grouping from weak filename
and perceptual links. We preserve the complete group and exclude it under the declared
risk policy; we do not claim all 1,065 parents in that group show one photograph.
Recovering such cases would require genuine family/edge decisions in a new release.
