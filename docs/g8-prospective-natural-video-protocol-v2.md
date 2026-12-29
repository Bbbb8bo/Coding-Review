# Prospective natural-video policy experiment protocol v1

## Purpose and scope

This protocol addresses the remaining empirical gap identified in the latest review. It tests three frozen window-selection policies on a natural-video benchmark with a standard forecaster, using both matched-update and matched-wall-clock budgets.

The primary benchmark is **UCF101**. The primary unit is an individual video clip. KTH is excluded from this protocol unless a separate untouched KTH roster and a complete provenance audit are available before freeze. Existing G4L UCF101 runs are engineering evidence and cannot be relabeled as results from this standard-forecaster experiment.

The experiment asks a bounded question. Under the frozen UCF101 preprocessing, forecaster, training seeds and budget, does a cheap shuffle screen or a clean short-model pilot choose a window whose held-out risk is lower than the always-long reference? It does not claim universal superiority of any policy or architecture.

## Existing artifacts and provenance status

The following artifacts are available locally and must be audited before freeze.

| Artifact | Current status | Use in this protocol |
|---|---|---|
| `D:\coding review\data\raw\ucf101\UCF101.rar` | Present. 6,932,971,618 bytes. SHA-256 `ca281b51ceea2f8b...` (full value must be copied into the freeze manifest). | Raw source and archive identity. |
| `D:\coding review\g4l-pilot-150-02\reindex\study-manifest-v3.json` | 1,688 rows, 1,390 train and 298 selection. Manifest SHA-256 `04082e644b12c4979b18d3dcb292f3bb0869291c60f83caa3f3e65b4d393f118`. | Train/select roster and calibration only. |
| `D:\coding review\g4l-evaluation-v3-evidence.zip` | Contains `evaluation-manifest-v2.json` with 694 evaluation rows across 101 actions, plus a decoded cache and old G4L scores. | Candidate assessment roster only after contamination audit. It was opened by a previous G4L evaluation, so it is not automatically an untouched roster for this new study. |
| `D:\coding review\g4l-evaluation-v3-evidence.zip` checkpoints | Six endpoint and six selection-best G4L checkpoints for seeds 2024/2025/2026 and windows 2/10. | Historical engineering evidence. They are not valid substitutes for the frozen standard forecaster checkpoints. |

The freeze manifest must record the complete archive hash, train/select manifest hash, assessment manifest hash, all derived-cache hashes, decoder path/version/hash, source commit, package hash, and the prior-access audit. If the prior-access audit cannot show that the candidate assessment roster was never used to choose a threshold, pilot length, architecture, seed or conclusion, the roster is contaminated for this protocol. In that case, create a new UCF101 assessment roster from disjoint groups and freeze it before reading any frames.

## Data split and access order

1. **Train** rows are used for fitting final candidates and the clean pilot.
2. **Select** rows are used for the five-shuffle threshold check, clean-pilot action, wall-clock calibration, motion-bin cut-points, and engineering diagnostics.
3. **Assessment** rows are read exactly once after the freeze manifest is complete. No policy threshold, pilot length, checkpoint, action subset, decoder rule or motion cut-point may be changed after that read.
4. The sealed test set is not opened in this experiment.
5. Every roster identifier must be unique and ordered by the frozen manifest. Missing, duplicated or silently reordered rows are a hard stop.

## Frozen forecaster and training matrix

Use one standard forecaster selected before freeze. The recommended choice is the already audited standard SimVPv2/gSTA adapter. The architecture name, source commit, parameter count, input channels, spatial resolution, normalization, optimizer, batch size, learning-rate schedule, data order, update interval and decoder settings must appear in the freeze manifest.

For each seed in `{2024, 2025, 2026}` and each context window in `{2, 10}`, train one final candidate on the UCF101 train roster for exactly 3,000 updates. Preserve the complete checkpoint hash and order hash. The same final candidate matrix is used by all policies. A failed fit is recorded as failed and is not silently replaced by a later run.

The long candidate always consumes ten input frames. The short candidate always consumes two input frames. Both predict the same ten future frames, use identical target origins, and use the same preprocessing and metric implementation.

## Three frozen policies

### Policy A: `locked-5-shuffle`

1. Use the frozen ten-frame candidate and five fixed, distinct nonidentity permutations of the first eight input frames. The final two history frames remain in their original positions.
2. Apply exactly the same permutations to every select clip. The permutation list, order, and random seed are frozen before assessment.
3. Let `C` be clean ten-frame copy-baseline MSE and `S` be the mean shuffled-minus-clean prediction MSE over the five permutations, aggregated over select clips.
4. Choose ten frames when `S / C >= 0.05`, otherwise choose two frames. Ties and zero-denominator cases are resolved by a predeclared rule and logged. No threshold tuning is allowed after assessment access.
5. Evaluate the selected action with the corresponding frozen 3,000-update final candidate.

### Policy B: `clean-pilot`

1. Train a short two-frame pilot only on train rows. Its update count is fixed by the budget track before assessment access.
2. Evaluate the pilot and the frozen long candidate on select rows using identical targets, origins, batches and metric code.
3. Choose the window with lower select MSE. Exact ties select ten frames.
4. The pilot is a selection instrument. Assessment metrics must use the frozen final short or long candidate, never the pilot weights unless the freeze manifest explicitly declares them as the final candidate.

### Policy C: `always-long`

Always select the ten-frame final candidate. This is the no-screening reference and is evaluated on the same assessment clips as the other policies.

## Budget tracks

### Matched-update

All final short and long candidates use exactly 3,000 updates. Screening time, final training time and inference time are reported separately. This track makes update count comparable and does not make a wall-clock claim.

### Matched-wall-clock

Before assessment access, measure the end-to-end cost of the five-shuffle screen and a frozen candidate set of short-pilot update counts `{50, 100, 150, 300}` on train/select. The measured cost includes model load, frame transfer, scoring, aggregation and pilot training. The data-cache state, device, thread limits and loader settings are identical between methods.

Choose the largest pilot count whose mean cost is no more than 5% above the five-shuffle cost. If none is within the tolerance, choose the largest count below the shuffle cost and report the shortfall. If every candidate exceeds the shuffle cost, mark the wall-clock track infeasible and retain the matched-update track without changing the threshold. Freeze the timing table and chosen pilot count before assessment access.

## Motion and forecast-step analyses

The primary outcome is MSE at forecast steps 1 through 10 and their unweighted ten-step mean. The same target frames and clip origins are used for every policy.

For motion stratification, compute a deterministic history-motion score on train/select as the mean absolute pixel difference between consecutive context frames. Derive the lower and upper cut-points from the train/select distribution only, using fixed one-third and two-thirds quantiles. Freeze those numeric cut-points before assessment access and assign assessment clips to low, middle or high motion using the frozen values. If a clip cannot be decoded under the frozen decoder, stop the run instead of replacing it.

Report overall and motion-stratum results separately. Do not claim that motion causes a policy advantage. The analysis only reports whether the policy difference varies across the predeclared strata.

## Statistical units and estimands

- Primary unit: UCF101 video clip. Frames and forecast steps are repeated measurements within a clip and are never treated as independent bootstrap observations.
- Secondary unit: action class. Report macro-averaged action means and action-level bootstrap intervals as a sensitivity analysis.
- Primary comparison: paired policy difference on the identical assessment clips.
- Aggregate point regret: the assessment risk of the policy action minus the lower aggregate risk of the two fixed windows on the same assessment roster.
- Per-clip oracle regret: the policy's clip loss minus the lower clip loss between the two fixed windows, averaged over clips. These are distinct quantities and must never share the unqualified label `regret`.
- Bootstrap: resample clips for the primary interval and action classes for the secondary interval. Use a fixed bootstrap seed and replicate count declared before assessment. Report training-seed variation separately rather than pooling seeds as independent deployment samples.

## Required outputs

Each run must produce the following, with hashes in a top-level manifest.

- `freeze-manifest.json` with all roster, data, decoder, code, checkpoint, threshold, pilot and timing hashes
- `prior-access-audit.json` for the candidate assessment roster
- `policy-decisions-select.csv`
- `timing-calibration.csv`
- `evaluation-metrics-step.csv` with one row per policy, seed, clip and forecast step
- `evaluation-metrics-clip.csv` with aggregate clip metrics and motion stratum
- `evaluation-metrics-action.csv` with action macro-averages
- `policy-costs.csv`
- `bootstrap-ci.csv`
- `run.json`, environment capture, stdout/stderr logs and package manifest
- a reproducible script that regenerates all tables and figures from these files

Video frames, weights and raw archives stay outside Git. The evidence archive may contain them only when required for reproducibility and must include a manifest with SHA-256 values.

## Hard stops

Stop without retrying if any of the following occurs.

- Assessment bytes are read before the freeze manifest and prior-access audit are complete.
- Any archive, roster, cache, decoder, source or checkpoint hash differs from the frozen value.
- A policy decision uses assessment metrics or an assessment-derived motion cut-point.
- A duplicate, missing or reordered clip identifier is found.
- Unknown codec, frame rate, spatial shape, NaN/Inf metric, output collision, disk exhaustion, OOM or timeout occurs.
- The standard forecaster cannot be reproduced from the declared source commit.
- The matched-wall-clock pilot count cannot be determined by the frozen rule.

Keep the failing command, traceback, last verified artifact and environment record. Do not silently retry or substitute a clip, model, decoder, threshold or seed.

## Fallback and interpretation rules

1. If the existing 694-row evaluation roster fails the prior-access audit, do not call it untouched. Freeze a new disjoint UCF101 roster or report this experiment as infeasible.
2. If the new standard forecaster cannot be trained or evaluated, retain the existing G4L results as historical engineering evidence and do not claim the reviewer's requested replication.
3. If matched-wall-clock is infeasible, report the matched-update result as the primary budget track and explicitly label the wall-clock comparison unavailable.
4. If motion stratification fails but aggregate evaluation succeeds, report aggregate results and omit motion claims. Do not invent bins after the fact.
5. If only one seed or one subset completes, preserve it as a partial engineering result and do not present it as a full policy comparison.
6. If every policy is statistically indistinguishable, report the null result. It is still informative about the limits of the screen under this benchmark and budget.
7. If the policy changes the selected window but does not improve assessment risk over always-long, retain that negative result and revise the paper's claim toward a conditional failure characterization.

## Completion criterion

The experiment is complete only when the untouched-roster status is proven, the freeze manifest is immutable, all three policies have valid matched-update results or a recorded hard-stop failure, the matched-wall-clock track is valid or explicitly infeasible, forecast-step and motion-stratum tables are reproducible, and the results can be regenerated without opening any sealed test data.

## Decoder eligibility update

The first candidate roster hit a strict frame-count mismatch before formal scoring and is excluded. A decoder-only screen inspected 315 metadata candidates and selected 303 clips that satisfy the frozen 20-frame contract, with no model scores or policy decisions read. The new roster and screen evidence are under `roster-screen-v2`. The final assessment cache is opened only after this v2 freeze.
