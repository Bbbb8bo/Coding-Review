# G11 independent review

## Verdict

The G11 local protocol is acceptable for one bounded engineering and evaluation run. The hard gates are a disjoint selection/assessment cohort and a prospective common wall-clock screen. A new architecture is not required for this gate.

## Required checks before assessment

- 101 actions appear once in selection and once in assessment.
- Selection and assessment identities, source groups, and all historical roster identities are disjoint.
- The capacity-matched G9 checkpoint family is fixed. Each seed has the four bound checkpoints at steps 150 and 3000 for windows 2 and 10.
- Five policies produce one global action per seed. They are always-short, always-long, shuffle, same-stage checkpoint-150 clean pilot, and prefix-fill.
- The 20.0-second cap includes process setup, model loading, warm-up, cache access or decode, inference, perturbation, scoring, and export. The recorded checkpoint-150 training time is included in the clean-pilot cost and is labeled as recorded cost.
- Motion cutpoints are fixed from selection-only frame differences at the 33rd and 67th percentiles.

## Stop rules

Assessment is invalid if identities overlap, a threshold or stratum is tuned on assessment, a checkpoint hash differs, or a cap exceedance is treated as feasible. If adaptive policies reduce to fixed defaults, intervals contain zero, or strata are low power, stop adding screens and report a conditional negative result.

## Interpretation boundary

The new cohort is independent at the clip and source-group level while the fitted training cohort is reused. The run cannot be described as an independent retraining replication or as evidence on the official UCF101 split.
