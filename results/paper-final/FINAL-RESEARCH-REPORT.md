# Final research report

## Final research question
We tested whether a distribution-preserving temporal shuffle of a fitted long-context video predictor can replace a clean refit comparison when the decision is constrained by an update budget.

## Final iteration decision
The last review identified four practical weaknesses. The natural-video policy test had no disjoint selection and assessment cohorts, the earlier clean pilot exceeded its registered wall-clock budget, the UCF comparison used a fixed roster, and the main paper did not separate a favorable point estimate from statistical uncertainty. The final iteration addressed these items with a frozen UCF101 protocol.

## What was run
- Six capacity-matched gSTA checkpoints were reused, with 15,608,273 parameters for two frames and 15,632,961 for ten frames.
- Three training seeds were retained.
- A decoder-only eligibility scan examined five unused source groups for each of 101 actions. Eleven candidates failed frame-count or timestamp gates. They remain in the evidence logs.
- The final roster contains 101 selection clips and 101 disjoint assessment clips. Model scores were not used to choose the roster.
- Five policies were frozen before assessment. Always-short, always-long, shuffle, clean-pilot-same-stage, and prefix-fill.
- The selection cap was 20 seconds. All seeds passed with 5.90, 3.39, and 3.42 seconds.

## Results
Shuffle selected two frames for all three seeds. Clean pilot selected ten for seed 2024 and two for seeds 2025 and 2026. Prefix-fill selected two for seed 2024 and ten for the other two seeds.

Assessment mean MSE was 0.007237 for always-short, 0.007139 for always-long, 0.007237 for shuffle, 0.007293 for clean pilot, and 0.007083 for prefix-fill. Prefix-fill was lower than always-long by 5.57e-5, but the 95% action-bootstrap interval was [-1.83e-4, 0.82e-4]. The interval crosses zero. Shuffle was higher than always-long by 9.80e-5 with interval [-2.08e-4, 4.37e-4]. Clean pilot was higher by 1.54e-4 with interval [-0.39e-4, 3.66e-4].

## Final conclusion
The evidence supports a conditional diagnostic conclusion. Temporal shuffling describes reliance of a fitted predictor and can fail to identify the realized refit decision. The new independent selection-to-assessment test verifies that this failure is not an artifact of scoring the same clips, while it does not establish a universal adaptive policy advantage. Prefix-fill is a useful control with a favorable point estimate, yet the uncertainty is too large for a superiority claim.

## Consistency checks
The final bundle records archive, roster, checkpoint, cache, and freeze hashes. Every cache row was checked for archive CRC, image geometry, timestamp sequence, suffix alignment, and exact 20-frame identity. Selection was completed before assessment was opened. The assessment CSV contains 1,515 rows, corresponding to 3 seeds x 5 policies x 101 clips. The PDF was compiled from the included LaTeX source with Tectonic. No result was added from an unrecorded run.

## Limitations retained deliberately
The training cohort and fitted checkpoints were reused. Only one forecaster family, one update cap, and one natural-video archive were tested. The decoder repair accepts a header/effective-frame discrepancy of at most two only when native bytes and showinfo records agree, while timestamp and window checks remain strict. These limits are stated in the paper and should remain in any submission.
