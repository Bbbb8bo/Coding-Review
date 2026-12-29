# G11 revision plan

## Immediate source-only edits completed

1. Keep one Section 6 threshold-scan table and remove the repeated block.
2. Match signed long-minus-short interval endpoints to `g10-signed-contrast-ci.csv`.
3. Use a single checkpoint vocabulary. Full clean means the final 3,000-update fits. `clean_150` means the 150-update selection pilot. Final checkpoint means the frozen 3,000-update fit used in assessment.
4. Separate fixed-window point regret from per-clip oracle regret.
5. Add the headline policy table to make the frozen KTH, Moving MNIST, and UCF101 outcomes traceable in one place.

## Evidence boundary

These edits use frozen G10 CSV/JSON and add no training, decoding, cohort, or GPU result. The PDF therefore keeps conditional claims and explicitly states that UCF101 remains a same-roster follow-up.

## Next experiment gate

A later stage must freeze an independent selection/assessment boundary and compare locked shuffle, same-stage short clean, prefix/reversal, always-short, and always-long under one prospective wall-clock cap. Existing-checkpoint and from-scratch costs must be reported separately. Motion or foreground strata should be predeclared before opening assessment data.
