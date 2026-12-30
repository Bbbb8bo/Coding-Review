# G5 review-round2 run erratum

Date: 2026-12-29

The first implementation of the proposed untouched-roster experiment is excluded from all paper claims and statistical summaries.

1. The server script read the legacy `runs/g5-standard-formal-*` paths rather than the corrected archive in `<TEMP_DIR>/g5-correct-standard-runs`. The resulting checkpoint fingerprints therefore do not match the corrected formal training matrix.
2. The implementation used a 25-update clean pilot, while the frozen registered comparison uses the clean-150 pilot. The timing result is therefore not a result for the registered protocol.
3. The decoded KTH roster contains the same 3,568 windows from persons 02, 03, 05, 06, 07, 08, 09, 10, and 22 that were already used by the historical author-test cache documented in `g5-standard-assess-v4-erratum.md`. It is contaminated for an untouched-roster claim.
4. The first script computed an aggregate oracle quantity row by row. The preregistered aggregate oracle is defined at the independent evaluation-unit level and must be recomputed from a valid frozen roster.

The raw outputs are retained for provenance and debugging. They are labeled invalid/contaminated and will not be used in the manuscript, figures, tables, model selection, or later decisions. The replacement experiment uses a newly generated Moving MNIST source-instance roster with explicit exclusion of all historical source hashes, source pairs, and prior group identifiers, and uses the corrected standard forecaster archive.
