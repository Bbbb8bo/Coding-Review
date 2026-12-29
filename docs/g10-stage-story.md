# G10 stage story

## Starting question

The previous review accepted the theoretical counterexample and the paired
KTH and Moving MNIST evidence, but questioned whether the UCF101 screening
policies provided practical value. The main concerns were a missing
threshold-only analysis, an unfair wall-clock comparison, conditional
intervals, and reuse of one selection and assessment roster.

## Decisions and implementation

We first reused the frozen G9 action-level assessment files and freeze
manifests. This avoided reopening data, retraining models, changing
checkpoints, or using the independent test set. The analysis fixed the
unpriced action-balanced assessment MSE and scanned thresholds 0%, 2%, 5%,
and 10% for both the shuffle signal and the clean-pilot signal. It also
computed paired action-bootstrap intervals for the signed ten-frame minus
two-frame contrast, with 20,000 resamples per interval.

The source script records input hashes, uses only the frozen CSV and JSON
files, and reports its limitations. The paper adds the resulting table and
separates component timing from end-to-end deployment timing.

## Results and negative findings

For the original pair, the shuffle policy selected long at 0%, selected
short for seed 2024 and long for seeds 2025 and 2026 at 2%, and selected
short for all seeds at 5% and 10%. The clean signal was positive for all
seeds and selected long at every scanned threshold. The capacity-matched
pair showed the same boundary, with shuffle selecting long at 0% and 2%
and short at 5% and 10%. The clean signal again selected long throughout.

The signed action-level contrasts were seed-dependent. The intervals are
conditional on the fitted checkpoints and the frozen action roster. They do
not quantify uncertainty from a new training cohort or a new selection
cohort. The clean-150 pilot remained infeasible under the registered
matched-wall-clock screen budget. Existing component timings exclude
decoding, loading, warm-up, and export.

## Interpretation

The threshold scan makes the policy sensitivity explicit while preserving a
single assessment objective. It does not demonstrate an adaptive-policy
advantage. The capacity follow-up remains a same-roster robustness check.
The evidence supports the narrower statement that shuffling can diagnose a
fixed model's order reliance but cannot, by itself, guarantee that a shorter
refit will transfer better under the stated budget.

## Remaining boundary and next step

G10 intentionally did not claim an independent-cohort result or invent
end-to-end timing. A further GPU experiment is justified only after a new
selection cohort can be frozen independently of an untouched assessment
cohort. It should compare the five-shuffle screen, a wall-clock-feasible
clean pilot, always-short, and always-long. If both adaptive rules again
collapse to fixed defaults or fail to improve policy regret, the negative
result should be frozen and all universal policy language removed.
