# G10 revision plan

## Evidence completed locally

The threshold scan and signed paired intervals use the frozen G8/G9 UCF101 evidence. No training, decoding, GPU inference, or assessment opening was performed.

## Main claim update

The manuscript should state that temporal shuffling is a diagnostic of a fixed predictor's order reliance. It is not sufficient evidence that a separately refitted short-context model will be better under a fixed update budget. The UCF101 capacity-matched follow-up is a robustness check on the same roster, not an independent-cohort validation.

## Required main-table additions

A single policy table should report, for each family (original and capacity-matched), signal, threshold (0%, 2%, 5%, 10%), signal/C, selected window by seed, unpriced action-balanced assessment MSE, fixed-window point regret, and policy cost. The G10 CSV files provide these rows.

## Required statistical correction

Replace any statement that seed 2026 oracle intervals overlap. Report signed long-minus-short contrast intervals. The current intervals are conditional on fixed fits and rosters and must not be described as independent-cohort confidence intervals.

## Cost wording

The existing component timings exclude decode, model loading, warm-up and export. The clean-150 screen remains infeasible under the registered matched wall-clock rule. The manuscript should present this as an unresolved end-to-end cost comparison and separate an existing-long-checkpoint warm-start scenario from selection from scratch.

## Experimental decision gate

One GPU experiment remains justified only if a genuinely independent selection cohort can be frozen before inspecting assessment labels. The minimal design compares five-shuffle, a wall-clock-feasible clean pilot, always-short, and always-long, then evaluates the frozen choice on an untouched assessment cohort. If the two adaptive rules again collapse to fixed defaults or fail to improve policy regret, freeze the negative result and remove general adaptive-selection claims instead of adding more architectures.
