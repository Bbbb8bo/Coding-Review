# Matched-cost policy replay with measured short-fit time

This is a retrospective replay on the corrected independent development assessment rows. It compares the locked five-shuffle rule, a deterministic margin-proxy fallback, and clean-150. Policy decisions and regret are unchanged from the frozen replay. No test roster is opened and no policy is tuned from these rows.

The six 150-update short fits were rerun on the frozen train/select bundle on a 4090D. `fit_150_seconds` is the measured checkpoint-ready time minus the measured selection-score time, recorded in `fit-times-150.json`. Inference lower bounds are imported from the archived v2 timing output. Therefore the cost columns are complete for this accounting, but the policy comparison remains retrospective and does not establish prospective policy superiority.

The fallback band is `abs(S/C - 0.05) <= 0.01`. It triggered in none of the six groups, so its choices equal locked five-shuffle. Summary intervals are arithmetic averages of six group endpoints, not pooled confidence intervals.
