# Matched-cost policy replay

This archive replays three frozen context-selection policies on the corrected
G5 standard assess output. It uses the per-sample short and long MSE already
stored in `correct-standard-output3/sample_metrics.csv`, then aggregates by
the independent unit (`person` for KTH and the recorded clip unit for Moving
MNIST). The policy rows are never recomputed from the target set.

## Policies

* `locked-5-shuffle` applies the frozen five-shuffle decision in
  `selection_signals.csv`.
* `clean-150` compares the frozen 150-update short and long select errors.
* `shuffle-abstain` uses the locked shuffle decision except when
  `abs(S/C - 0.05) <= 0.01`. In that case it falls back to `clean-150`.

The abstain trigger is a deterministic margin proxy because the corrected
standard archive does not contain independent per-permutation draws. It must
not be described as an empirical uncertainty interval. The fresh permutation
audit in the paper is for KTH ConvLSTM and cannot be silently transferred to
the standard SimVP-Lite rows.

## Cost accounting

`inference_seconds_lower_bound` is computed from the audited batch-8 timing
table. Five-shuffle uses five long-model inference passes. Clean-150 uses two
candidate passes. `fit_150_seconds` is intentionally blank because the supplied
timing archive has no matching 150-update training wall-clock for each dataset
and seed. Consequently `total_seconds` is complete only for policies that do
not invoke a fallback, and the manifest records this limitation. Supplying a
JSON map with `--fit-times DATASET/SEED=seconds` makes the total explicit.

The reported regret is point regret against the per-unit oracle minimum of the
two 3000-update clean predictors. Bootstrap intervals resample independent
units with seed 731 and 2,000 draws.

`matched-cost-summary.csv` reports the arithmetic mean of the six group-level
point estimates and interval endpoints. Those summary endpoints are a compact
descriptive aggregation, not a pooled confidence interval over datasets or
seeds.

This is an offline diagnostic and does not establish a fresh model or a new
test-set result. A subsequent GPU run is required if the paper claims an
empirical uncertainty-triggered refit with measured training time.
