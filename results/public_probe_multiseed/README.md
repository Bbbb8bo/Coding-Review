# Replicating the three-seed selection analysis

Run the following from the repository root with Python 3.12 or 3.13 and NumPy. The original analysis used Python 3.13.9 and NumPy 2.3.5. No weights, frames, trained model or network connection are required for the statistical replay.

```sh
python -I -B tools/replay_multiseed.py > primary.csv
python -I -B tools/replay_multiseed.py --json > primary.json
python -I -B tools/replay_multiseed.py --all-roles > all_roles.csv
python -I -B tools/replay_multiseed.py --all-roles --json > all_roles.json
python -B -m unittest tests.test_multiseed tests.test_replay_multiseed
```

## Experimental question

Does the increase in prediction error from shuffling older inputs of a long-context predictor estimate the gain from training with ten frames instead of two? All models predict the same next ten grayscale frames. The first eight of the ten inputs are permuted. The last two inputs and all targets stay in order. Five different nonidentity permutations are shared across models and training seeds for each video. The perturbation seed stays at 2024. Reverse and fill are separate diagnostic interventions.

Training seed 2024 informed both predictions. They concern SimVP-Lite at the best per-window checkpoint within 3,000 updates. We expected D to be positive on Moving MNIST and negative on KTH. Separately, we expected S to be at most 5% of C and G to exceed 5% of C on KTH. Both predictions are checked for each additional training seed. ConvLSTM is reported for comparison. All three training seeds use identical selection videos. The results are conditional on these videos and the selected checkpoints. An independent evaluation of the policies is pending.

## Data and order

- The [2024 probe](../public_probe_2024/README.md) and [budget comparison](../public_stability_2024/README.md) supply the anchor. The [2024](../public_select_2024/README.md), [2025](../public_select_2025/README.md) and [2026](../public_select_2026/README.md) clean logs supply all candidate errors, clocks and copy baselines. The replay reselects the checkpoints and checks the source digests. Seed 2025 lacks the terminal export receipt. Its archive digest was computed locally. Seed 2026 had an exit-time temporary-directory cleanup warning after saving the training outputs.
- `context.json` binds the shared numeric tables. Dataset codes 0 and 1 mean Moving MNIST and KTH. All row, unit, case and action numbers refer to these logs. No subject names, source paths, videos or model states are stored here.
- `training_motion.csv.gz` contains dataset, row position and mean absolute difference between zero-based training frames 8 and 9. The two medians are computed from 512 and 3,415 training windows. The motion policy uses the long predictor if the corresponding input signal exceeds the training median.
- `selection.csv.gz` has 65 and 1,657 rows. Each row contains the dataset, clip position, unit index, action (−1 for Moving MNIST, otherwise an index into the action list), input motion, five groups of eight zero-based prefix indices and seven counts of changed pixels for shuffle 1 through 5, reverse and fill. A count of zero retains the row. The sampler in `temporal_review.history_probe.plans` uses the original sample identity. These numeric logs provide the sampled orders directly.
- Each `primary_SEED.csv.gz` holds 30,996 rows keyed by case, update step, clip, unit and condition. The case number comes from the clean log of that seed. Conditions 0 and 1 are clean short and long, 2 through 6 are five shuffles, 7 is reverse and 8 fills old inputs with frame 8. Each row has ten full-frame MSE and ten MAE values in forecast order. A short checkpoint has only condition 0. A long checkpoint has conditions 1 through 8. The adjacent JSON lists ordered checkpoint keys and digests. Files use lossless round-tripping of float64 errors.
- The CPU forward pass used float32 evaluation mode, gradients off, batches of eight including the final partial batch, channels-last model parameters and float64 differences and reductions. For a bound local checkpoint, use `temporal_review.checkpoint_probe.checkpoint_errors(..., train_seed=seed)` with the original ordered frames and matching batch references. Each clean MSE must agree with the corresponding original GPU value to within 0.000002 for every video and step.

## Budget and checkpoint controls

The 1,500 and 3,000 update caps refer to the same training chain. At each cap,
`best` minimizes unrounded unit-weighted clean MSE for each window and
`latest` uses the endpoint. For `time_best` and `time_latest`, first take
the earlier of the two checkpoint availability times at that cap. Use the
best or last eligible checkpoint within that common time. Earlier candidates
break score ties. The primary condition is `3000,best`. Other rows retain
their original roles even if they point to the same weights.

The two `secondary_SEED.csv.gz` files have the same schema as the primary
files. They add 23 checkpoints and 114,529 rows for seed 2025 and 28
checkpoints and 122,587 rows for seed 2026. A reused checkpoint consumes
exactly the same error array. Across seeds 2024, 2025 and 2026, respectively,
the 32 roles per seed use 27, 23 and 29 distinct pairs. The paired changes
in the JSON use the primary condition for the same dataset, model and seed
as the reference. Compare times within a training seed.

On KTH, the signed SimVP-Lite discrepancy reverses for the two time-matched
3,000-update roles of seed 2025. Changing the intervention to prefix filling
also reverses the primary sign for this model on KTH in all three seeds.
These counterexamples limit claims about other budgets and interventions.

## Estimands and limits

E2 and E10 are the short and long clean MSE. Ep is the average of the five shuffled long-input errors. S = Ep − E10 measures sensitivity, G = E2 − E10 measures retraining gain, and D = Ep − E2 measures their gap. Positive D means that the shuffle effect exceeds the retraining gain. C denotes selection MSE for copying the last frame. Each contrast is averaged over horizons, clips within independent units, then equally over units. Moving MNIST has 63 connected components. KTH has four people. The JSON includes KTH per-person, leave-one-out and action summaries. Intervals for four people are descriptive.

Every comparison reuses 2,000 paired unit draws from NumPy default_rng(731) for that dataset. The 2.5th and 97.5th percentiles are conditional on the trained models and checkpoint choices. Ratios to E2 use the resampled denominator. The absolute decision threshold uses the original C. The reported mean and sample standard deviation summarize the three training seeds equally. They do not increase the number of observed people or components.

The shuffle policy chooses long if S strictly exceeds 0.05 times C. G is used only for retrospective comparison. Other thresholds of 2% and 10% are sensitivity checks. Each policy is scored with the clean predictor it chooses. Excess loss is policy MSE minus the smaller of the two aggregate fixed-policy MSEs. Motion can outperform both constants. Intervals hold the selected rule fixed and recompute the fixed comparator in each paired draw. The optional cost curve charges the same hypothetical long-window penalty to all policies and varies the threshold with that cost. It does not measure hardware savings. All policy scores here reuse selection data.

## Post hoc KTH checkpoint and decision sensitivity

Run `python -I -B tools/replay_kth_split.py` for 24 rows. Run
`python -B -m unittest tests.test_kth_split tests.test_selection_cost` for the checks.
This uses only the existing selection logs. For each family, training seed and
held-out selection person it reselects both checkpoints on the other three
people, weighting people equally. Ties go to the earlier checkpoint. Use each
signal's own copy denominator. Strictly above 5% selects ten frames.

The `three` columns recompute the decisions on the same three people.
The `fourth` columns instead use the omitted person alone with those
same reselected checkpoints. Clean gains come from the GPU candidate
logs. Shuffle damage uses the corresponding CPU probe and CPU clean
repeat. The script rejects a changed long checkpoint, missing source
matches or a change of the shuffle choice when substituting the
corresponding GPU clean risk. The folds reuse four people. They cannot
estimate test errors for reselected weights or variation over new training
cohorts.

## Post hoc matched prefix comparison

Run `python -I -B tools/replay_matched_prefix.py` from the repository root
in the replay environment. The script writes 60 rows to standard output.
For short and long separately it uses the clean selection minimum up to
each of 150, 300, 750, 1500 and 3000 updates. Choose ten frames if the
difference exceeds 5% of the selection copy risk. Ties select two.
All decisions are computed before loading held-out numerical losses.

The prefix comparison requires the archived long training curve. The
held-out columns use the two original full-budget choices of checkpoint.
They measure a retrospective screen for which fit to deliver. They give
no held-out estimate for delivering an early checkpoint. Each full pair
appears at five budgets. The results are descriptive and use no scoring
surcharge. Use `python -B -m unittest tests.test_matched_prefix` for
the tie, cutoff and score checks.
