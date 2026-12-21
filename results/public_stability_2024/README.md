# Training budgets and checkpoint choices on the selection split

Use the same public development inputs, models and training seed as in
the [clean runs](../public_select_2024/README.md) and the
[first history probes](../public_probe_2024/README.md). This directory adds
the missing checkpoint measurements and reuses the earlier numerical
observations wherever a checkpoint is shared. There is no new training.

## Replay

Run from the repository root with Python and NumPy. The numerical replay
requires neither PyTorch nor access to videos. The checkpoint inference
tests additionally use PyTorch.

```sh
python -I -B tools/replay_budget_probe.py
python -I -B tools/replay_budget_probe.py --json
python -B -m unittest tests.test_paired_shift tests.test_budget_probe tests.test_checkpoint_probe
```

The default CSV lists each combination of dataset, architecture, budget
and selection rule. JSON includes unrounded effects, conditional intervals,
the differences from the 3,000-update reference, MAE, individual horizons,
reverse and fill controls, KTH per-person results and leave-one-person-out
results with checkpoints held fixed.

| Role | Eligible checkpoints | Selection |
| --- | --- | --- |
| best | Updates at or below the limit | Lowest unit-weighted selection MSE |
| latest | Updates at or below the limit | Last step |
| time_best | Completed within the shared time limit | Lowest unit-weighted selection MSE |
| time_latest | Completed within the shared time limit | Last available step |

For each training budget, take the earlier of the short and long runs'
completion times for the checkpoint at that budget. A checkpoint is eligible
under the time limit only after saving has completed. The lower budget is
the first 1,500 updates of the same 3,000-update training chain. Ties go
to the earlier step. The replay rebuilds all 168 clean scores and verifies
the eligible steps from recorded times before it reads the new errors.

## Additional raw records

The 32 rows of the summary describe 27 distinct pairs from 33 checkpoints.
Eight checkpoints already exist in the primary logs. `errors.csv.gz`
contains the other 25, with 105,562 rows and 25 numeric fields per row.

| Columns | Definition |
| --- | --- |
| case, step | Case index in the clean manifest and number of optimizer updates |
| clip, unit | Dataset-local zero-based positions, in the same order as the clean logs |
| condition | 0 short clean, 1 long clean, 2 to 6 shuffles, 7 reverse, 8 fill |
| mse1 to mse10 | Full-frame mean squared error for each prediction step |
| mae1 to mae10 | Full-frame mean absolute error for each prediction step |

Rows are ordered by case, step, clip and condition. Only condition 0 occurs
for each of the ten additional short checkpoints. The fifteen additional
long checkpoints each have conditions 1 through 8. The pixel changes and
shuffle identities are common to checkpoints of a given clip. Their count
columns already appear in the primary probe release. Numerical export
preserves float64 values. Clean CPU errors must agree with the training
archive to absolute tolerance 2e-6 for every clip and horizon.

A local status check interrupted processing after 15 additional checkpoints.
Completed arrays were verified against the archive before resuming.
The incomplete checkpoint was measured again from its first batch. This
did not change the selected checkpoints, perturbations or sample counts.
The two local driver digests and the public inference implementation are
identified separately in the manifest. Given the fitted model and original
batch, `temporal_review.checkpoint_probe.checkpoint_errors` returns one
short or eight long conditions. Its reference argument takes the motion,
permutation and changed-pixel arrays for the matching primary batch.
The release contains numerical logs only. Repeating model inference
also requires the original inputs and fitted weights.

## What the comparisons mean

Keep the two most recent frames and the ten prediction targets unchanged.
First average the five shuffles for each clip, then aggregate clips within a
source component or person and give units equal weight. S is shuffled minus
clean long MSE. G is short minus clean long MSE. D is shuffled minus short
MSE. Relative effects divide by the clean short MSE, with the denominator
recomputed in each bootstrap sample. The decision threshold is separately
defined as 5% of last-frame copy MSE. Use ten frames when S strictly exceeds
that threshold. The mismatch column compares that decision with the same
threshold applied to G on the selection split.

Shift means candidate D minus reference D for the same units. The default
reference is the best score within 3,000 updates, separately for each model
and dataset. The resampling scheme pairs entire units, using the same 2,000
index draws with NumPy seed 731 for both sides of each contrast. Interval
endpoints use the 2.5% and 97.5% empirical quantiles with linear interpolation.
D_band compares the D interval to the symmetric 5% copy band.

The comparisons share training trajectories and selection data. Counts of
roles or checkpoint pairs describe sensitivity to the analysis settings.
They cannot serve as independent replications. Intervals condition on the
selected models. In particular, four KTH participants support exploratory
diagnostics only. Performance on independent evaluation data remains open.
