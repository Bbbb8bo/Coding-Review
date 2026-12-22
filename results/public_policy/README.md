# Reconstruct selection decisions before scoring

```sh
python -I -B tools/freeze_policy.py
python -B -m unittest tests.test_policy_evaluation tests.test_freeze_policy
```

The first command uses NumPy and the [three-seed selection logs](../public_probe_multiseed/README.md).
It prints the full-precision rules in `rules.json`. This file contains 12 pairs of update
indices and input-only decision parameters derived from the training and selection splits.
It contains no independent evaluation scores.

Each predictor uses the same last two frames. The long model sees eight more preceding
frames. `motion_threshold` is computed from the training rows. Motion is the mean
absolute pixel change from frame 8 to 9, with indexing starting at zero. The motion
policy chooses 10 frames when that signal exceeds the threshold. `select_S` is the
average increase in long-model MSE after shuffling its first eight inputs. `select_C`
is MSE for repeating the last frame. The shuffle rule selects 10 frames if
`select_S > 0.05 * select_C`. Both rules choose 2 at a tie. The two remaining
policies always choose 2 or always choose 10.

Use `Rule.from_record` and `assign` in `temporal_review.policy_evaluation` before
loading target values. Record the ordered assignment digest. The caller is responsible
for binding the exact split, the two checkpoints and each clip in its original order.
Pass the assignment and its previously recorded digest to `score` with matched clean
errors of shape [clips, 2, 10] in short, long order. Use contiguous zero-based
unit numbers. Motion changes the choice for each clip. The shuffle rule is global to
a dataset, model and seed. Decisions and selection thresholds remain fixed in
bootstrap draws and when removing a subject.

The primary risk is unit-weighted MSE at zero added cost for a rule chosen with a 5%
threshold. Each bootstrap draw recomputes the better of the two global constant policies
for the excess loss comparator. The separate cost curve ties the threshold to a
hypothetical charge per long prediction, including a zero-threshold first point.
It charges all long actions equally. The two zero-cost comparisons can select different
windows. MAE and SSIM are supplementary. Frame SSIM uses float64 population moments,
an 11 by 11 Gaussian with sigma 1.5, valid support and dynamic range one.

## CPU checks on previously seen selection clips

`timing.csv` records single-item and batch-of-eight clean model calls for the 24
selected checkpoints. Each uses the first one or eight known selection clips,
two warm-up calls and seven timed calls with four CPU threads, PyTorch 2.6.0+cu124,
float32 inference, gradients disabled and model parameters in channels-last layout.
The timer excludes loading, data transfer, policy assignment and metric computation.
These values are local checks without GPU memory or deployment measurements.
`training-clock.csv` reports the original time until the selected GPU checkpoint was
available, including training, scoring and writing. The original full chains continue
to 3,000 steps. Their cumulative clocks are in the clean selection logs.

`clean-smoke.csv` checks the first batch and final partial batch per checkpoint.
The MSE column is the largest per-clip, per-horizon absolute difference from the
original GPU error arrays. The SSIM difference compares the first predicted frame
of the first clip in each batch with an independent centered-moment implementation.
All inputs in these three CSV files are from the development selection experiment.
