# Independent development evaluation

Run the following commands from the repository root with NumPy installed. The replay
was checked with NumPy 2.3.5. No videos, checkpoints or GPU are needed for scoring.

```sh
python -I -B tools/freeze_policy.py
python -I -B tools/replay_independent.py
python -I -B tools/replay_independent.py --json
python -B -m unittest tests.test_replay_independent tests.test_policy_evaluation tests.test_freeze_policy
```

The first command reconstructs the [decision parameters](../public_policy/rules.json)
from training and selection logs. The next commands replay the independent development
scores from the released per-horizon errors. CSV gives one row per pair. JSON also
includes confidence intervals, results by action, subject and omission, three-seed
summaries, threshold sensitivity and hypothetical cost curves. The replay checks
the rule and data digests, clip order, update indices, grouping, metric ranges
and the shared input information across models and seeds. Recomputing pixels and
model predictions requires the original data and trained networks.

## Paired numerical log

`paired_errors.csv.gz` contains 20,364 rows. A row is one clean video prediction
at one input length. Each clip contributes two adjacent rows. Both models predict the
same ten future frames. The recorded input length is either 2 or 10.
There are 63 Moving MNIST clips from 63 independent components and 1,634 KTH clips
from four people. The same clips recur for two model families and three training seeds.
Clip ordinals and group codes are local to this log. There are no source names or images.

| Column | Definition |
|---|---|
| `case` | Zero-based row of the frozen rules array, giving the dataset, family and training seed |
| `clip` | Zero-based position within each dataset |
| `unit` | Local code for a component or a person |
| `action` | KTH uses 0 through 5 for boxing, handclapping, handwaving, jogging, running and walking. Moving MNIST uses −1 |
| `motion` | Mean absolute pixel difference between the two latest observations |
| `window`, `update` | Input length and training update selected separately for each window within 3,000 updates |
| `mse_1` … `mse_10` | Mean squared error per frame, intensity range [0,1] |
| `mae_1` … `mae_10` | Mean absolute error per frame |
| `ssim_1` … `ssim_10` | Grayscale SSIM with an 11 × 11 valid Gaussian window, σ = 1.5, population moments, L = 1 |

## Interpretation

Each video contributes the mean of its ten MSEs. Average videos within each unit and
give units equal weight. Let G be short-window MSE minus long-window MSE on this split.
Positive G favors ten frames. Normalized gain divides G by the short-window MSE.
Excess for a policy is its overall MSE minus the smaller of the two overall fixed
MSEs. The per-clip motion rule can beat both fixed policies. Each resample chooses
the better fixed reference anew. The intervals use 2,000 paired resamples of units
with `default_rng(731)` and linear 2.5 and 97.5 percentiles. With four people,
KTH intervals and leave-one-person-out results are exploratory. Training seeds
share evaluation units. The sample standard deviation over seeds describes
training variation and does not measure subject-level uncertainty.

The global shuffle policy uses the five-shuffle signal S and copy error C from
**selection**. It chooses the long predictor exactly when S exceeds 0.05 C.
Motion above the **training** median selects the long window per clip.
All choices were fixed before scoring targets. The primary loss has no cost penalty.
A threshold disagreement compares the selected window to whether G exceeds
0.05 C. Actual extra MSE can occur even without a threshold disagreement.
S and G here come from different splits. The within-split contrast D is reported
only in the [selection analysis](../public_probe_multiseed/README.md).

The 2%, 5% and 10% sensitivity rows change the threshold without penalizing MSE.
The separate cost curve uses each cost for both the shuffle threshold and a
penalty on every long choice. Its zero-cost row has threshold zero. These costs
are in MSE units and do not specify runtime, power or billing. The
[timing checks](../public_policy/README.md) used previously seen selection clips.
The evaluation covers independent development examples only. No benchmark test
scores are included.

## Reading this run

Under the 5% rule, KTH with SimVP-Lite selected two frames for all three seeds.
Using ten instead reduced independent development MSE by 8.49%, 9.02% and 15.14%
of the two-frame MSE for seeds 2024, 2025 and 2026. The arithmetic mean of those
percentages is 10.88%, with sample SD 3.70 percentage points. The other nine
comparisons selected ten frames. All 12 favored ten frames in overall MSE without
a penalty. The 2% rule also selected ten in every comparison. This setting thus
provides evidence of missed gains at a prespecified threshold. It cannot establish
that an adaptive selector is needed or that a shuffle rule always fails.

The 10% rule disagreed with the 10% gain comparison eight times, while six choices
incurred positive excess MSE. For example, a gain below 10% of C can still favor
the longer model on unpenalized MSE. The results refer to a fixed update budget,
independently selected checkpoints and a specific history intervention. For seed
2026 on Moving MNIST, ConvLSTM had lower MSE but lower SSIM at the longer window.
The 2024 KTH ConvLSTM had higher first-step MSE with ten frames.

## Numerical sensitivity of the paired intervals

```sh
python -I -B tools/check_policy_robustness.py --json
python -B -m unittest tests.test_policy_robustness
```

This check recomputes 60 paired contrasts from unit frequencies and reselects the
better fixed policy for every bootstrap draw. For KTH it also enumerates the 256
equally likely ordered draws of four subjects with replacement. This enumeration
was added after development scoring to check Monte Carlo variation. The primary
intervals retain the original 2,000 draws. The enumeration changes some endpoints
and leaves all KTH practical-band labels unchanged. It adds no participants.

For each draw, divide the gain or policy excess by that draw's short-window MSE.
The JSON labels compare the resulting interval with symmetric bands of width
0 through 20 percentage points on either side of zero. A lower bound strictly
above the band is positive. An upper bound strictly below it is negative. An
interval entirely within the closed band is inside. Other intervals are uncertain.
These bands use short-window MSE. The choice thresholds use selection copy MSE.
