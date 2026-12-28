# Early history interventions on the selection split

To reproduce the statistics on CPU, use Python with NumPy from the repository
root. The first command reads local numerical logs only. Tests of the input
transformations also use PyTorch.

```sh
python -I -B tools/replay_public_probe.py
python -I -B tools/probe_sensitivity.py
python -B -m unittest tests.test_replay_public_probe tests.test_probe_effects tests.test_probe_statistics tests.test_history_probe tests.test_public_batch tests.test_probe_sensitivity
```

## What the logs contain

Training seed 2024, two model families, and the local Moving MNIST variant
and KTH follow the [clean development runs](../public_select_2024/README.md).
For each of eight fits, the lowest unit-weighted MSE on the 0 to 3,000
update grid selects the checkpoint. Ties favor the earlier step. Replay
rebuilds all 168 scores from the clean logs, verifies the selected steps,
and takes the last-frame copy reference from those same logs.

The paired probes used PyTorch 2.6.0+cu124 on CPU, float32 models in
evaluation mode, batches of up to eight clips and float64 error reduction.
The manifest records the model source revision, numeric file digests,
training archive digest and selected steps. The selection and probe logs
use the same clip and unit indices within each dataset. The two clean CPU
errors per clip are checked against the GPU logs at every forecast step
with absolute tolerance 2e-6. All contrasts use the CPU errors.

`probe.csv.gz` has 30,996 rows. Each row has 26 numeric fields.

| Fields | Meaning |
| --- | --- |
| short_case, long_case | Paired case numbers from the clean run manifest |
| clip, unit | Zero-based clip position and independent unit within a dataset |
| condition | 0 clean short, 1 clean long, 2 through 6 shuffled, 7 reversed, 8 filled |
| changed | Pixel positions changed in the prefix relative to the original, zero by convention for clean inputs |
| mse1 through mse10 | Mean squared error over all pixels at each forecast step |
| mae1 through mae10 | Mean absolute error at the same steps |

The short model sees frames 8 and 9. The long model sees frames 0 through 9.
Only frames 0 through 7 may change. The five different nonidentity shuffles
for a clip are shared across architectures. Reversal flips the prefix.
Fill copies frame 8 into all eight prefix positions. Targets are frames 10
through 19. All indices start at zero. Unchanged inputs remain eligible.
The two auxiliary interventions have no role in window choice.

## How to read the output

Average the five shuffled losses within each clip. Average over forecast
steps and clips within a unit, then give units equal weight. Moving MNIST
has 65 clips in 63 source components. KTH has 1,657 windows from four
people. Each dataset and model family has a separate result.

* S = Ep − E10 measures damage from changing the long model's early inputs.
* G = E2 − E10 measures the advantage of the separately trained long model.
* D = Ep − E2 measures their difference. Relative effects divide by E2.

The primary rule chooses ten frames if S for shuffling strictly exceeds
5% of the unit-weighted copy MSE, otherwise two. The 2% and 10% thresholds
are sensitivity checks. The interval labels compare the paired 95%
percentile interval to the symmetric band around zero. Window choice uses
the point estimate. Unit bootstrap draws use NumPy's default generator
with seed 731, 2,000 paired draws and a fixed set of checkpoints. KTH
also includes results per person and after omitting each person in turn.

The sensitivity script reports two separate arrays. For each contrast the
relative band at index p uses the bootstrap interval of the ratio to E2
and a tolerance of plus or minus p percent, from 0 through 20. Missing
ratios stay null. The choice at cost index p uses S strictly above p
percent of copy MSE, from 0 through 10. These are hypothetical costs.
The arrays say nothing about realized savings or independent decision loss.

The same clips selected the checkpoints and informed these choices.
Intervals describe variation among the observed units conditional on that
selection. With one training seed and only four KTH participants, these
results cannot establish policy performance on independent clips.
The logs reproduce the statistics without redistributing video, sample
identifiers or weights. Recreating predictions requires the original
inputs and fitted weights.
## Fixed five-slot choice audit

`tools/analyze_g5_five_shuffle_stability.py` recomputes the locked 5% choice
for each of the five recorded shuffle slots. The output
`five_shuffle_choice_stability.csv` is a deterministic audit of existing
records for seeds 2024, 2025 and 2026. It does not draw fresh permutations
and does not replace a fresh-permutation stability experiment.
