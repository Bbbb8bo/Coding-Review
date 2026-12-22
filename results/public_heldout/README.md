# Reproduce the held-out window comparisons

The experiment compares the MSE increase caused by permuting older frames with the gain from training separate short- and long-history predictors at the same update cap. The two quantities share a forecast origin and the same ten future targets. Evaluation uses the selected checkpoints without changing the choices on the test sets.

## Run from a checkout

The tested setup used 64-bit Windows, CPython 3.13.9, NumPy 2.3.5 and Matplotlib 3.10.7. Use a fresh virtual environment. All commands below start at the repository root. Choose a new output directory for each replay.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-replay.txt
& $py -m pip check
& $py -B -m unittest tests.test_heldout_io tests.test_heldout_summary tests.test_forecast_receipts tests.test_kth_profiles tests.test_paired_policy_replay tests.test_probe_statistics tests.test_probe_effects
& $py -I -B tools/replay_heldout.py --out runs/reproduction --plots
```

On Linux or macOS use `.venv/bin/python` in place of the Windows executable. Only Windows was tested. The replay runs on CPU with no model or video dependencies. After installation it needs no network. It writes eight tables, three plots in three formats, and a checksum inventory. Omitting `--plots` runs the numerical part alone. Different platforms and font stacks can change rendered bytes. When checking another implementation, compare unrounded primary MSE values to absolute tolerance 1e-12 and percentage columns to 1e-10 percentage points.

## What the logs contain

The structured exports re-encode the original per-frame numeric errors. Neural errors came from the first held-out GPU export, and copy and flow errors came from eight original CPU JSONL partitions. For each dataset there is one compressed unit map, one control log and six model logs (two families times three training seeds). All 22,794,240 values round-tripped to the original binary64 representations. The manifest fixes the inputs and column order. No table or plot is used as a numerical input. This release excludes source videos, image caches, per-frame predictions, model parameters and private run metadata.

- `*-units.csv.gz` has one zero-based row per window. For Moving MNIST each row is its own unit and action is −1. For KTH use the nine ordinal units, with action indices for boxing, handclapping, handwaving, jogging, running and walking in that order. Group codes support the paired analysis. They can be linked by order to the public benchmark and do not guarantee anonymity. The motion flag is the fixed choice based on whether the mean absolute difference of the final two frames exceeded the training median.
- Each error file is ordered by row then by zero-based channel. Every record contains MSE, MAE and SSIM for each horizon from 1 to 10. The reference channels are last-frame copying and two-frame Horn–Schunck flow, scored once per sample. Model channels are short, long, five permutation repeats from the frozen plan, reverse and fill. The five permutations are distinct and exclude the identity. Each changes only the first eight frames. Fill repeats the ninth frame (one-based indexing).
- The file [frozen rules](../public_policy/rules.json) is the same selection artifact used in the development replay. Ten frames are chosen when the selection shuffle signal strictly exceeds 5% of the selection copy MSE. Equality selects two frames. Test scores never choose weights, windows or cutoffs.

## How the tables are calculated

Average the five shuffled losses first. Compute the ten-step mean per window, then the mean within the unit, and finally weight the units equally. Moving MNIST contains 10,000 videos from the author test file and KTH contains 3,568 windows from nine people. Our training/selection generator differs from the author Moving MNIST test distribution. These results describe this budget and protocol.

- `primary.csv` has 12 comparisons. E2 and E10 are clean risks. Ep is the shuffled risk. S = Ep − E10, G = E2 − E10 and D = S − G. Columns containing pct are already multiplied by 100. The excess of each policy subtracts the lower of the two population-level fixed-window risks. A sample-adaptive policy may have negative excess.
- `effects.csv` gives per-seed paired percentile intervals. Resample the original units, keeping all paired channels together, with NumPy default_rng(731) and 2,000 replicates. In each replicate recompute the fixed comparator and the short-window denominator. Selection quantities and policy choices are held fixed. Intervals condition on a trained seed.
- `seeds.csv` summarizes the three seed-level estimates with the arithmetic mean and sample standard deviation. Entries named over_E2 or over_C are ratios. `KTH.csv` contains one-person, leave-one-person-out and per-action diagnostics.
- `metrics.csv` reports all three metrics over the ten steps and separately at 1, 5 and 10. `sensitivity.csv` changes the threshold to 2%, 5% and 10% at zero scoring cost. `costs.csv` varies the threshold and the long-window penalty together from 0 to 10% of selection copy MSE. The zero-cost row therefore has a different selection threshold from the primary analysis. `practical.csv` reports intervals against each prespecified symmetric band.
- `figures/` contains the evaluation design, the two-dataset comparison and the intervention ablation. The diagram uses illustrative input indices. The two data plots read `primary.csv`.

This replay checks aggregation of already-scored errors. Recreating the original training, decoding the source videos, or recomputing pixel metrics would require separate inputs. The scripts do not perform those operations.
