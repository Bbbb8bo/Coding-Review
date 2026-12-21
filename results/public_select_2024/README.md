# Public prediction benchmarks, development selection only

Run these commands from the repository root with Python and NumPy. Local
replay was tested on Python 3.13.9 and NumPy 2.3.5. It uses the compressed
numerical logs directly and does not require a GPU or videos.

```sh
python -I -B tools/replay_public_select.py
python -I -B tools/replay_public_select.py --json
python -B -m unittest tests.test_replay_public_select tests.test_selection_replay tests.test_window_selection
```

## Scope and provenance

This release covers training seed 2024, eight independent fits and clean
checkpoint selection on a local, non-bouncing Moving MNIST variant and KTH.
The two input windows share the last two frames and the ten target frames.
Models start from paired initial parameters and share the ordered training
positions within a dataset. Each fit uses 3,000 AdamW updates with batches of
eight, mean BCE with logits and complete selection passes every 150 updates
including step zero. The 1,500-step analysis uses each fit's prefix. The
server used a single RTX 4090 D, Python 3.12.3, PyTorch 2.8.0+cu128, CUDA
12.8, cuDNN 91002 and NumPy 2.3.2, deterministic FP32 with TF32 disabled.
The manifest binds the case order, training source revision, source archive
digest and file digests. The package includes only numerical fields and local
integer indices. The original videos, sample identities and weights stay out
of the repository.

- `updates.csv.gz` contains 24,000 updates with loss, gradient norm, update
  seconds and elapsed seconds from the start of each case.
- `candidates.csv.gz` contains 168 checkpoints with the recorded score, full
  validation time and elapsed seconds when the checkpoint became available.
- `errors.csv.gz` contains 144,648 model rows plus 1,722 last-frame copy
  rows. Each row stores ten pixel-mean squared errors, one per forecast
  horizon, at float64 round-trip precision. Cases 1 to 8 use the raw GPU
  scores. Cases -1 and 0 are CPU copy predictions on exactly the same
  selection clips, computed at return review. Clip and unit indices are
  zero-based and local to each dataset. Unit identifiers follow the sorted
  original unit order. No sample content is included.

## Interpretation

For each clip, average the ten errors. Average clips within a source component
or person, then average units uniformly. Moving MNIST has 65 clips in 63
components. KTH has 1,657 windows from four people. The unit definition
affects the answer. For example, the long Moving MNIST SimVP-Lite fit selects
step 2,550 with component weighting and 1,950 if clips are weighted equally.

Select the lowest unrounded score up to the update limit, breaking ties
toward earlier steps. The time-matched comparison uses the earlier of the
two checkpoint completion times at that limit. A candidate is eligible only
after it is fully saved. The JSON report also includes both fixed endpoints,
the relative change from 300 updates earlier and deterioration from the best
candidate. An improvement strictly above 5% over the last 300 updates flags
a budget-limited fit. No additional updates are inferred.

Positive G means lower clean MSE with ten input frames, with G = E2 − E10.
Relative gain divides G by E2. The separate reference scale delta is 5% of
the selection-set copy MSE. The paired bootstrap resamples whole units 2,000
times (NumPy default generator, seed 731, same indices across comparisons
within each dataset). Percentiles condition on already selected weights.
KTH includes per-person and leave-one-person-out effects, keeping both
checkpoints fixed. These are descriptive diagnostics. The same examples
determined checkpoint selection. There is no independent evaluation,
test-set estimate or history-shuffling result here.
