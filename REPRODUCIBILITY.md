# What a fresh checkout can reproduce

## Numerical replay

From the root of a checkout, install the platform-appropriate pinned packages in
`requirements-replay.txt` into a new Python 3.13 environment. The numerical
path was checked on 64-bit Windows with CPython 3.13.9. Run the following
commands in that environment using previously unused output directories.

```sh
python -m pip install -r requirements-replay.txt
python -m pip check
python -I -B tools/replay_heldout.py --out runs/reproduction --plots
python -I -B tools/render_window_tables.py --replay runs/reproduction --out runs/tables
python -I -B tools/check_window_claims.py
python -I -B tools/check_selection_signal.py --replay runs/reproduction
python -B -m unittest tests.test_window_tables tests.test_selection_signal
```

The input is [per-frame numerical evidence](results/public_heldout/README.md).
No images, trained models or API calls are needed. The replay checks the inputs,
computes eight CSVs, and renders three plots in PDF, SVG and PNG. Font versions
and rendering backends can affect graphics bytes on other platforms.

| Paper asset | Code and data |
|---|---|
| Method overview and three-intervention comparison | [plot_window_design.py](tools/plot_window_design.py) with the regenerated primary data |
| Effects and choice errors by training seed | [plot_window_results.py](tools/plot_window_results.py) with the same primary data |
| Two main tables and four supplementary tables | [render_window_tables.py](tools/render_window_tables.py) uses the regenerated tables, [selection](results/public_probe_multiseed/README.md) and [development](results/public_independent/README.md) |
| Seven partitions of the observed SimVP-Lite scores | `runs/tables/cutoffs.json` contains the number classified short, number of incorrect choices and mean unpriced excess as a percentage of short risk |

The table tool checks the digests of its held-out inputs, reruns the selection
and independent development summaries and matches the checkpoint steps, copy
risk and frozen windows. Use LaTeX with `booktabs` and `graphicx`. The six
fragments in `runs/tables` are ordered as follows.

```tex
\input{runs/tables/heldout-diagnostic}
\input{runs/tables/heldout-policy}
\input{runs/tables/transfer}
\input{runs/tables/charges}
\input{runs/tables/metrics}
\input{runs/tables/actions}
```

The threshold ordering and its excess bound summarize the observed six fits.
They are retrospective. At a hypothetical charge the choice threshold varies
with the charge. In the main evaluation the fixed threshold is 5% of selection
copy MSE and the charged cost is zero. Secondary outcomes do not replace the
ten-step MSE. Deterministic copy and flow are each measured once per dataset.

The [fixed-fit selection check](tools/check_selection_signal.py) compares the
retrospective threshold partitions with an ordering using copy risk alone.
It also removes each KTH selection person from both the shuffle and copy
averages while leaving the chosen checkpoints intact. This is a sensitivity
analysis of the signal. It does not repeat checkpoint selection or change any
test decision. The independent development logs have clean predictions only.

## Independent checks on prior steps

Run any of these commands in the same environment to print the corresponding
numerical summary without launching training.

```sh
python -I -B tools/replay_synthetic.py
python -I -B tools/replay_public_select.py
python -I -B tools/replay_multiseed.py
python -I -B tools/freeze_policy.py
python -I -B tools/replay_independent.py
python -I -B tools/verify_training_matrix.py
```

The matrix covers 24 runs with 21 candidates each. The logs support checking
the retained steps and choices. Selection and development are distinct from
the held-out clips. A forecast identifier in a log cannot establish pixel
identity without access to the original frames.

## Boundaries of raw-input reproduction

Training used a separate environment with Python 3.12.3, PyTorch 2.8.0+cu128,
NumPy 2.3.2 and a single RTX 4090 D. Full-precision training used a cap of
3,000 updates, batch size eight and a clean validation check every 150 steps
including step zero. The replay environment has no training dependency.

The repository currently exposes individual components for the steps below.
A fresh checkout alone cannot regenerate the exact published training and
scoring inputs end to end.

* Moving MNIST uses a custom non-bouncing generator. The small generator
  example is a fixture. The study used 512 train and 128 development clips.
  Linked digit-image or trajectory sources form 498 training and 126 development
  components. Splitting the latter gave 65 selection and 63 assessment clips.
  Recreating the exact component partition and row order requires additional
  preparation. The 10,000 evaluation videos have unknown digit identities.
* KTH uses disjoint people for train, selection, assessment and evaluation
  (8, 4, 4 and 9). The window counts are 3,415, 1,657, 1,634 and 3,568.
  The upstream conversion from the action mirror, duplicate handling and
  exclusion of one out-of-range annotated segment need the original
  preparation procedure. Five action archives lack a verified original hash.
* [public_loader.py](temporal_review/public_loader.py) checks a fixed
  manifest for four train/selection arrays and their row indexes. It does
  not build them. The schedule and trainer need this input, the exact
  initialization and the run configuration. The raw bundle and checkpoint
  files are outside the numerical release.
* Regenerating per-frame errors also needs the history and target preparation,
  frozen identities, motion values, permutation assignments, weights and the
  complete scoring entry point. The release contains realized decisions and
  errors. It cannot recover every original input assignment from those errors.

Raw benchmark pixels, credentials, training checkpoints and personal records
are excluded from the numerical release.
