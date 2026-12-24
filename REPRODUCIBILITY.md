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

## Independent rerun from public inputs

The second route recomputes the **main public comparison**. The commands read
local files and make no network requests. Keep the inputs and every output
outside version control. The new run has its own checkpoints, errors, rules
and manifest. Use the numerical replay above to verify the published paper.
The optional rerun does not replace any of its logs.

### Supply the data

* Save [MNIST train images](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz)
  and [train labels](https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz)
  without decompressing them in `inputs/mnist/`. Keep the original filenames.
  The generator checks the IDX payloads and compressed digests.
* Save the [KTH mirror](https://www.kaggle.com/datasets/vafaeii/kth-action-recognition-dataset)
  v313 as `inputs/kth.zip` (1,152,840,239 bytes, SHA-256
  `9d4d2a63428a85ab4fc4e9a6e01ff6b139d255a5ac3408e0f7a974ef21f76290`).
  Use the unchanged archive containing 599 AVI files under six action folders
  and `00sequences.txt`. The [KTH source](https://www.csc.kth.se/cvap/actions/)
  gives the research terms and attribution to Schuldt, Laptev and Caputo.
  The 64 development boxing files from the original action archive matched
  the mirror byte for byte. Use only one copy. Other actions lack independently
  verified official digests. The [source index](configs/public-v2/kth-sources.json)
  gives AVI SHA-256, decoded length and kept window count by key.
* For scoring, save the [author's Moving MNIST test file](https://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy)
  as `inputs/mnist_test_seq.npy` (819,200,096 bytes, SHA-256
  `c2a3e8d3939c001ab77bf543f130157424efa486bb4d0974d2cebb773b13f8b3`).
  The layout is time-major uint8. Digit-source identities are unknown.
  The training generator is local, non-bouncing and subject to source exclusions.
  It does not reproduce the author's training or evaluation distribution.

### Fit and select

The reference server used Python 3.12.3, Linux, PyTorch 2.8.0+cu128,
NumPy 2.3.2 and one RTX 4090 D. The development decoder used the pinned
imageio-ffmpeg wheel. Decoder and device differences can affect output.
Use a new environment. The following commands assume a POSIX shell.
For CPU experiments use the CPU torch wheel and replace each device argument
with `cpu`. Native GPU training can take over an hour for all three seeds.
Leave ample space for working files, including over 4 GiB of temporary
held-out arrays, 1.73 GiB of development arrays and all 504 checkpoints.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-public.txt
python -m pip check
python -B -m unittest tests.test_public_components tests.test_public_reproduction tests.test_reproduce_public
python -I -B tools/reproduce_public.py prepare --raw inputs --out runs/bundle
for seed in 2024 2025 2026
do
  python -I -B tools/reproduce_public.py train --bundle runs/bundle --seed "$seed" --device cuda:0 --out "runs/fits/$seed" || exit 1
done
```

The preparation stage checks the ZIP bytes but decodes only training and
development members. It omits the missing person13 handclapping d3 recording
and skips the entire 246–370 annotation of person01 boxing d4, which has only
305 frames. It keeps non-overlapping complete 20-frame windows inside each
annotation. Subjects 11–18 train, 20/23/24/25 select, 01/04/19/21 are reserved,
and 02/03/05/06/07/08/09/10/22 evaluate. The corresponding window counts are
3,415 / 1,657 / 1,634 / 3,568.

For Moving MNIST, 512 training and 128 development samples give 498 and 126
components by shared digit image or individual path. The development components
split into 65 selection and 63 reserved clips. Reserved clips in both datasets
are counted and excluded from the training bundle. The original split digest
is a protocol identifier. All four train/selection arrays and row indexes must
independently reproduce the locked bundle digest
`677be137c0f5625fc317776feceafc3258e08ce8f2032d04a9057e5ddd20f673`.
A mismatch stops the run before fitting. Keep failed directories for inspection
and use a new destination for a subsequent run.

Each seed runs eight independent fits from the [public configurations](configs/public-v2).
The original config hash identifies the historical fit. Each portable JSON
also has its own pinned digest. The paired windows share the initial parameter
digest and sample order. Some torch builds round the uniform ConvLSTM
initialization twice. The entry point can reconstruct the single-round values
from the same CPU random stream, subject to the original digest check. All
initial-state comparisons happen before optimization. Batch size is eight.
The 21 candidates are step 0 and every 150 updates through 3,000. Minimum
unit-weighted clean selection MSE wins, with earlier step breaking ties.
Each seed stores raw training journals, per-clip errors, checkpoints, and
CPU selection probes in short, long, five shuffle, reverse, fill, copy order.

### Score once and summarize

```sh
python -I -B tools/reproduce_public.py score --raw inputs --bundle runs/bundle --fits runs/fits --device cuda:0 --out runs/fresh-logs > runs/fresh-digest.txt
python -I -B tools/reproduce_public.py summarize --logs runs/fresh-logs --digest "$(cat runs/fresh-digest.txt)" --out runs/fresh-tables
```

Keep the digest printed by `score` separately from the run. Use a fresh
receipt filename for every invocation. The summary command checks it against
the manifest, which binds the decision lock and the fitted-state comparison.
Inspect `fit-comparison.json` for agreement of each chosen step and model
state with the original 24. Even when a seed diverges, its new measurements
remain a separate replication. Check `rules.json`, `lock.json` and the two
action records before interpreting a discrepancy. The score stage derives
motion and five prefix permutations solely from histories and identities.
It writes all choices for both datasets before reading any cached target
for scoring. Copy and two-frame Horn–Schunck flow run on the CPU. Forecast
metrics retain all ten horizons. The new logs use the same CSV column order
and paired reductions as the numerical archive. The action files contain
dataset identifiers and should stay local.

The checked development evidence includes source partition and order agreement,
all 24 initial states, and small CPU fixtures through checkpoint loading,
paired decisions, prediction, per-frame transport and unit aggregation. A full
fresh decode, refit and evaluation with these new commands has not been run.
The historical assessment split, synthetic experiments and timing study remain
separate numerical replays. No bitwise agreement across hardware is assumed.

### Retrospective cost and direct-selection checks

```sh
python -I -B tools/compare_selection_cost.py --out runs/direct
python -I -B tools/replay_fixture_timing.py
```

Run these with the numerical environment. In `selection.csv`, compare the
shuffle signal and clean gain to the same 5% of selection copy MSE. Also
report the strict zero threshold for direct selection. All test regrets
are unpriced percentages of test short risk. A short probe with a reduced
cap is only a decision aid. If it selects short, the evaluated model is
still the original full-budget fit. Ready times include optimization and
candidate evaluation up to the cap. The long fit is common. These times
do not include measuring the shuffle diagnostic. Timings on artificial
inputs are reported separately.
`kth_clean_reselection.csv` omits one selection person at a time, reselects
**both** checkpoints on the other three and recomputes the clean decision.
It contains no new shuffle evaluations or held-out predictions.

## Additional Moving MNIST source and speed checks

The following checks are separate from the original held-out results. They
use the numerical replay environment above. Run from the checkout root.

```bash
python -B -m unittest tests.test_speed_geometry tests.test_speed_pairs tests.test_speed_fixture tests.test_speed_summary
python -I -B tools/check_speed_pairs.py --report artificial.json
```

The default command renders two procedural shapes and runs the copy and optical
flow controls. For the statistics it uses **hand-set errors** for 1,503 fake
clips, including shared clips, two model labels and three seed labels. It checks
the 20,000 reweightings of each roster against a second calculation by counts.
These numbers test the code. They cannot measure trained model performance.

### Recreate the identity tables

The identity-only command needs the original 640-row local generator manifest
and a four-column CSV. If these already exist, skip the next two commands.
For a fresh reconstruction supply **only** the two MNIST training files under
`inputs/mnist/` as described above. The following optional reconstruction
reads those training images, renders the original local sample and writes to
new paths. It never needs the author's test file or any model weights.

```bash
python -B -m temporal_review.moving_mnist generate --config configs/pilot.toml --raw-root inputs --output history --train-samples 512 --dev-samples 128
python -B - <<'PY'
import csv
from hashlib import sha256
from temporal_review.moving_mnist import source_split_for_digest, validate_raw_mnist

images, labels, _ = validate_raw_mnist("inputs")
with open("sources.csv", "x", encoding="ascii", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(("index", "digest", "label", "split"))
    for i in range(images.count):
        h = sha256(images.image(i)).hexdigest()
        writer.writerow((i, h, labels.label(i), source_split_for_digest(h)))
PY
```

Run the metadata-only pass with a new output directory.

```bash
python -I -B tools/check_speed_pairs.py --identities sources.csv history/data/derived/split.jsonl identities
```

The code checks the identities of 512 training and 128 development examples.
It draws from the full original development pool, then rejects reuses of a
source image or a single rounded digit path. The original-speed roster A
contains the first 512 admissible groups. Roster P includes the 33 eligible
groups shared with A and another 479 eligible pairs. Both digits in a pair
keep their first position and double their quarter-pixel velocities. A path
that leaves the canvas invalidates the pair. The expected SHA-256 for
`assignments.jsonl` is
`ccc82794d5908a8d1ac1fff3ad0deb926535d25cfefc22e673f926633aee9f4c`.
These checks cover identities and motion only. Pixel collisions still require
a separate check before scoring. No new real forecasts are produced.

The speed contrast compares the two arms **within P**. Eligibility favors
slower motion. A and P share some examples, so do not pool them as independent
replications. For frames numbered from zero, double-speed frame j equals
original frame 2j for j from 0 to 9. Forecasters must be stateless across
arms and receive separate history buffers. Gains use two-frame MSE minus
ten-frame MSE. The speed contrast subtracts original gain from doubled gain
before any normalization. Stability intervals describe the fixed rosters.
A trusted input order, run manifest and per-row score digests must come from
the original producer and remain separate from any merged table being checked.

## Reproduce the two-frame mixer controls

## UCF101 independent evaluation decoder binding

The archived UCF101 evaluation roster is frozen by member names, archive
digest, CRC, frame-rate metadata and the 694-row action-balanced selection.
Pixel digests are decoder-dependent.  A host must therefore run the evaluation
`reindex` mode once with its recorded FFmpeg and libarchive fingerprint.  This
derives `evaluation-manifest-v2.json` from the frozen roster and writes a cache
whose frames and row hashes use that same decoder.  The reindex step does not
open the test split, change the roster, train a model or choose a checkpoint.
The twelve checkpoints remain bound to the existing train/select manifest
digest.  Scoring accepts only a derived manifest whose lineage names the
legacy evaluation manifest digest.

The bounded GPU runner is `tools/run_evaluation_v2.sh`.  It records the host
environment, extracts the twelve frozen checkpoints, performs the decoder
reindex, and scores the fixed endpoint and selection-best cases serially.  A
decoder mismatch is a terminal engineering result.  It must be recorded and
resolved by a new decoder-bound reindex package before any metric is reported.

Use the training environment for this CPU-only check.

```sh
python -B -m unittest tests.test_short_window
```

The padded short model processes two frames. The last 34 of 170 mixer
channels carry their features and validity bits. On a trained CPU FP32
predictor, `project_short(padded)` copies the active columns, bias and all
remaining layers into an independent inference model. This is a parameter
projection, with no additional optimization.

For a fresh two-slot fit, start from the original two-frame specification
and its pinned **initial** state digest. Match the padded model's random
draws and rescale only the active mixer and its bias by the square root
of five. The native architecture name alone does not apply that rescaling.

```python
from temporal_review.public_models import state_hash
from temporal_review.public_training import train_case
from temporal_review.short_window import native_scale

def train_native(spec, initial_digest, train, select, order, folder, device):
    model = native_scale(spec, initial_digest)
    return train_case(model.spec, train, select, order, state_hash(model),
                      folder, device, initial_state=model.state_dict())
```

Use a new output directory for every fit. Keep the padded run's index order,
update cap and selection schedule. A comparison of these two training paths
changes architecture and initialization together. The fixture checks the
mapping and initialization only. It does not replay study outcomes or timing.
