# Coding-Review

This study compares two questions in video prediction. How much does an
already trained ten-frame model suffer when its first eight frames are
shuffled? How much does its clean MSE improve over a separately trained
two-frame model? A third comparison uses the selection split to choose one
window, then measures the excess MSE on held-out clips. We use a shared
3,000-update cap and select each checkpoint separately. This does not
equalize elapsed time, active parameters or convergence.

For the final results, start with **Rebuild the held-out tables and figures**.
The development, training and early pilot sections document different steps.
The archived numerical replay is self-contained after installing its pinned
dependencies. For a separate rerun from benchmark files, use the
[public input, paired training and scoring commands](REPRODUCIBILITY.md#independent-rerun-from-public-inputs).
The new runner writes its own logs. It has been exercised on artificial data.
The archived replay reads only numerical evidence.

The public benchmarks are the author's Moving MNIST test videos with a
custom non-bouncing training generator, and a subject-disjoint KTH protocol.
Each comparison uses the same target clips. We include last-frame copying,
two-frame Horn--Schunck flow, ConvLSTM and a small SimVP-style architecture.
The four window policies are evaluated separately from predictor families.
Outcomes are conditional on the two implementations and three training seeds.
The authors' digit identities are unknown, so exact clip checks cannot
establish independence of the underlying digit sources.

## Rebuild the held-out tables and figures

Use a fresh Python 3.13 environment, install `requirements-replay.txt` and run
`python -I -B tools/replay_heldout.py --out runs/reproduction --plots`.
This reconstructs eight tables and three figures from per-frame numerical logs
for Moving MNIST and KTH. No GPU, videos or weights are needed. See the
[log schema, smoke tests and reproduction instructions](results/public_heldout/README.md).
Choose a new output directory for each run.

To generate the six LaTeX tables after that replay, run
`python -I -B tools/render_window_tables.py --replay runs/reproduction --out runs/tables`.
See the [figure sources, table commands and rerun scope](REPRODUCIBILITY.md).
The numerical release starts from archived forecast errors. The complete path from
raw videos to these errors still needs additional preparation and scoring code.

### Check the limits of aggregate claims

Run `python -I -B tools/check_window_claims.py` in the same environment.
This post hoc check reads the held-out numerical logs and frozen rules.
It prints JSON and does not modify the choices or fit a new threshold.

- For each family, the common-threshold sweep counts errors under pure MSE
  for all distinct partitions of its six observed selection signals. The
  first row (null lower bound) chooses long everywhere. At each subsequent
  boundary, signals equal to the cutoff choose short. Signals are percentages
  of selection copy MSE. Equal gains count as no error.
- The histogram bins count units where the short model wins on exactly
  0, 1, 2 or 3 seeds. Units with any exact tie are listed separately.
  Units are videos for Moving MNIST and people for KTH. Seeds share units.
- Each repeat gives a separate mean shuffled-long MSE minus clean short
  MSE, aggregating the corresponding per-clip permutation slot. These five
  estimates share clips, checkpoints and targets.
- The KTH sensitivity check weights all 24,310 nine-person bootstrap
  frequency vectors by multinomial counts. Its inverse-CDF interval for
  the fixed-scale gain complements the original 2,000 paired draws with
  interpolated percentiles. Neither interval includes model reselection
  or retraining variation. Run `python -B -m unittest tests.test_window_claims`
  for synthetic checks including enumeration against ordered draws.

## Evaluate the frozen window choices on independent development data

Run `python -I -B tools/replay_independent.py` with NumPy to reproduce the
12 paired comparisons from [per-frame errors](results/public_independent/README.md).
Use `--json` for all four policies, paired uncertainty, training-seed summaries,
the threshold checks and cost curves. The input-only rules below precede
the independent scores. The official test splits remain separate.

## Reconstruct the four window choices

Run `python -I -B tools/freeze_policy.py` to reconstruct the
[selection rules](results/public_policy/README.md) from numeric logs.
These choices use training and selection data only. The scoring functions
and tests distinguish the choice threshold from a hypothetical inference cost.

## Compare temporal shuffling with retraining across three seeds

Run `python -I -B tools/replay_multiseed.py` with NumPy to reproduce the
12 primary comparisons on the selection split. Add `--json` for paired
intervals, policy losses, training-seed variation and subject-level checks.
The [numeric logs and analysis notes](results/public_probe_multiseed/README.md)
describe the two predictions formed from the first seed and checked on the
two additional seeds. The same selection units are shared across seeds.
Use `--all-roles` to include both update caps, the matched-time comparisons
and all last-checkpoint controls. The 96 rows reuse 79 checkpoint pairs.

## Compare training budgets and checkpoint choices

Run `python -I -B tools/replay_budget_probe.py` with NumPy for the paired
selection table, or add `--json` for the full conditional intervals.
The [supplementary logs](results/public_stability_2024/README.md) cover
two budgets and four selection rules on the same seed 2024 training chains.
The 32 comparisons share 27 checkpoint pairs.

## Replay early history interventions

Run `python -I -B tools/replay_public_probe.py` from the repository root with
NumPy installed. The [numeric logs and field definitions](results/public_probe_2024/README.md)
cover clean inputs and seven changes to the first eight frames. The output
compares shuffle damage with the gain from retraining, conditional on the
selected seed 2024 checkpoints. See the independent development and held-out
sections above for the subsequent evaluations across all three seeds.

## Replay public development checkpoint selection

Run `python -I -B tools/replay_public_select.py` from the repository root
with NumPy installed. The default training seed is [2024](results/public_select_2024/README.md).
Use `--seed 2025` or `--seed 2026` to replay the [second](results/public_select_2025/README.md)
or [third](results/public_select_2026/README.md) training seed. Add `--json`
for paired time budgets, end-of-training diagnostics and descriptive
unit-level effects. All three seeds reuse the same selection videos.
Throughput varied across runs. Interpret elapsed-time comparisons within
each seed and use the fixed update counts for the main comparison.

## Reproduce the synthetic development table

Run `python -I -B tools/replay_synthetic.py` from the repository root.
The standard-library script verifies 396,800 per-horizon observations
and computes paired shuffle damage, retraining gain and their difference.
See [raw logs and selection keys](results/synthetic_dev/README.md) for
the observed checkpoints, units and limitations of the same-sample replay.

## Paired public prediction models

The public CPU integration uses ConvLSTM and a small SimVP-style model
(`simvp_lite_v1`). Each predictor takes either frames 8–9 or frames 0–9 of a
20-frame grayscale clip and predicts frames 10–19. `public_batch.split_windows`
returns aligned copies of the two histories and their common target. Prefix
shuffles permute only frames 0–7. Each window has its own model and optimizer.
The fixed-slot short SimVP variant has 6,528 always-zero input weights out of
125,697 parameters. The separate `simvp_native2` fixture removes these weights
to check functional equivalence at initialization.

Install the CPU environment from `requirements-training.txt`, then run from
the repository root with one CPU thread for the small fixtures.

```text
python -B -m unittest tests.test_public_batch tests.test_public_models -v
```

These tests use artificial clips and temporary checkpoints. They verify window
alignment, model binding, gradients and resume behavior without downloading
benchmarks or measuring benchmark performance. The adapter lives in
`temporal_review/public_models.py`. Older pilot stages and their original
reproduction instructions follow below.

## Pilot and data preparation

The remaining sections preserve the stage-specific commands, access
boundaries and environment requirements of the earlier implementations.
Historical download or calibration status refers to the indicated stage.
Use the numerical replay above to reproduce the final tables and plots.

A3 bootstrap checks, A4 synthetic-fixture record interfaces, B1 deterministic
synthetic-video generation, B2 occlusion-pair generation, B5 E1 analytic
calibration, B3 Moving MNIST public-data access, verification, and sealing, and
B4 KTH public-data access, verification, and sealing for a temporal
video-prediction study. A3 provides a portable pilot configuration, a read-only
artifact-location check, and standard-library unit tests. A4 adds validated
split manifests, run manifests, long-form metric tables, batch checks, and
evaluation pairing for synthetic-fixture pilot records. B1 adds SYN-01
constant-velocity and SYN-02 constant-acceleration grayscale videos,
pixel-only kinematic recovery, canonical pixel hashes, and A4 split-manifest
adaptation. B2 adds SYN-03 equal-weight horizontal pairs entering one static
occlusion band, observed-pixel hashing, and an explicit fixed-pair SVG export.
B5 adds fixed-example/dev analytic controls, the equal-weight pair lower-bound
identity, failure controls, and a labeled self-contained calibration SVG. B3
adds explicit public-data acquisition/sealing, isolated MNIST-train source
pools, a documented local two-digit protocol, A4 sample manifests, and v2
verification/byte-accounting without training a model. B4 adds KTH action
data access, the official subject partition, a derived video-prediction
window protocol, isolated real-video decoding, and independent verification;
it does not add KTH model code, training, GPU work, or formal evaluation. C1
adds CPU-only last-frame-copy, SYN-01-only analytic linear-reference, and
two-frame Horn-Schunck optical-flow baselines for synthetic-fixture engineering
validation; it does not implement C2/C3, train a model, use a GPU, download
data, or perform formal-test/pilot_check evaluation. C2 adds a single-layer
ConvLSTM predictor and a reusable CPU trainer with explicit short-budget
overfit, no-gradient dev evaluation, latest/best checkpoints, and exact
checkpoint continuation. C2-v2 is a targeted trainer repair of C2-v1: absolute
budget shortfalls fail explicitly, best selection is limited to the global
evaluation grid, optimizer parameter identity and numeric finiteness are
checked, and new runs seed Python random plus Torch. C2 is an engineering
trainer check only; it does not implement C3 perturbation or C4 pilot training,
use a GPU, use real data, build a pilot_check manifest, or perform formal-test
evaluation. C3 adds deterministic early-history perturbations (five distinct
non-identity shuffles, reverse, and fill), float64 per-step MSE/MAE scoring,
A4-compatible synthetic-fixture main and extended tables, group-equal S/G/D
summaries, and the protocol paired group bootstrap. C3 is CPU engineering
evidence only: it does not load C2 weights, train a model, set thresholds,
make significance or G1 decisions, build a pilot_check manifest, or implement
C4. C3-v2 is a targeted validation and proof-path repair of C3-v1: it
independently recomputes split source, protected-tail and target digests from
original pixels, ties metric rows to actual target content and the full
five-repeat perturbation plan, makes split mechanism/group membership
authoritative, and runs a separate full A4 positive control for a static
sample. C3-v2 preserves the v1 samples, scoring formulas, seeds, permutation
rule and bootstrap rule; it does not add thresholds, significance, G1
decisions, training, GPU work, C2 weights, C4, pilot_check or formal-test
evaluation. C4a is CPU inference-only preparation for the small pilot: it
verifies only reviewed C2-v2 T=2/T=10 latest checkpoints, binds two independent
real models to a history-only adapter, reproduces C2 training-reference
scores, and drives real-model SYN-01 dev predictions through the accepted C3
checked path. It does not train, update parameters, use GPU, access real data,
build a pilot_check, perform formal evaluation or start the C4 1500-step
pilot. C4b-1 v2 is a targeted offline repair of that preparation: it adds
execution-entry plan and frozen-generator source/pixel verification,
post-optimizer finite-state checks, physical-batch-chunked warmup and
validation, separate training/whole-process peaks, and a corrected
per-condition segment budget. It still does not run the 50-step
calibration, use a GPU, use real data or run the 1500/3000-step pilot; it
does not change the C2 trainer, C3 scoring or C4a history adapter, and it
does not rerun old C4a weights in this v2 round.

C1 uses only fixed and dev B1 synthetic fixtures. Its two-frame methods receive
only history pixels. The SYN-01 analytic reference additionally uses the known
B1 Appearance and is explicitly extra-information metadata, not a general
pixel-only baseline or an entry in a general ranking. C1 evidence is separate
from A4 run records and does not create a run_id, training result, perturbation
result, or formal metric. C2 uses only a fixed two-sample B1 SYN-01 train batch
and a fixed dev sample for its short-budget check; its model receives history
pixels only, never a target, sample id, position, appearance, or group. C2
evidence is separate from A4 run manifests and does not create an A4 run_id,
formal metric, peak-GPU-memory claim, or pilot result.

A3/A4/B1/B2/B5 data are `synthetic_fixture`; B3 raw inputs are public MNIST
training files plus the sealed author Moving MNIST test file, which is never
decoded or used for train/dev before E4 freeze, and B3 generated rows use
`moving_mnist_local_protocol`. B4 KTH raw inputs are the official sequence
table and the official boxing action archive; B4 generated rows use
`kth_actions_derived_v1` and are labeled `real_kth` or `synthetic_fixture`.
The B4 sealed KTH test subjects are metadata only and never decoded, extracted
into frames, or written to A4. A4 does not implement models, perturbation
generation, metric computation, statistical analysis, or formal test access.
B5 does not train a model; its known-appearance analytic repaint is a
deterministic calibration control, not a learned predictor. No A3/A4/B1/B2/B3/
B4/B5/B6/C1 example, fixture, or engineering test is a model result. C2 records
a short-budget synthetic ConvLSTM fit as trainer engineering evidence, not a
pilot, formal-test, or paper result. C3 uses only B1 fixed/dev synthetic
fixture samples and deterministic test predictors; its main and extended A4
fixtures, perturbation records, summaries, and bootstrap checks are
`synthetic_fixture` engineering evidence, not a trained-model result, an A4
formal run, a pilot_check evaluation, or a paper result. This repository does
not claim that GPU training or a paper has been reproduced.

## Requirements

- Python 3.11 or 3.12. A3/A4/B1/B2/B3/B4/B5/B6 and the C1 copy and SYN-01
  analytic-reference code use the standard library (`tomllib`, `pathlib`,
  `argparse`, `unittest`, `array`, `struct`, `hashlib`, and `random` are part
  of it). C1's two-frame optical-flow module imports `numpy` at module import,
  including when only the copy or analytic function from that module is used.
- `.python-version` records `3.12.16` as the reference interpreter for local
  reproduction. The supported range remains Python 3.11 and 3.12. The checked
  C1 run used the existing runtime interpreter 3.12.14 and its already-present
  `numpy==2.3.5`; no package install or system-environment change was made.
- `requirements-bootstrap.txt` contains comments only; the bootstrap stage has
  no third-party dependencies, so there is nothing to install.
- C1 optical flow uses the optional `requirements-baselines.txt` entry
  `numpy==2.3.5`. For a clean isolated reproduction environment, create
  `.venv-c1` and install that file. The B1 generator, copy baseline, and
  analytic-reference formulas themselves need no third-party package, but
  `temporal_review.baselines` imports numpy at import time and does not silently
  switch to another algorithm if it is unavailable.
- C2 ConvLSTM training uses the optional dependencies in
  `requirements-training.txt`: `torch==2.6.0` and `numpy==2.3.5` via the
  official CPU index form. The checked C2-v2 run reused an existing isolated
  torch environment and installed `numpy==2.3.5` into that environment, using
  only `device="cpu"`. The clean official-CPU installation method is provided
  but was not verified by that run. Actual local environment details are kept
  in this round's local evidence, not in this README or requirements file. No
  package was installed into global environments and no GPU operation was
  performed. Importing `temporal_review.convlstm` or
  `temporal_review.trainer` is safe without torch; constructing or training
  raises an explicit dependency error. The C2 tests skip torch cases when
  torch is unavailable.
- C3 perturbation, scoring, A4 fixture construction and bootstrap code uses
  NumPy and the standard library and does not import Torch. The checked C3
  run used the existing runtime interpreter 3.12.14 and already-present
  `numpy==2.3.5`; no package install or system-environment change was made.
  The C3 tests and validation are synthetic-fixture CPU engineering evidence
  and do not require the C2 torch environment. The C3-v2 checked path was
  retested with the same runtime and NumPy only; no package was installed.
  C4a uses the existing C2-v1-env (Python 3.13.9, Torch 2.6.0+cu124, NumPy
  2.3.5) with CPU-only, single-thread inference; it installs nothing and reads
  reviewed checkpoints through explicit command-line paths. C4b-1 reuses the
  same C2-v1-env CPU runtime and NumPy; it installs nothing and masks CUDA in
  the recorded CPU regression. Its future GPU mode is explicit and must not
  fall back to CPU.
- Real KTH AVI decoding and explicit KTH HTTPS fetching use the optional
  isolated dependencies in `requirements-kth.txt`:
  `imageio-ffmpeg==0.8.2` (bundled FFmpeg `9.0.2-essentials_build`) and
  `certifi==2026.11.20`. The upstream B3-v3 suite and the B4 offline fixture
  tests import neither package. Install them only in an isolated environment.

## Clean virtual environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, call `.\.venv\Scripts\python.exe` directly in
place of `python`.

Linux:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
```

No `pip install` step is needed for the standard-library stages. For real B4
KTH video decoding and explicit KTH fetching, create a separate isolated
environment and install only the pinned optional dependencies:

Windows PowerShell:

```powershell
py -3.12 -m venv .venv-kth
.\.venv-kth\Scripts\python.exe -m pip install -r requirements-kth.txt
```

Linux:

```bash
python3.12 -m venv .venv-kth
.venv-kth/bin/python -m pip install -r requirements-kth.txt
```

The B4 offline fixtures and the upstream B3-v3 tests do not need this
environment. Do not install these packages into the system interpreter.

For the C1 two-frame optical flow, use an isolated numpy environment if the
current interpreter does not already provide it. The checked C1 evidence run
did not install anything: it used the existing runtime's `numpy==2.3.5`.

```powershell
py -3.12 -m venv .venv-c1
.\.venv-c1\Scripts\python.exe -m pip install -r requirements-baselines.txt
```

```bash
python3.12 -m venv .venv-c1
.venv-c1/bin/python -m pip install -r requirements-baselines.txt
```

For C2 ConvLSTM/trainer, use an isolated environment with PyTorch and NumPy.
The checked C2-v2 run reused an existing isolated torch environment and
installed `numpy==2.3.5` there, using only `device="cpu"`. The clean CPU method
below was not verified by that run. On a clean machine, create a separate
`.venv-c2` and install the pinned CPU-index requirements:

```powershell
py -3.12 -m venv .venv-c2
.\.venv-c2\Scripts\python.exe -m pip install -r requirements-training.txt
```

```bash
python3.12 -m venv .venv-c2
.venv-c2/bin/python -m pip install -r requirements-training.txt
```

Run the commands below from the repository root; spaces and non-ASCII
characters in the working directory and its parents are supported.

```text
python -B -m temporal_review.bootstrap --config configs/pilot.toml --root "../本地科研 空间" --check
python -B -m unittest discover -s tests -v
python -B -m temporal_review.synthetic --split dev --limit 2
python -B -m temporal_review.synthetic --roundtrip --limit 2
python -B -m temporal_review.synthetic --full-audit
python -B -m temporal_review.occlusion --full-audit
python -B -m temporal_review.plot_occlusion --output ../B2-v1-preview.svg
python -B -m temporal_review.calibration --dev-limit 2 --output <new-evidence-directory>
python -B -m temporal_review.calibration --all-dev --output <new-evidence-directory>
python -B -m temporal_review.moving_mnist fetch --raw-root <raw-root>
python -B -m temporal_review.moving_mnist fetch --raw-root <raw-root> --include-author-test
python -B -m temporal_review.moving_mnist check-raw --raw-root <raw-root>
python -B -m temporal_review.moving_mnist generate --raw-root <raw-root> --output <new-evidence-directory> --config configs/pilot.toml
python -B -m temporal_review.moving_mnist verify --raw-root <raw-root> --output <new-evidence-directory> --config configs/pilot.toml
python -B -m unittest tests.test_baselines -v
python -B -m temporal_review.synthetic --split dev --limit 2
python -B tools/c1_validate.py --output <new-C1-evidence-directory> --dev-limit 4
python -B -m unittest tests.test_trainer -v
python -B tools/c2_validate.py --output <new-C2-evidence-directory> --max-updates 80
```

The B1/B2/B5 commands are explicit engineering/calibration commands. The B5
calibration command runs fixed examples plus a small dev prefix by default and
includes the explicit `--all-dev` option for all 128 dev groups per mechanism.
Its output directory must be new; existing paths are refused. The B3 `fetch`
command (including `--include-author-test`) is the only B3 command allowed to
use the network; it performs explicit public downloads. `check-raw` validates
existing MNIST IDX files offline,
`generate` uses only those files and writes a new dedicated evidence directory,
and `verify` reads the A4 manifest/sequences and rebuilds samples from source
pixels without writing. The B1 sample command prints
fixed and generated group/sample summaries without saving frames or manifests.
The B1 `--roundtrip` form combines both mechanisms and all three splits, writes
one `split.jsonl` into an automatically removed temporary root, reads it back,
and checks persistence. The B1 `--full-audit` form regenerates the full default
scale and reports the six cross-split trajectory intersections computed from
actual image centroids; it writes no files. The B2 `--full-audit` form
regenerates SYN-03, verifies observed-pixel hashes, checks unoccluded-pixel
geometry and the mixed B1 overlap, and writes no files. The B2 plot command
requires an explicit `--output` path, writes a self-contained SVG only when
that option is present, and refuses to overwrite an existing file. The example
preview path is outside the code directory. `--root` may be absent and is never
created by the bootstrap check. `--config` and `--root` are resolved relative
to the caller's current working directory; the four values under `[paths]` are
resolved relative to the root.

## A3 pilot configuration

`schema_version = 1` accepts these locked pilot values:

| Field | Rule |
| --- | --- |
| `schema_version` | integer `1` |
| `phase` | string `"pilot"` |
| `contexts` | exactly `[2, 10]` in that order: two strict integers, `2` then `10`; no sorting, deduplication, truncation, or padding |
| `horizon` | integer `10` |
| `protected_tail` | integer `2` |
| `shuffle_repeats` | integer `5` |
| `train_seed` | integer `2024` |
| `splits` | exactly `["train", "dev", "pilot_check"]`; `test` and `formal` are forbidden |
| `paths` | exactly `raw = "data/raw"`, `derived = "data/derived"`, `runs = "runs/pilot"`, and `figures = "figures"` |

Booleans are never accepted as integers, and unknown fields are rejected.
Changing these values or paths requires a new schema version and matching
tests. The check is strictly read-only: it never creates directories, downloads
anything, or starts training. It rejects absolute paths, drive letters, parent
traversal, and any path that resolves outside the root (including through a
symlink). Every existing component of the four paths must be a directory; a file
occupying any component is rejected with the affected `paths.<name>` field and
left untouched. Missing directories are allowed and are never created. An
existing file cannot serve as the root.

### A3 CLI

```text
python -B -m temporal_review.bootstrap --config configs/pilot.toml --root "../本地科研 空间" --check
```

`--config` and `--root` are required. `--check` requests the read-only check,
which is the only mode implemented in A3 (and is also the default).

- **Exit code `0`**: the check succeeded. stdout is exactly one line of UTF-8
  JSON with this shape (path and interpreter values below are illustrative;
  path values are resolved absolute paths):

  ```json
  {"status": "ok", "python": "3.12.16", "config_sha256": "8e3f1c5a58aadc5d3714ed41b47708bb88487db8128cf487009fdd58a8fe3155", "contexts": [2, 10], "horizon": 10, "paths": {"raw": "/absolute/root/data/raw", "derived": "/absolute/root/data/derived", "runs": "/absolute/root/runs/pilot", "figures": "/absolute/root/figures"}}
  ```

  `config_sha256` is the lowercase SHA-256 hex digest of the original TOML
  bytes. stderr is empty. The root is not created.
- **Exit code `2`**: an argument, filesystem, TOML, or validation problem
  occurred. stdout is empty. stderr names the affected field and a repair
  direction, for example:

  ```text
  error: horizon: must equal 10 for schema_version 1; set horizon = 10
  ```

  Diagnostics do not dump the configuration, credentials, or the caller's
  environment.

### A3 Python API

```python
from temporal_review.bootstrap import ConfigError, load_config, validate_config

config = load_config("configs/pilot.toml")  # parsed TOML table
paths = validate_config(config, "../本地科研 空间")  # dict[str, Path]
```

`load_config` only reads and parses TOML; `validate_config` enforces the schema
and resolves the four artifact locations. Validation is read-only, accepts a
root that does not exist, and raises `ConfigError` with `.field`, `.problem`,
and `.fix` attributes when something is wrong. Importing the module does not
parse command-line arguments.

## A4 record interfaces

### Storage and common rules

All A4 functions are imported from `temporal_review.records`. Configuration and
artifact paths come from A3's `load_config` and `validate_config`.

```text
<derived>/split.jsonl          one JSON object per prediction origin
<runs>/<run_id>/run.json       one manifest per run_id
<runs>/metrics.csv             one combined long-form metrics table
```

A4 uses these definitions:

- `config_sha256` is the SHA-256 of the original config TOML bytes. For the
  locked A3 configuration it is
  `8e3f1c5a58aadc5d3714ed41b47708bb88487db8128cf487009fdd58a8fe3155`.
- `data_sha256` is the SHA-256 of the raw `split.jsonl` bytes.
- Files are UTF-8. JSON arrays preserve element order. In CSV, list cells are
  compact JSON text and preserve element order and types on read-back.
- Every required field must be present. Empty required strings and empty
  required objects are rejected. Booleans are not integers. NaN and infinity
  are rejected. Additional JSON-compatible fields are allowed for each record
  and are preserved by the JSON/CSV round trip.
- Validation and reading are side-effect-free. Only the explicit `write_*`
  functions create or write files. All write functions refuse to overwrite an
  existing file or run directory.
- Record errors raise `RecordError` with `.source` (file), `.line`,
  `.record_key`, and `.field` attributes. File and line details are included
  whenever they are available.

Type shorthand used below:

- `string`: non-empty UTF-8 string.
- `nullable string`: string or null.
- `int`: strict JSON integer (booleans are rejected).
- `number`: finite JSON integer or float (booleans are rejected).
- `sha256`: 64 lowercase hexadecimal characters.
- `JSON object`: finite JSON object.

### Public signatures

```python
from temporal_review.records import (
    BatchArray,
    EvaluationSummary,
    RecordError,
    read_metrics,
    read_run_manifest,
    read_split_manifest,
    validate_batch,
    validate_evaluation,
    validate_metrics,
    validate_run_manifest,
    validate_split_manifest,
    write_metrics,
    write_run_manifest,
    write_split_manifest,
)

validate_split_manifest(rows, *, source=None) -> None
validate_run_manifest(manifest, *, source=None) -> None
validate_metrics(rows, *, source=None) -> None
validate_batch(X, Y) -> None
validate_evaluation(
    split_rows,
    metric_rows,
    run_manifests,
    *,
    expected_split,
    expected_config_sha256,
    expected_data_sha256,
    expected_dataset=None,
    include_optional=False,
) -> EvaluationSummary

read_split_manifest(config_path, root) -> list[dict]
write_split_manifest(rows, config_path, root) -> Path
read_run_manifest(config_path, root, run_id) -> dict
write_run_manifest(manifest, config_path, root) -> Path
read_metrics(config_path, root) -> list[dict]
write_metrics(rows, config_path, root) -> Path
```

`write_run_manifest` checks the manifest's config and data hashes against the
current config and split-manifest bytes; the split manifest must therefore
exist first. A failed record may still be saved and read, with its reason and
missing measurements, but `validate_evaluation` rejects failed manifests.
`EvaluationSummary` has `.sample_count`, `.row_count`, `.clean_rows`,
`.shuffle_rows`, `.optional_rows`, `.run_count`, and `.dataset_count`.

### Split manifest

`split.jsonl` has one JSON object per prediction origin. The unique keys are
`(dataset, sample_id)` for sample identity and `(dataset, source_id, origin)`
for prediction-start identity. Across splits of one dataset, `group_id`,
`source_id`, and `source_sha256` must not overlap. Different samples in one
split may share `group_id`, `pair_id`, and the protected tail; their targets may
differ. The manifest is not duplicated per context window.

| Field | Type | Rule |
| --- | --- | --- |
| `dataset` | `string` | dataset identifier, for example `synthetic_fixture` |
| `split` | `string` | `train`, `dev`, or `pilot_check`; `test` and `formal` are forbidden |
| `source_id` | `string` | source sequence identifier |
| `subject_id` | `nullable string` | null when not applicable |
| `group_id` | `string` | group identifier |
| `sample_id` | `string` | sample identifier, unique within a dataset |
| `origin` | `int` | last observed frame number, at least `9` (frame numbers are zero-based) |
| `frame_ids` | array of 10 `int` | exactly `origin-9, ..., origin` |
| `target_ids` | array of 10 `int` | exactly `origin+1, ..., origin+10` |
| `source_sha256` | `sha256` | SHA-256 of the complete source sequence |
| `fps` | `number` | greater than zero |
| `preprocessing_version` | `string` | preprocessing provenance |
| `pair_id` | `nullable string` | null when not applicable |
| `generator_seed` | `int` | synthetic generator seed |
| `generator_version` | `string` | synthetic generator version |
| `parameters` | non-empty `JSON object` | synthetic generation parameters |
| `protected_tail_sha256` | `sha256` | SHA-256 of the protected final two history frames |
| `target_sha256` | `sha256` | SHA-256 of the target frames |

The short window is the final two entries of `frame_ids`; the long window is
the full ten entries. Both windows use the same `target_ids` and target hash.
`subject_id` and `pair_id` must be explicitly present and may be null. The
runnable example below contains one complete record of this type.

### Run manifest

Each run has one `run.json` at `<runs>/<run_id>/run.json`. Its unique key is
`run_id`. A run ID must be a single safe directory name: path separators,
absolute or drive paths, `.`, `..`, trailing dots or spaces, Windows device
names, unsafe filesystem characters, and the reserved `metrics.csv` name are
rejected. Reusing an existing run directory is refused. The accepted
`record_type` values are `synthetic_fixture` and `formal_run`; all A4 examples
and fixtures use `synthetic_fixture`. A single manifest of either type can be
stored and read, but one evaluation cannot mix the two types.

| Field | Type | Rule |
| --- | --- | --- |
| `schema_version` | `int` | `1` |
| `run_id` | `string` | unique safe directory name |
| `record_type` | `string` | `synthetic_fixture` or `formal_run` |
| `dataset` | `string` | dataset identifier |
| `model` | `string` | model identifier |
| `seed` | `int` | `2024` |
| `context` | `int` | `2` or `10` |
| `prediction_length` | `int` | `10` |
| `config_sha256` | `sha256` | SHA-256 of the raw config TOML bytes |
| `data_sha256` | `sha256` | SHA-256 of the raw split-manifest bytes |
| `git_sha` | 40 or 64 lowercase hex | Git revision |
| `environment` | non-empty `string` or non-empty `JSON object` | execution environment |
| `device` | `string` | device identifier |
| `updates` | `int` | at least `0`; may be null only when `status == "failed"` |
| `selection_rule` | `string` | selection rule; required for every record |
| `dev_metric` | `number` | at least `0`; may be null only when failed, required on success |
| `elapsed_seconds` | `number` | at least `0`; may be null only when failed, required on success |
| `peak_memory_bytes` | `int` | at least `0`; may be null only when failed, required on success |
| `status` | `string` | `success` or `failed` |
| `failure_reason` | nullable `string` | null on success; non-empty on failure |

A failed record keeps its identity fields and failure reason and may leave
`updates`, `dev_metric`, `elapsed_seconds`, and `peak_memory_bytes` null. A
successful record requires non-null measurements. Failed records cannot be
paired. The runnable example below contains one complete record of this type.

### Metrics table

`<runs>/metrics.csv` is one long table for the run IDs being evaluated. Its
required columns are listed below. `target_ids` and `permutation` are JSON
cells; the other columns use ordinary CSV text. Extra columns are JSON cells.
The row identity key is `(run_id, dataset, split, source_id, group_id,
sample_id, origin, target_ids, seed, model, context, horizon, perturbation,
repeat)`.

| Field | Type | Rule |
| --- | --- | --- |
| `run_id` | `string` | links to a run manifest |
| `dataset` | `string` | dataset identifier |
| `split` | `string` | `train`, `dev`, or `pilot_check`; evaluation requires `dev` or `pilot_check` |
| `source_id` | `string` | matches the split manifest |
| `group_id` | `string` | matches the split manifest |
| `sample_id` | `string` | matches the split manifest |
| `origin` | `int` | at least `9`; matches the split manifest |
| `target_ids` | array of 10 `int` | exactly `origin+1, ..., origin+10`; matches the split manifest |
| `seed` | `int` | `2024` |
| `model` | `string` | matches the run manifest |
| `context` | `int` | `2` or `10`; must match the run manifest |
| `horizon` | `int` | `1` through `10` |
| `perturbation` | `string` | `clean`, `shuffle`, `reverse`, or `fill` |
| `repeat` | `int` | clean `0`; shuffle `1` through `5`; reverse/fill `0` |
| `mse` | `number` | non-negative and finite |
| `mae` | `number` | non-negative and finite |
| `perturbation_seed` | nullable `int` | required for shuffle; null for clean/reverse/fill |
| `permutation` | nullable array of 8 `int` | full non-identity permutation of `0..7` for shuffle; null otherwise |
| `protected_tail_sha256` | `sha256` | must equal the split manifest |
| `target_sha256` | `sha256` | must equal the split manifest |
| `pixels_changed` | `int` | at least `0`; clean rows use `0`; non-identity shuffle rows may still report `0` |

The complete sample key used by perturbation checks is `(dataset, split,
source_id, group_id, sample_id, origin, target_ids)`. For a given `run_id`,
complete sample key, perturbation, and `repeat`, `pixels_changed` must be
identical across every horizon present for that treatment; `horizon` is not
part of that key. This covers shuffle, reverse, and fill. Different runs,
samples, repeats, and perturbations may use different values. A mismatch raises
`RecordError` with field `pixels_changed` and the offending record key.

The first 8 shuffled indices use one permutation of `0..7` per shuffle repeat.
For shuffle rows with a given `run_id`, sample, and repeat, `perturbation_seed`
and `permutation` must be identical across all present horizons, and the five
shuffle permutations must be distinct within that run and sample. The clean row
has `repeat=0`, no
perturbation seed or permutation, and `pixels_changed=0`. Reverse and fill are
deterministic long-window rows with repeat `0` and no random parameters.
`validate_metrics` and the read/write interfaces do not require all ten horizons
to be present for a treatment; completeness is still checked by
`validate_evaluation`. The runnable example below contains one complete record
of this type.

### Batch checking

`BatchArray(shape, dtype, values)` is a standard-library container with a shape
tuple, dtype string, and nested values. `validate_batch(X, Y)` accepts either
`BatchArray` objects or mappings with those three attributes. It requires
`X` of shape `[B, T, C, H, W]` and `Y` of shape `[B, 10, C, H, W]`, with
`T` in `{2, 10}`, dtype `float32`, finite values in `[0, 1]`, and `B >= 1`.
A batch of size one is valid; no final batch is dropped.

```python
from temporal_review.records import BatchArray, validate_batch

def filled(shape, value=0.25):
    return value if not shape else [filled(shape[1:], value) for _ in range(shape[0])]

x = BatchArray((2, 2, 1, 2, 2), "float32", filled((2, 2, 1, 2, 2)))
y = BatchArray((2, 10, 1, 2, 2), "float32", filled((2, 10, 1, 2, 2)))
validate_batch(x, y)
```

### Evaluation checking

`validate_evaluation` takes the expected split, the split-manifest rows, the
metric rows, and the run manifests explicitly. The supplied `run_manifests` are
the caller's complete selected run list for this evaluation; historical
attempts must be filtered by the caller before the call. Comparison groups are
built only from that run list, keyed by `(dataset, model, seed, data_sha256,
config_sha256)`; metric rows never create a comparison group. The target
datasets are the datasets with samples in the expected split (restricted to
`expected_dataset` when supplied), and run manifests for other datasets are
rejected. Every target dataset must have at least one comparison group, and
each group must contain exactly one successful `context=2` run and exactly one
successful `context=10` run with different `run_id` values. Missing windows,
duplicate windows, unreferenced selected runs, and groups or target datasets
without metric rows are rejected. Multiple model groups may be evaluated
together when each group is complete.

The caller must obtain the expected split rows and `expected_data_sha256` from
the same complete original split manifest. Do not infer expected samples from
the metric rows already present for either window or model: otherwise a final
batch missing from both sides could disappear. Full coverage is checked
against that explicit split manifest. Each metric row must use the unique
selected run for its comparison group and window; clean, shuffle, and optional
reverse/fill rows for the long window must all use that group's selected
long-window run. `run_id` is not part of the cross-window sample pairing key;
pairing uses the sample fields.

For each comparison group, every sample for the expected split must have
exactly these rows at every horizon `1..10`:

- one short-window clean row (`context=2`, `repeat=0`);
- one long-window clean row (`context=10`, `repeat=0`);
- five long-window shuffle rows (`context=10`, `repeat=1..5`).

That is 7 rows per sample and horizon, or 70 rows per sample and 210 rows for
three samples (60 clean and 150 shuffle). With `include_optional=True`, one
long-window reverse row and one long-window fill row are also required per
sample and horizon, for 90 rows per sample and 270 total, while the main
clean/shuffle counts stay unchanged. `expected_split` must be `dev` or
`pilot_check`. Missing rows, extra rows, duplicate rows, permutation conflicts,
target or target-hash mismatches, protected-tail hash mismatches, and failed
run manifests are rejected. All run manifests supplied to one evaluation must
share one `record_type`; mixing `synthetic_fixture` and `formal_run` is
rejected. A single manifest of either type remains storable and readable.

### Runnable minimal example

This example builds one synthetic split record, writes it, writes a matching
run manifest, writes one valid metric row, and reads all three back. It uses a
temporary root and never creates files in the project. The full main comparison
coverage is exercised by the test suite.

```python
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from temporal_review.records import (
    read_metrics, read_run_manifest, read_split_manifest,
    write_metrics, write_run_manifest, write_split_manifest,
)

def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()

config = Path("configs/pilot.toml")
config_sha = sha256(config.read_bytes()).hexdigest()
source_sha = digest("synthetic source")
tail_sha = digest("synthetic protected tail")
target_sha = digest("synthetic target")
origin = 9
split_row = {
    "dataset": "synthetic_fixture",
    "split": "dev",
    "source_id": "synthetic-source",
    "subject_id": None,
    "group_id": "synthetic-group",
    "sample_id": "synthetic-sample",
    "origin": origin,
    "frame_ids": list(range(origin - 9, origin + 1)),
    "target_ids": list(range(origin + 1, origin + 11)),
    "source_sha256": source_sha,
    "fps": 24.0,
    "preprocessing_version": "synthetic-preprocessing-1",
    "pair_id": None,
    "generator_seed": 7,
    "generator_version": "synthetic-generator-1",
    "parameters": {"height": 2, "width": 2, "channels": 1},
    "protected_tail_sha256": tail_sha,
    "target_sha256": target_sha,
}

with TemporaryDirectory() as temporary:
    root = Path(temporary) / "本地 科研 空间"
    split_path = write_split_manifest([split_row], config, root)
    data_sha = sha256(split_path.read_bytes()).hexdigest()

    run = {
        "schema_version": 1,
        "run_id": "synthetic-short",
        "record_type": "synthetic_fixture",
        "dataset": "synthetic_fixture",
        "model": "synthetic-model",
        "seed": 2024,
        "context": 2,
        "prediction_length": 10,
        "config_sha256": config_sha,
        "data_sha256": data_sha,
        "git_sha": "5ef4c245b529b155e07b8e1dd906cef44a59a86b",
        "environment": {"python": "3.11-or-3.12", "synthetic": True},
        "device": "cpu",
        "updates": 1,
        "selection_rule": "latest",
        "dev_metric": 0.0,
        "elapsed_seconds": 0.0,
        "peak_memory_bytes": 0,
        "status": "success",
        "failure_reason": None,
    }
    write_run_manifest(run, config, root)

    metric = {
        "run_id": "synthetic-short",
        "dataset": "synthetic_fixture",
        "split": "dev",
        "source_id": split_row["source_id"],
        "group_id": split_row["group_id"],
        "sample_id": split_row["sample_id"],
        "origin": origin,
        "target_ids": split_row["target_ids"],
        "seed": 2024,
        "model": "synthetic-model",
        "context": 2,
        "horizon": 1,
        "perturbation": "clean",
        "repeat": 0,
        "mse": 0.0,
        "mae": 0.0,
        "perturbation_seed": None,
        "permutation": None,
        "protected_tail_sha256": tail_sha,
        "target_sha256": target_sha,
        "pixels_changed": 0,
    }
    write_metrics([metric], config, root)

    assert read_split_manifest(config, root) == [split_row]
    assert read_run_manifest(config, root, "synthetic-short") == run
    assert read_metrics(config, root) == [metric]
    print("synthetic_fixture records round-tripped")
```

## B1 synthetic video generation

B1 implements deterministic SYN-01 constant-velocity and SYN-02
constant-acceleration synthetic videos, pixel-only kinematic recovery,
canonical pixel hashes, and A4 split-manifest adaptation. Generator version
`B1-v2` adds deterministic split ownership of normalized member trajectories:
no geometric source trajectory can be owned by two splits. It is CPU-only.
There are no new dependencies, downloads, frames saved in the repository,
temporary logs, or virtual environments. All B1 data are `synthetic_fixture`.

### Coordinate, time, and renderer conventions

- Every B1 trajectory has shape `(20, 1, 64, 64)`, dtype `float32`, and finite
  grayscale values in `[0, 1]`. `SyntheticSample.frames` is a flat
  `array('f')` in time, channel, row, column order. `shape`, `dtype`,
  `frame_count`, `frame(index)`, `long_history`, `short_history`, and `target`
  are provided.
- Pixel centers use integer `(x, y)` coordinates: `x` is the column increasing
  rightward and `y` is the row increasing downward. Each frame contains one
  object. The object center is `(x, y)`; `y` is an integer and `x` may be
  fractional. A fractional `x` linearly blends a symmetric mask at the two
  adjacent integer `x` translations with weights summing to one. Total
  brightness and the luminance centroid are preserved. There is no noise,
  clipping, wrapping, reflection, bounce, or occlusion. Rendering rejects any
  object extent that would touch or leave the frame.
- Frame index `k` has physical time `t = k - 9` for `k = 0..19`. Frames `0..9`
  are `t = -9..0` (the ten history frames); frames `10..19` are `t = 1..10`
  (the ten future frames). The short history window is frames `8..9`
  (`t = -1, 0`), the long history window is frames `0..9`, and the target is
  frames `10..19`. These are slices of one generated 20-frame sequence; no
  future frame is part of an input window. A4 uses `origin = 9`,
  `frame_ids = [0..9]`, and `target_ids = [10..19]`, with zero-based frame
  numbering.
- `FPS = 1.0`: one frame per second. `x0` denotes `x(t=0)`, the last history
  position. Positions are in pixels, velocities in pixels per frame, and
  accelerations in pixels per frame squared. Coordinates, velocities,
  accelerations, seeds, and generation parameters are metadata used only for
  generation, verification, and audit. They are never encoded into pixel
  frames.
- `Appearance` is a symmetric mask with shape in `disk`, `square`, `diamond`,
  `ring`, or `cross`, radius `1..7`, and intensity `0.25..1.0` in `1/64`
  steps. General sampling excludes small-radius mask combinations that would be
  pixel-identical, so distinct sampled appearances have distinct masks. Fixed
  examples use disk radius 3 and intensity 1.0.

### Mechanisms and fixed examples

SYN-01 has one member per group and `x(t) = x0 + v*t` with integer `x0`,
nonzero integer `v`, and constant `y`. Its fixed example uses `x0 = 24`,
`v = 1`, `y = 32`, and the fixed appearance. The last two history positions
are `23, 24`, and the ten future positions are `25..34`. General SYN-01 groups
sample `x0`, a nonzero integer velocity in `(-2, -1, 1, 2)`, `y`, and
appearance subject to boundary safety.

SYN-02 has two equal-weight members per group with weights `(0.5, 0.5)`. The
two trajectories are `x(t) = x0 + v0*t + a*t(t+1)/2` with `a = +0.25` and
`a = -0.25`. Both members share `x0`, `y`, the final-step velocity
`v0 = x(0) - x(-1)`, appearance, and group identity; only the acceleration sign
differs. Its fixed example uses `x0 = 31`, `v0 = 1`, `y = 32`, and the fixed
appearance. At `t = -1` and `t = 0` both members are at `30` and `31`; at
`t = -2` they are at `29.25` and `28.75`; at `t = +1` they are at `32.25` and
`31.75`. General SYN-02 groups sample `x0` and `v0` on a quarter-pixel grid,
using only boundary-safe choices, and also vary `y` and appearance. The
acceleration magnitude remains `0.25`.

Fixed groups are reference fixtures. `generate_fixed_group(mechanism)` uses
`split="dev"` by default and can be given another allowed split; fixed groups
are not yielded by `iter_groups` and are not part of the split-ownership
manifest. Every SYN-02 group, fixed or general, has pixel-identical two-frame
suffixes, at least one differing frame among the first eight, and
distinguishable ten-frame future sequences. General groups also satisfy all of
these checks.

### Pixel-only recovery and two-frame ambiguity

`recover_constant_velocity(frames, appearance)` recovers `x(-1)` and `x(0)`
from frames `8` and `9`, recovers the integer y center from the luminance y
centroid of frame `9`, and renders the ten linear future frames. It returns the
anchor positions, future positions, velocity, recovered y, y centroid, and
rendered future frames.

`recover_constant_acceleration(frames, appearance)` uses frames `7`, `8`, and
`9`. It estimates `a = x(0) - 2*x(-1) + x(-2)` and `v = x(0) - x(-1)`, then uses
`x(t) = x(0) + v*t + a*t*(t+1)/2` for `t = 1..10` and renders the future.
Neither recovery function receives or reads generated positions, velocity, or
acceleration metadata; it receives only pixels and the appearance used for
rendering. The appearance is metadata, but it is not a kinematic answer.

The two-frame observation is ambiguous between the two SYN-02 acceleration
signs because the paired members have identical pixels at frames `8` and `9`.
A two-frame linear extrapolation is identical for both members, while their
true future sequences differ. The third history frame supplies `x(-2)` and
therefore the acceleration and its sign.

`CENTROID_TOLERANCE` is `1e-4`. The tests assert that the maximum absolute
luminance-centroid error against intended x is at most this tolerance for the
fixed examples and the small general sample. The current engineering fixtures
measure a maximum of `0.0`, and recovered rendered futures match the target
frames exactly. These are engineering validation results only.

### Public API

Actual imports:

```python
from temporal_review.rendering import (
    Appearance,
    centroid_x,
    centroid_y,
    render_frame,
    render_sequence,
)
from temporal_review.synthetic import (
    ASSIGNMENT_BUCKET_COUNT,
    ASSIGNMENT_BUCKET_RANGES,
    BASE_SEEDS,
    CENTROID_TOLERANCE,
    GENERATOR_VERSION,
    MAX_ASSIGNMENT_ATTEMPTS,
    MECHANISMS,
    PREPROCESSING_VERSION,
    SPLIT_SIZES,
    SPLITS,
    TRAINING_SEED,
    KinematicRecovery,
    PixelHashes,
    SyntheticError,
    SyntheticGroup,
    SyntheticSample,
    assignment_bucket_for_group_key,
    build_full_split_rows,
    build_split_rows,
    canonical_group_trajectory_bytes,
    derive_candidate_seed,
    derive_group_seed,
    full_scale_audit,
    generate_fixed_group,
    generate_group,
    group_fingerprint,
    group_trajectory_key,
    iter_groups,
    owner_split_for_group_key,
    pixel_hashes,
    recover_constant_acceleration,
    recover_constant_velocity,
    split_row_for_sample,
    trajectory_intersections_from_rows,
    trajectory_key_from_frames,
    trajectory_key_from_parameters,
    trajectory_key_from_positions,
    validate_cross_split_trajectories,
    validate_unique_content,
    verify_split_row_pixels,
)
```

Signatures:

```text
generate_group(mechanism, split, group_index) -> SyntheticGroup
generate_fixed_group(mechanism, *, split="dev") -> SyntheticGroup
iter_groups(mechanism, split, *, limit=None) -> Iterator[SyntheticGroup]
derive_group_seed(mechanism, split, group_index) -> int
derive_candidate_seed(mechanism, split, group_index, candidate_index) -> int
trajectory_key_from_positions(positions, y) -> tuple
trajectory_key_from_parameters(parameters) -> tuple
trajectory_key_from_frames(frames) -> tuple
group_trajectory_key(member_keys) -> tuple
canonical_group_trajectory_bytes(group_key) -> bytes
assignment_bucket_for_group_key(group_key) -> int
owner_split_for_group_key(group_key) -> str
trajectory_intersections_from_rows(rows) -> dict
validate_cross_split_trajectories(rows) -> None
full_scale_audit() -> dict
pixel_hashes(frames) -> PixelHashes
split_row_for_sample(sample) -> dict
build_split_rows(mechanism, split, *, limit=None) -> list[dict]
build_full_split_rows(*, mechanisms=("SYN-01", "SYN-02"),
                      splits=("train", "dev", "pilot_check"),
                      limit=None) -> list[dict]
validate_unique_content(rows) -> None
verify_split_row_pixels(sample, row) -> PixelHashes
recover_constant_velocity(frames, appearance) -> KinematicRecovery
recover_constant_acceleration(frames, appearance) -> KinematicRecovery
group_fingerprint(group) -> dict
render_frame(x, y, appearance) -> array
render_sequence(positions, y, appearance) -> array
```

`SyntheticGroup` exposes `mechanism`, `split`, `group_index`, `group_id`,
`pair_id`, `generator_seed`, `fixed_example`, `members`, `member_weights`, and
`parameters`; `sample_count` is `1` for SYN-01 and `2` for SYN-02, and
`trajectory_key` is the normalized sorted group trajectory key.
`SyntheticSample` exposes the flat `frames`, `shape`, `dtype`, `frame(index)`,
`long_history`, `short_history`, `target`, `history_positions`,
`future_positions`, `positions`, `y`, `appearance`, `parameters`,
`trajectory_key`, and `pixel_hashes()`. `generate_group` and `iter_groups` are
the per-index and low-memory stable-order interfaces. `iter_groups` yields one
group at a time, so the default API does not hold all pixels of a split in
memory. `build_*` functions return only the small A4 row dictionaries and
discard each group's pixel array before moving on.

A small Python example, runnable from the repository root without writing
files:

```python
from temporal_review.synthetic import (
    build_split_rows,
    generate_fixed_group,
    generate_group,
    iter_groups,
    pixel_hashes,
)

fixed = generate_fixed_group("SYN-01")
fixed_sample = fixed.members[0]
print(fixed_sample.history_positions[-2:])
print(fixed_sample.shape, fixed_sample.dtype, len(fixed_sample.frame(0)))
print(pixel_hashes(fixed_sample.frames).source_sha256)

group = generate_group("SYN-02", "dev", 0)
print(group.sample_count, group.member_weights)
print(group.members[0].short_history == group.members[1].short_history)

groups = list(iter_groups("SYN-01", "dev", limit=2))
rows = build_split_rows("SYN-02", "dev", limit=2)
print(len(groups), [item.group_id for item in groups])
print(len(rows), sorted({row["group_id"] for row in rows}))
```

### Seeds, sizes, limits, and reproducibility

- Default group counts are `SPLIT_SIZES = {"train": 1024, "dev": 128,
  "pilot_check": 256}` per mechanism. The base seeds are `BASE_SEEDS = {"train":
  1101, "dev": 1102, "pilot_check": 1103}`. `TRAINING_SEED = 2024` is a
  separate training seed and is not used by B1 generation.
- The normal group seed is the first 8 bytes, interpreted big-endian, of
  `SHA-256("B1-v2|group|{mechanism}|{split}|{base_seed}|{group_index}")`.
  Each candidate ordinal `k` uses
  `SHA-256("B1-v2|candidate|{mechanism}|{split}|{base_seed}|{group_index}|{k}")`.
  Fixed groups use `"B1-v2|fixed|{mechanism}|{split}|{base_seed}"`. There is no
  Python `hash()` dependence and no global random state; `random.Random` is
  local to one candidate. The A4 `generator_seed` field is the group seed;
  `parameters` carries `base_seed`, `group_seed`, `candidate_index`, and the
  accepted `candidate_seed` that seeded the actual sampling.
- The normalized member trajectory key is 20 quarter-pixel `(x, y)` integer
  pairs in time order. It contains no split, group index, seed, appearance, ID,
  or pixel hash. A SYN-01 group key is its single member key; a SYN-02 group
  key sorts the two member keys. The first 8 bytes, interpreted big-endian, of
  the SHA-256 of the canonical compact JSON group-key bytes are reduced modulo
  `1,408` to select one fixed assignment bucket: train owns `0..1023`, dev
  `1024..1151`, and pilot_check `1152..1407`. A candidate is accepted only by
  the split owning its bucket. Candidate indices retry from
  zero; `MAX_ASSIGNMENT_ATTEMPTS = 4096` and exceeding it raises an explicit
  `SyntheticError("allocation", ...)`. No mutable global seen set is used.
  Identical trajectories inside one split are allowed; the generated audit
  target is zero cross-split member-trajectory intersections.
- Group IDs are `syn01-{split}-g{index:06d}` or `syn02-...`; sample IDs append
  `-s1` or `-s2`, and source IDs append `-src`. SYN-02 groups share a
  `pair_id` of `<group_id>-pair`. The split is part of the seed and identifiers.
  A4 validation guards `group_id`, `source_id`, and `source_sha256` against
  cross-split leakage. Fixed IDs use `{mechanism-code}-{split}-fixed`. Fixed
  reference groups are not part of the deterministic split-ownership manifest
  and are not yielded by `iter_groups`.
- `limit=None` means the default size. A non-negative integer `N` gives group
  indices `0..min(N, size)-1`; limits never change an existing group's content.
  Invalid limits are rejected. Tests use `limit=2`.
- Generation is independent of call order, batching, and process. Tests
  regenerate groups in reverse order, build split rows in `2 + 1` group batches,
  and run the same group in separate Python processes with different
  `PYTHONHASHSEED` values; their fingerprints and frames match.
- The full default scale is supported: `2,816` groups (`1,408` SYN-01 and
  `1,408` SYN-02) and `4,224` samples (`1,408` SYN-01 and `2,816` SYN-02).
  Unit tests intentionally use small limits rather than generating the full
  default pixel set. Full-sequence hash uniqueness is checked by
  `validate_unique_content` inside `build_split_rows` and
  `build_full_split_rows`; distinct IDs alone are not accepted as proof of
  distinct content.

### A4 split adaptation and canonical hashes

The canonical bytes of a frame sequence are little-endian IEEE-754 `float32`
values in time, channel, row, column order. `SyntheticSample.frames` is already
the flat row-major single-channel layout. `pixel_hashes(frames)` computes:

- `source_sha256` from all 20 frames;
- `protected_tail_sha256` from frames `8..9`;
- `target_sha256` from frames `10..19`.

The tests independently recompute all three hashes with `struct.pack`; they do
not substitute sample IDs, parameter text, or pseudo-hashes for pixels.

`split_row_for_sample(sample)` creates one A4 split row per trajectory, never
one per context window. It sets `dataset = "synthetic_fixture"`, the valid
split, `origin = 9`, `frame_ids = [0..9]`, `target_ids = [10..19]`, the three
pixel hashes, `fps = 1.0`, `preprocessing_version = "B1-v1-direct-float32"`,
`generator_seed` (the group seed), `generator_version = "B1-v2"`,
group/pair/sample/source identifiers, `subject_id = None`, and a nonempty JSON
`parameters` object. The short window is a slice of the same 20-frame sequence;
it is never resynthesized. SYN-01 `pair_id` is null; SYN-02 members share
pair/group identity and have distinct sample and source IDs.

The manifest `parameters` object includes `base_seed`, `group_seed`,
`candidate_index`, `candidate_seed`, `trajectory_quarter_units` (20 integer
`[x, y]` quarter-pixel pairs in time order), `trajectory_units =
"quarter_pixel"`, and the mechanism, kinematics, appearance, and time
convention. `trajectory_key_from_parameters` reconstructs the key from the
kinematic fields and verifies that the explicit trajectory field agrees;
`trajectory_key_from_frames` recomputes it independently from actual pixel
luminance centroids. The trajectory key contains no split, group index, seed,
appearance, ID, or pixel hash. No A4 schema field was changed; these are
additional `parameters` entries.

`validate_unique_content(rows)` rejects duplicate complete-sequence hashes even
when IDs differ. `verify_split_row_pixels(sample, row)` recomputes the three
pixel hashes and rejects a changed frame or hash. A4's
`validate_split_manifest`, `write_split_manifest`, and `read_split_manifest` are
reused. Writes are explicit and refuse to overwrite; generation itself writes
nothing. A4's cross-split checks guard `group_id`, `source_id`, and
`source_sha256`; B1 additionally validates per-member geometric trajectories
with `validate_cross_split_trajectories`, which `build_full_split_rows` invokes
on every complete build. It rejects a trajectory present in different splits,
allows the same velocity on different paths, and does not require geometric
uniqueness inside one split. `trajectory_intersections_from_rows` returns the
six `train/dev`, `train/pilot_check`, and `dev/pilot_check` counts for both
mechanisms.

The independent full-scale audit is available as `full_scale_audit()` and the
`--full-audit` command. It first builds the complete default A4 rows, then
regenerates every group and recomputes each member trajectory solely from
actual rendered `(x, y)` luminance centroids, not from the generator's own
stored key. It reports `2,816` groups, `4,224` samples, `4,224` unique
complete-sequence hashes, and the six cross-split member-trajectory
intersection counts. The current engineering run reports zero for all six
counts; the command writes no files. The ordinary unit tests remain small-scale.

The small A4 sample combines both mechanisms, all three splits, and two groups
per mechanism/split: `12` groups and `18` samples (`6` SYN-01 and `12` SYN-02).
It writes one `split.jsonl` in a temporary root, reads it back, compares all
rows, and confirms that a second write is refused. The `--roundtrip` command
performs this demonstration with an automatically removed temporary root. The
sample never stores a frame sequence as a file.

## B2 SYN-03 occlusion-pair generation

B2-v2 is a validation-only repair of B2-v1: SYN-03 sampling, rendered pixels,
split ownership, generator/preprocessing versions (`B2-v1`), full-audit
definitions, and plotting are unchanged. B2-v1 adds `SYN-03`. Each group has two equal-weight members moving horizontally
and symmetrically through one shared static occlusion band. The B1 layout is
unchanged: 20 frames, one channel, 64x64, float32 in `[0, 1]`, `origin = 9`,
history frames 0..9, short window frames 8..9, and target frames 10..19. The
generator version is `B2-v1`; the preprocessing version is
`B2-v1-occlusion-direct-float32`. B1-v2 remains frozen.

### Fixed SYN-03 example

The fixed pair uses `x(t) = 32 +/- 2t`, `y = 32`, a 5-pixel-wide square
(`radius = 2`, intensity 1.0), background 0.0, and a static opaque band covering
columns 28..36 inclusive for all rows with value 0.5. The object is rendered
first and the band is painted last. The two members have opposite directions:
member 0 is `x(t) = 32 + 2t` and member 1 is `x(t) = 32 - 2t`.

The fixed-pair tests assert that:

- the object is 5 pixels wide in early history;
- `t = -9` and `t = -2` show distinguishable visible motion;
- frames at `t = -1` and `t = 0` are fully occluded and byte-identical;
- `t = +1` remains fully occluded, so not every future frame is required to
  differ;
- `t = +2` already shows different visible pixels; and
- both members reappear later with distinguishable positions.

The observed target is the occlusion-masked sequence, never unoccluded truth.
The fixed pair is a reference fixture; it is not yielded by `iter_groups` and is
not part of the default full-scale dataset. Its predicted target and A4 hashes
come from observed pixels.

### General SYN-03 sampling

General groups use an integer horizontal center, a non-integer quarter-pixel
speed from `(0.25, 0.5, 0.75, 1.25, 1.5, 1.75, 2.25, 2.5, 2.75)`, a safe integer
`y`, and a shared symmetric style. Styles vary among square, disk, ring, and
cross at radius 2 (object width 5) with fine exact-binary intensity levels above
the occluder value. Both members share the center, speed, `y`, appearance,
background, and occlusion band; their directions are `+1` and `-1`. The band is
centered on the group center with half-width `ceil(speed + 2)`, which covers the
object completely at the last two history frames and at `t = +1`. Boundary-safe
centers ensure every unoccluded position remains inside the image with no
clipping, wrap, reflection, or bounce. The non-integer general speeds prevent
linear SYN-03 members from matching B1's integer-slope SYN-01 trajectories or
B1's quadratic SYN-02 trajectories.

Each general group has one member moving leftward and one moving rightward.
Different groups vary center, speed, `y`, style, and band position, while the
two members of one group share all group-level style and occlusion parameters.
The fixed example is not mixed into `iter_groups` or `build_full_split_rows`.

### Observed frames, audit frames, and model visibility

`OcclusionSample.frames`, `frame(index)`, `long_history`, `short_history`, and
`target` all contain the observed occlusion-masked sequence. These are the only
pixel inputs a model may use. `unoccluded_frames`, `unoccluded_frame(index)`,
`unoccluded_long_history`, `unoccluded_short_history`, and `unoccluded_target`
are explicitly audit-only references; they are not model input and are not used
for A4 hashes. The two members can have different unoccluded pixels while their
observed last-two history frames are byte-identical because no object centroid
is visible through the opaque band. Trajectory keys use the true unoccluded
positions or the unoccluded render, never the occluded centroid.

`SYN-03` rows reuse the A4 split-manifest interface. Each row contains the
observed full-sequence, protected-tail, and target SHA-256 hashes from
little-endian float32 pixels. `parameters` records the mechanism, center,
speed, direction, `y`, appearance, background, object width/radius, inclusive
occlusion band, member index/weight, base/group/candidate seeds, candidate
index, unoccluded quarter-pixel trajectory, and
`model_feature_policy = "observed_pixels_only"`.

### Ownership, pair checks, and A4 combination

General SYN-03 membership is owned by the B1-v2 normalized group trajectory key:
the member keys come from unoccluded quarter-pixel `(x, y)` positions, a
SYN-03 group key sorts its two member keys, and the same fixed 1,408-bucket
ownership mapping applies. Candidate seeds use the B2-v1 seed domain; candidate
indices retry deterministically and fail explicitly after 4,096 attempts.
`trajectory_key_from_parameters` reconstructs a SYN-03 key, delegates SYN-01 and
SYN-02 rows to the frozen B1 implementation, and verifies the explicit
`trajectory_quarter_units` field. `trajectory_key_from_unoccluded_frames`
independently recovers SYN-03 geometry from unoccluded pixels.

`validate_occlusion_pairs` requires each SYN-03 `pair_id` and `group_id` to have
exactly two members in one split, member indices `{0, 1}`, weights `0.5`, one
member in each direction, and shared style/geometry/mask parameters. It also
enforces the pair-level observed-digest contract. First verify each member's true
observed pixels and hashes with `verify_split_row_pixels`; then, as a pure
manifest check and without regenerating frames, require both members to have a
present, valid `protected_tail_sha256` and identical tail digests, plus a
present, valid, and different `target_sha256`. The target comparison uses the
whole ten-frame hash, so matching individual future frames (for example the
fixed pair's `t = +1`) are allowed. Missing or malformed digests and conflicting
cross-member digests raise `OcclusionError` with the digest field name and a
message containing the `pair_id`. This check does not hardcode the fixed band
bounds for general pairs, and B1 rows continue through the original B1 logic.

`validate_cross_split_trajectories` checks each member independently across
splits. `build_full_split_rows` and `build_combined_split_rows` call the pair,
content, A4, and trajectory validators. The small B1+SYN-03 manifest combines
B1's `18` rows (`12` groups) with SYN-03's `12` rows (`6` groups) for `30` rows
and `18` groups; the test writes it once to a temporary root, reads it back,
compares every row, and verifies a second write is refused.

### Full audit

`python -B -m temporal_review.occlusion --full-audit` is the explicit full-scale
audit. It expects `1,408` SYN-03 groups and `2,816` samples, checks that all
observed full-sequence hashes are unique, recomputes SYN-03 member geometry from
actual unoccluded rendered luminance centroids, checks ownership, and reports
the three SYN-03 split-pair intersections. It then builds B1's frozen full rows
and reports cross-mechanism geometric overlaps by member trajectory key without
using dataset names as a separator. The current engineering run reports:

```text
full_audit_ok generator_version=B2-v1 groups=1408 samples=2816 unique_source_sha256=2816
SYN-03 train/dev=0 train/pilot_check=0 dev/pilot_check=0
B1 groups=2816 samples=4224
cross_mechanism_overlap=0 cross_mechanism_cross_split=0 SYN-01/SYN-02=0/0 SYN-01/SYN-03=0/0 SYN-02/SYN-03=0/0
```

The command writes no files. The ordinary unit tests remain small-scale. B1
code, renderer, A4, and A3 files are unchanged.

### Explicit comparison SVG

`python -B -m temporal_review.plot_occlusion --output <path>` exports a
self-contained two-row comparison SVG using the fixed pair's actual observed
pixels at `t = -9, -2, -1, 0, +1, +2, +10`. It marks the history/future
boundary, direction labels, and each time label outside the 64x64 image cells,
which are embedded as base64 PNG data. The command requires `--output`; without
it, no file is written. It refuses to overwrite an existing path and uses no
hardcoded default location. The checked example image is saved outside the code
directory at `../B2-v1-preview.svg` relative to this repository.

### B2 entry points

The main B2 entry points are `OcclusionMask`, `apply_occlusion`,
`generate_group(split, group_index)`, `generate_fixed_group`,
`iter_groups(split, *, limit=None)`, `build_split_rows`, `build_full_split_rows`,
`build_combined_split_rows`, `split_row_for_sample`,
`trajectory_key_from_parameters`, `trajectory_key_from_unoccluded_frames`,
`validate_occlusion_pairs`, `validate_cross_split_trajectories`,
`trajectory_intersections_from_rows`,
`cross_mechanism_trajectory_overlap`, `full_audit`, and `group_fingerprint`.
`temporal_review.plot_occlusion` provides `build_fixed_comparison_svg`,
`write_fixed_comparison_svg`, and its explicit CLI.

## B5 E1 analytic calibration

B5-v2 provides an engineering calibration of the synthetic mechanisms, not a
trained model. It uses only fixed examples and the dev split, loads one group at
a time, records each group, and never uses `pilot_check` for a decision. The
default calibration uses two dev groups per mechanism; `--all-dev` uses all 128
dev groups for SYN-01, SYN-02, and SYN-03. The fixed examples are always
included and are written to separate files from dev.

All record-producing entry points share one group/member check. Every group and
member must use the underlying `dev` split, including fixed examples. The suite
label is either `fixed` or `dev` and must match `group.fixed_example` and each
member's flag; omitting `suite` infers it from `fixed_example`, while an
explicitly conflicting or unknown suite is rejected rather than relabeled.
SYN-01 checks its single member's ownership, mechanism, group index, split,
fixed-example flag, index, and weight in the same way as the pair mechanisms.

### Analytic controls

- SYN-01 uses the B1 two-frame centroid extrapolation (`x` from frames 8 and 9,
  constant velocity) for the ten future steps. It checks the recovered positions
  against the post-hoc true positions and checks pixel MSE against the observed
  target. The pixel repaint uses the given appearance.
- SYN-02 uses the B1 three-frame second-difference acceleration recovery for each
  member, checks its positions and pixel MSE, and explicitly labels the repaint
  as an analytic oracle control with the given appearance, not a trained model.
- A regression test replaces all ten future frames with zeros or NaNs and
  confirms that SYN-01 and SYN-02 recovery positions, anchors, velocities,
  accelerations, and rendered frames are unchanged.
- SYN-03 uses only the actual observed occlusion-masked frames. Its common
  predictions use the shared observed last history frame repeated for ten
  steps (`last_frame_copy`) and an all-zero output (`zero_output`). The
  post-hoc midpoint `M = (A+B)/2` is computed from both targets and is labeled a
  mathematical reference, not a common-input prediction. Unoccluded frames,
  coordinates, and member IDs are not used to construct the common prediction;
  a regression test changes those auxiliary fields and confirms unchanged
  numerical pair results.

### Pair lower-bound identity

For each SYN-02 and SYN-03 pair, B5 checks that the group has two equal-weight
members in the same split, the last two observed frames are byte-identical in
canonical little-endian float32 bytes, an early-history frame differs
numerically, and the entire ten-frame future differs. Before these pair checks,
every observed member frame array must have the protocol shape (20 frames of
64x64 float32 values) and contain only finite pixels; SYN-01 member controls
apply the same shape/finite validation. SYN-03 uses only its observed occluded
frames and never reads the audit-only unoccluded truth. It then uses float64 MSE
averaged equally over all ten steps, the channel, and all 64x64 pixels:

```text
(MSE(Z,A) + MSE(Z,B)) / 2 = MSE(Z,M) + MSE(A,B) / 4
M = (A+B)/2
lower bound = MSE(A,B) / 4
```

A pair must have a single common prediction Z; target-specific outputs A and B
are rejected even if each apparent per-member error is zero. Every pair's
whole-ten-step lower bound must be positive, while individual prediction steps
may legitimately have a zero lower bound (for example, SYN-03's fully occluded
`t = +1`). The identity is verified stepwise and over the whole sequence at an
absolute residual tolerance of `1e-10`. The midpoint reaches the lower bound;
the midpoint is target-dependent and is not a model. The identity is scoped to
identical suffixes, deterministic common predictions, and equal-weight pair
targets, and is not a general lower bound for arbitrary video prediction.

### Failure controls

`e1_failures.csv` contains separately labeled rejected cases, never mixed into
the normal tables: target-specific future-read A/B outputs (apparent error zero
but outputs differ), last-frame tampering, identical targets, pair misalignment,
non-equal weights, a missing member, wrong shape, and NaN. The future-read cases
also report their positive lower bound and apparent-zero errors. A hand scalar
case `A=0, B=1, Z=0` is tested independently for lower bound `0.25` and average
error `0.5`; the midpoint value `0.5` reaches the bound.

The unit regression suite uses the real record-producing APIs to verify that
invalid inputs are rejected: a fixed SYN-01 group and member relabeled to
`pilot_check`, a SYN-01 member with a foreign `group_id`, explicit suite
conflicts on SYN-01/SYN-02 calls, NaN or infinite observed pixels, a NaN that
must not masquerade as an early-history difference, and a negative-zero byte
change in the two protected frames. The latter is numerically equal to `+0.0`
but fails the canonical float32 byte check and is reported as a byte regression,
not a visible-value difference.

### Evidence output

`python -B -m temporal_review.calibration --output <new-directory>` runs the
default fixed examples plus two dev groups per mechanism. Adding `--all-dev`
runs all 128 dev groups per mechanism with the fixed examples. The command
writes only to an explicitly specified new directory and refuses an existing
path. The checked full-dev evidence is at `../B5-v2-evidence` (relative to this
repository), with stage `E1-B5-v2`.
That run has `128` dev groups per mechanism, `11,610` per-step rows, `1,161`
whole-sequence summary rows, maximum pair-identity residual
`6.939e-18`, all normal controls passing, and all `9` listed failure controls
rejected. The output contains:

- `e1_steps_fixed.csv` and `e1_steps_dev.csv`: per-group, per-member/pair,
  per-prediction-step normal records.
- `e1_summary_fixed.csv` and `e1_summary_dev.csv`: whole-sequence normal results.
- `e1_failures.csv`: rejected failure controls, separate from normal results.
- `check_table.md`: concise normal check table with fixed and dev separated. Its
  `zero-bound group-steps` column counts each `(suite, mechanism, group_id,
  prediction_step)` once after confirming all three pair methods report the
  same lower bound. `zero-bound method rows` is a separately labeled count of
  per-method CSV rows; SYN-01 has no pair lower bounds and is shown as `N/A`.
  In the checked full-dev run SYN-03 has `1` fixed and `179` dev zero-bound
  group-steps, corresponding to `3` and `537` method rows.
- `e1_calibration.svg`: one labeled, self-contained SVG comparing correct
  common-prediction controls with the target-specific future-read violation.
  Numeric values and decisions sit in a fixed right-hand column, and the figure
  note separately identifies the post-hoc midpoint as using both future targets
  and serving only as a post-hoc mathematical reference.
- `run_metadata.json`: stage, tolerances, group counts, stages, maximum residual,
  maximum position/pixel errors, pass decisions, and generator versions.

CSV rows preserve mechanism, split, suite, group/pair/member identifiers,
generator version, method, prediction step, error, lower bound, residual,
decision, and source/protected-tail/target pixel hashes. Raw pixel hashes come
from the observed frames (for SYN-03, the occlusion-masked observed frames).
Fixed and dev files are separate, and failure rows are separate. The output is
an engineering calibration, not a training result or a new benchmark score.

### B5 entry points

`temporal_review.calibration` provides `CalibrationError`,
`LowerBoundComponents`, `lower_bound_components`, `validate_common_prediction`,
`evaluate_common_pair`, `validate_pair_group`, `pair_lower_bound_records`,
`member_analytic_records`, `resolve_dev_limit`, `run_calibration`,
`build_failure_examples`, `write_evidence`, and the explicit CLI.
`temporal_review.plot_calibration` provides `build_calibration_svg`. The stage
uses the frozen B1-v2/B2-v1 generators and does not modify their sampling,
pixels, splits, versions, or plotting.

## B3 Moving MNIST public access, verification, and sealing

B3 adds public Moving MNIST access, MNIST-train source-pool isolation, a custom
two-digit protocol, A4 manifests, and engineering tests. B3 v3 hardens the
first-seal resume/verification path; B3 v2 verification and the v1 seed,
source-pool, trajectory, sampling-parameter, and real-sample definitions are
preserved. It does not add KTH, model code, training, GPU work, formal-test
evaluation, or a model result.

### Data sources and sealed author test file

The author's Moving MNIST page is
`https://www.cs.toronto.edu/~nitish/unsupervised_video/` and the standard test
file is
`https://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy`
(20 x 10,000 x 64 x 64; the author page lists about 782 MB, while the B3-v1
recorded expected length is 819,200,096 bytes). That length is treated as
pending full-transfer verification. `fetch --include-author-test` is the only
path that streams this file. It verifies complete transfer length and SHA-256
and records source/bytes as a seal without claiming an external digest
authority. The B3 code never decodes, reads the NPY header, browses, slices,
evaluates, or uses the author test file for train/dev, and
`read_author_test_sequences` deliberately raises a sealed-access error before
E4 freeze. The train/dev path never consults the file: its absence, an
incomplete file, or an undecodable fake at that path does not change any
generated sample.

`fetch` refuses missing, empty, truncated, 1-byte, length-mismatched, or
sealed-digest-conflicting author files. A partial HTTP response is never
committed as complete. Downloaded bytes are length/hash-validated before the
final file is committed; a failed transfer leaves its locatable partial/error
state. A sealed baseline that later changes is a conflict and is not overwritten
with a new hash. Non-conflicting refreshes measure the current bytes, update the
manifest, and preserve prior snapshots in `history`.

B3 v3 distinguishes a first seal with no trusted digest from reuse with a known
digest. On a first author download with no trusted MD5/SHA-256, an old `.part`
is never reused and an equal-length local file is not promoted or declared
source-verified. The download starts from zero in an independent temporary
file, requires a complete HTTP 200 response with a trusted `Content-Length`,
requires the received byte count to match both that length and the expected
length, validates, and only then installs. Failure preserves the old `.part`
and the unsealed state; the old prefix can never enter the new object. A
complete local equal-length file without a verified transfer is reported as
`complete_unverified`, not sealed. A first successful verified complete
transfer records a locally computed SHA-256 as `locally_computed_first_digest`
with `seal_method = verified_complete_transfer` and
`sha256_externally_verified = false`; this is local transfer/byte verification,
not publisher digest authentication.

When a trusted MD5/SHA-256 is already available (for example, from a sealed
baseline), existing `download_url` resume capability is retained. A 206
response is accepted only for the matching offset/total and its actual received
byte count must equal `Content-Length` when present and `end - start + 1` in all
cases, including when `Content-Length` is absent. Wrong starts/totals, body
length mismatches, digest mismatches, or failed retries never promote a bad
file on that attempt or a later one; failure keeps the prior partial and final
state. Synthetic offline fixtures cover the no-digest first-seal cases, full
HTTP 200 completion, trusted-digest resume, failed/retry behavior, and sealed
equal-length replacement.

MNIST train images and labels are the only source material for the local
protocol. They are acquired explicitly from the public mirror in the Torchvision
MNIST source,
`https://ossci-datasets.s3.amazonaws.com/mnist/`, using
`train-images-idx3-ubyte.gz` and `train-labels-idx1-ubyte.gz`; MNIST test images
are not used. The expected compressed MD5s are
`f68b3c2dcbeaaa9fbdd348bbdeb94873` and
`d53e105ee54ea40749a09fcbcd1e9432`.
IDX validation checks the magic number, 60,000 count, 28 x 28 dimensions, exact
payload length, label range, gzip integrity, and no trailing bytes. Existing
files are hashed and reused; a mismatch is rejected rather than overwritten.
Licenses were not retrieved from the source/license pages and are reported as
unverified. No dataset is committed to the code tree or uploaded.

### Source pools, digits, and trajectory isolation

Raw check digits are assigned to train or dev by a stable digest of their actual
784-byte pixel payload:
`SHA-256(B3-v1-source-pool|source-pool|pixel_digest)[0] % 5 == 0` means dev,
otherwise train. The same pixel image at multiple MNIST indices is grouped under
one pixel digest, so all its indices stay in the same split; the canonical index
and all source indices are recorded. A per-split, per-digit pool is then built.
The MNIST training file has 60,000 rows; duplicate payloads are grouped. The
unit fixtures deliberately include a duplicate image at two indices so this
path is exercised.

After source pools are fixed, each requested sample gets a stable seed from
`B3-v1|sample|split|index` and deterministic candidates from
`B3-v1|candidate|split|index|candidate`. Digit-combination ownership uses the
sorted two-digit key and a stable SHA-256 bucket. Rounded trajectory ownership
uses the sorted pair of the two 20-frame rounded anchor sequences and a stable
SHA-256 bucket. A candidate is accepted only when the split owns the source
pools, the digit combination, and the trajectory key. Thus source, combination,
and trajectory sets do not cross train/dev, including under order changes,
batches, prefixes, or limits. No random split is made after videos exist.

### B3 v2 verification

`verify` uses the outer row `split` and the strict integer
`parameters.sample_index` as its entry, never row position. For each outer
split it reads the sequence file, requires each index to be unique and complete
from `0` to `N-1`, and calls the frozen `generate_sample` for that outer split
and index. The regenerated `split_row_for_sample`-derived row is compared exactly
with the recorded row, including types and all nested fields: seeds/candidates,
generator/preprocessing versions, source indices/digests/labels, source-pool and
source-image ownership, digit labels/combo key, trajectory start/velocity,
rounded path, trajectory key/owner, frame/target IDs, and hashes. The retained
direct-rebuild path then checks every recorded frame and the full/source/last-two/
target hashes. Isolation statistics are computed from verified/generated samples,
not from mutable row fields. Row reordering is legal; outer-split swaps,
ownership changes, seed/version changes, trajectory edits, and other field
changes are rejected with the sample and field identified. An exception never
silently rewrites the input.

### Local custom protocol

The protocol is explicitly local and is not the author's original training
distribution. Two source digits, each a 28 x 28 MNIST training image, move on a
64 x 64 zero-background canvas for 20 frames at times `t = -9 ... +10`;
`origin = 9` and the predicted interval is the last ten frames. Start positions
at `t = 0` and per-frame velocities are represented in quarter-pixel units.
Continuous positions use `x(t) = x0 + vx * t` and `y(t) = y0 + vy * t`; the
rounded anchor is `floor(quarter_units / 4 + 0.5)` (half upward). Both rounded
28 x 28 anchors must lie in `[0, 36]` for all 20 frames; invalid candidates are
retried rather than clipped or bounced, and the two trajectories must differ.
Each source is normalized by `uint8 / 255.0`, the digits are composited by
pixelwise maximum (so overlap is allowed), and the result is little-endian
float32 `[20,1,64,64]`. Each sample records its two source-image IDs/digest
SHA-256 values, labels, trajectory start/velocity/rounded positions, sample and
candidate seeds, generator version, preprocessing version, source-file hashes,
and the protocol parameters.

Each video yields one A4 row per prediction origin with `dataset =
moving_mnist_local_protocol`, `origin = 9`, `frame_ids = [0..9]`,
`target_ids = [10..19]`, `fps = 1.0`, source/protected-tail/target pixel hashes,
and the full parameter record. `frame_ids 0..9` is the long input, `8..9` is the
short input, and both predict the same `10..19` target. The default B3 evidence
command generates 8 train and 8 dev videos, with source-example PNGs and one A4
row each. The generated sequence files are float32 `.npy` arrays with shape
`[N,20,1,64,64]`.

### B3 evidence and commands

A generated evidence directory contains the A4 manifest at
`data/derived/split.jsonl`, the train/dev sequence files, source-example PNGs
and CSV, raw and source-pool manifests, and isolation/generation reports. The
raw manifest records each source file's role, source page, actual URL, bytes,
locally computed SHA-256, acquisition time, expected length/status, unverified
license, and the author file's seal/non-seal state. The author test file is
never decoded; its entry is separately marked as `author_test_only`. Raw files
may be supplied through an explicit `--raw-root`; the code tree contains no
dataset.

```text
python -B -m temporal_review.moving_mnist fetch --raw-root <raw-root>
python -B -m temporal_review.moving_mnist fetch --raw-root <raw-root> --include-author-test
python -B -m temporal_review.moving_mnist check-raw --raw-root <raw-root>
python -B -m temporal_review.moving_mnist generate --raw-root <raw-root> --output <new-evidence-directory> --config configs/pilot.toml
python -B -m temporal_review.moving_mnist verify --raw-root <raw-root> --output <new-evidence-directory> --config configs/pilot.toml
```

`fetch` is the only command that may use the network and is an explicit public
download; `check-raw` is offline validation; `generate` uses only existing raw
files and writes only a new evidence directory; `verify` writes nothing. The
code's B3 entry points are in `temporal_review/moving_mnist.py` and
`temporal_review/mnist_io.py`; tests are in `tests/test_moving_mnist.py`.
The IDX, `.npy` float32, and author axis-order fixture helpers are
standard-library only. The author test file's `.npy` is never read by the
float32 sequence reader.

## B4 KTH public-data access, verification, and sealing

B4 adds KTH action-data access, the official subject partition, a derived
video-prediction window protocol, isolated real AVI decoding, A4-compatible
rows, and independent raw-to-manifest verification. It does not add a model,
training, GPU work, B6, evaluation, or a KTH action-recognition benchmark
result. The sealed test subjects are never decoded, frame-extracted, or
written to A4. This repository's windows are a derived engineering protocol,
not the original KTH action-recognition evaluation.

### Official source, license, and subject partition

The official KTH page is `https://www.csc.kth.se/cvap/actions/` and the
official 1-based closed segment table is
`https://www.csc.kth.se/cvap/actions/00sequences.txt`. The database is
available for non-commercial use; cite Christian Schuldt, Ivan Laptev and
Barbara Caputo, *Recognizing Human Actions: A Local SVM Approach*, Proc. ICPR
2004, Cambridge, UK. B4 records the official page, table URL, license
statement, and citation in `configs/kth_subjects.json` and in every A4 row's
parameters. The official page describes 25 subjects, 6 actions, 4 scenarios,
2391 sequences, 25 fps, and 160 x 120 frames.

`configs/kth_subjects.json` is a strict `kth-subjects-v1` partition:

| Split | Official people |
| --- | --- |
| train | `11, 12, 13, 14, 15, 16, 17, 18` |
| dev | `19, 20, 21, 23, 24, 25, 01, 04` |
| sealed test | `22, 02, 03, 05, 06, 07, 08, 09, 10` |

All 25 people must appear exactly once, with no swapped ownership, missing
person, duplicate person, or alternate split labels. The loader validates the
JSON schema, exact per-split order, complete 25-person ownership, and (when
present) the official table header. The table parser requires 600 unique
person/action/scenario rows (25 x 6 x 4) and 2391 segments. It reports, rather
than silently repairs, the official anomalies: 1 `*missing*` media row, 9
overlapping segment pairs, 0 reversed segments, and 964 gaps between annotated
segments.

The sealed test people `22, 02, 03, 05, 06, 07, 08, 09, 10` are metadata only:
official subject list, filenames, and segment metadata may be recorded, but no
test video is decoded, frame-extracted, evaluated, or written to A4. A4 rows
contain only `train` and `dev`; `pilot_check` is never used. The sealed
metadata file and the archive extraction report record test member names, but
test members are never opened for extraction.

### Derived window protocol and preprocessing

The table's `start-end` intervals are 1-based closed. B4 records both the
original 1-based closed interval and the converted 0-based half-open interval;
conversion is exact and is not inferred from file length. For each annotated
segment, a valid window must contain 20 consecutive frames, start at that
segment's start frame, and advance by a stride of 20. A window may not cross a
segment boundary. A 19-frame segment yields no window, a 20-frame segment
yields one, and a 21-frame segment yields one window with one unused annotated
frame; the skip reason and leftover count are recorded. There is no silent
truncation and no synthetic replacement for a missing sample.

The fixed preprocessing is:

1. Decode the native KTH AVI at 25 fps, 160 x 120, with the isolated pinned
   `imageio-ffmpeg==0.8.2` and its bundled FFmpeg `9.0.2-essentials_build`
   using `pix_fmt=gray`, 8 bits per pixel. No frame interpolation is used.
2. Convert grayscale bytes to area-overlap weights and resize 160 x 120 to
   64 x 48 (`kth-gray-area-v1`, fixed implementation in
   `temporal_review/kth.py`).
3. Pad 8 zero rows above and 8 zero rows below, giving 64 x 64.
4. Normalize to little-endian float32 in [0, 1] and assemble
   `[20, 1, 64, 64]`.

For a window starting at absolute 0-based video frame `s`, the A4 origin is
`s + 9`; `frame_ids` are the long input `s..s+9`, the short input is the last
two of that input (`s+8..s+9`), and the target is `s+10..s+19`. Absolute video
frame numbers are retained everywhere. A4's `source_sha256` is the full
20-frame pixel hash, `protected_tail_sha256` is the last-two-frame hash, and
`target_sha256` is the ten-frame target hash; the source AVI SHA-256 is kept
separately in `parameters.source_file_sha256`. A full annotated-segment
pixel hash is also recorded in `parameters.segment_sha256` and reported
across splits. `subject_id` and `group_id` are person-level, `source_id`
identifies the source video, and `sample_id` uniquely identifies video,
segment, and window start.

### Isolated dependencies and explicit acquisition

Real KTH decoding and HTTPS fetching are explicit and separate from offline
generation:

```powershell
# One-time isolated environment; do not install into the system interpreter.
py -3.12 -m venv .venv-kth
.\.venv-kth\Scripts\python.exe -m pip install -r requirements-kth.txt

# KTH's server certificate chain needs a trusted CA bundle in this environment.
# certifi is installed in the isolated environment; this is not a TLS bypass.
$ca = ".\.venv-kth\Lib\site-packages\certifi\cacert.pem"

# Explicit official HTTPS downloads. No command below runs automatically.
.\.venv-kth\Scripts\python.exe -B -m temporal_review.kth fetch-table --raw-root <raw-root> --ca-bundle $ca
.\.venv-kth\Scripts\python.exe -B -m temporal_review.kth fetch-action --raw-root <raw-root> --action boxing --ca-bundle $ca

# Extract only selected train/dev members after explicit validation.
.\.venv-kth\Scripts\python.exe -B -m temporal_review.kth extract-action `
  --raw-root <raw-root> --action boxing --subjects configs/kth_subjects.json `
  --source-key person11_boxing_d1 --source-key person12_boxing_d1 `
  --source-key person19_boxing_d1 --source-key person20_boxing_d1
```

`fetch-table` and `fetch-action` are the only B4 commands that may use the
network. They require explicit URLs (the official HTTPS page/table/archive),
record the URL, actual byte count, locally computed SHA-256, download time,
license, and citation in `<raw-root>/kth_acquisition.json`, and never overwrite
an existing file. The KTH page publishes no SHA-256 digest, so the recorded
SHA-256 is a local first-seen digest, not a publisher signature. The full
archive is downloaded and its central-directory member names, relative paths,
types, and duplicates are validated. Only selected train/dev members are
extracted; selected members' ZIP CRCs are checked during extraction, and
existing extracted files are reused only when their SHA-256 matches the
archive member. A partially downloaded archive is never used. The sealed test
members are recorded as `sealed_test_members` and are never extracted.

The B4-v1 acquisition used the official table (38,292 bytes, SHA-256
`4a1287ee0318ea6662c74fe66d4cfdadeb627996d1c34ac2fed38e628ab1eb4b`) and the
official `boxing.zip` (194,498,294 bytes, SHA-256
`09437744bd760b3ba628d0315d12e2b6a7f86f5fbd41a316583bb4e3d5f09f20`,
100 AVI members: 25 persons x 4 scenarios, 36 of them sealed test). The
engineering evidence uses four of those members: `person11_boxing_d1`,
`person12_boxing_d1`, `person19_boxing_d1`, and `person20_boxing_d1`, two
train and two dev people. No test AVI was extracted. Raw KTH files live outside
the code tree and are supplied through `<raw-root>`; the code tree contains no
dataset, cache, environment, logs, or machine paths.

### Offline generation, evidence, and verification

```powershell
.\.venv-kth\Scripts\python.exe -B -m temporal_review.kth generate `
  --raw-root <raw-root> --output <new-evidence-directory> `
  --config configs/pilot.toml --subjects configs/kth_subjects.json `
  --action boxing --source-key person11_boxing_d1 `
  --source-key person12_boxing_d1 --source-key person19_boxing_d1 `
  --source-key person20_boxing_d1

.\.venv-kth\Scripts\python.exe -B -m temporal_review.kth verify `
  --raw-root <raw-root> --output <new-evidence-directory> `
  --config configs/pilot.toml --subjects configs/kth_subjects.json
```

`generate` is offline: it decodes only existing extracted train/dev videos,
writes a new dedicated evidence directory, and refuses an existing output path.
It writes the A4 manifest at `data/derived/split.jsonl`, float32 sequences at
`sequences/train_sequences.npy` and `sequences/dev_sequences.npy` with shape
`[N,20,1,64,64]`, source and table reports, sealed test metadata, its selection
record, and (for the real run) the raw acquisition record. No other task's
`split.jsonl` is reused. `verify` independently re-decodes the raw train/dev
AVIs, reconstructs the expected windows and sample set from the official
table, official subject config, and fixed window/preprocessing rules, then
compares every row field, full/last-two/target hash, stored pixel, and source
file SHA. It does not accept a manifest-internal-only check. It also reports
per-split people, videos, segments, windows, action coverage, and cross-split
intersections of people, source-file SHA-256 values, full-window SHA-256
values, and full-segment SHA-256 values.

The B4-v1 engineering evidence generated 75 real windows: train 42 windows
from persons `11` and `12` (2 videos, 8 segments), dev 33 windows from
persons `19` and `20` (2 videos, 8 segments), all boxing scenario `d1`.
Cross-split intersections were 0 for people, source files, full windows, and
full segments. The table anomaly report retained all 600 rows and 2391
segments and reported 1 missing-media row, 9 overlaps, and 964 gaps. The
independent verification passed with 75 rows and 0 test rows. These are
engineering samples, not model results. The synthetic offline fixture used by
the tests generates 16 labeled `synthetic_fixture` windows (8 train, 8 dev)
from two people per split and never references real KTH data.

B4's source is `temporal_review/kth.py` and `temporal_review/kth_io.py`; the
subject config is `configs/kth_subjects.json`, dependencies are pinned in
`requirements-kth.txt`, and tests are in `tests/test_kth.py`. Missing real
videos, out-of-range segments, 19/20/21-frame boundaries, short/long-window
alignment, bad frames, test-person rejection before a decoder is opened, and
archive path/type/duplicate/test-extraction cases are reported or rejected
rather than silently repaired.

### B4 v2 source and person revalidation

B4 v2 is a remediation of B4 v1 on the same four train/dev videos
(`person11_boxing_d1`, `person12_boxing_d1`, `person19_boxing_d1`,
`person20_boxing_d1`), the same official table and subject configuration, the
same window/preprocessing rules, and the same 42+33 A4 rows. It preserves the
B4 v1 evidence and adds the following checks.

1. **Trusted ownership at every real entry point.** The low-level
   `temporal_review.kth_io.extract_action_archive` now requires the complete exact official
   25-person 8/8/9 mapping and the exact official table header *before* opening
   the archive's central directory or any member. A swapped `02`/`11` mapping
   with the same total counts is rejected before member reads. The member
   opener is instrumented in the tests to prove zero `ZipFile.open` calls under
   both the normal test-only case and the swapped mapping. `build_real_catalog`,
   generation, verification, fixture loading, sealed-test metadata, reporting,
   and sample iteration all revalidate the immutable official partition rather
   than trusting a caller's mutable split labels.
2. **Source identity independent of the current filename.** Real generation and
   verification require `<raw-root>/kth_acquisition.json`. Before decoding, each
   selected key is checked against the original local extraction record bound
   to the action archive SHA-256: table SHA-256/length, archive SHA-256/length,
   filename, ZIP member name, person/action/scenario, split, extracted byte
   length, extracted SHA-256, and the `extracted=True` or `reused=True`
   evidence flag. The current extracted file must have exactly that length and
   SHA-256. Training/development file swaps, one-byte changes, wrong member
   bindings, missing manifests, and changed table bytes all fail before the
   decoder is called. No current filename or delivery `source_manifest.json`
   is used to rewrite the baseline. The acquisition record is read from the
   raw tree; it is never created or repaired by generation or verification.
   A trusted archive digest already recorded by the explicit fetch step may be
   supplied to extraction, so the extractor need not hash the complete archive
   (which contains sealed test members) by default.
3. **Complete explicit source-key selection.** Explicit `source_keys` must be a
   non-empty list/tuple of unique strings; every key must exist in the official
   table, match the selected actions, map to a trusted official train/dev
   person, and have a matching trusted acquisition member plus current file.
   Missing requested keys, duplicate keys, unknown keys, action conflicts,
   sealed-test people, empty selections, and wrong container types are rejected
   rather than filtered away. Requested sets must equal the set actually built.
   A valid subset is allowed; no unselected action/person/scenario must be
   acquired. Reordered explicit keys and reordered A4 rows remain valid.
4. **Partial action inventories are explicit, not full success.** With no
   explicit `source_keys`, the catalog inventories all official train/dev rows
   for the selected actions, retains every missing key and reason, and computes
   `coverage` with `expected`, `available`, `missing`, and
   `action_inventory_complete`. A partial inventory can generate/verify its
   available windows, but the verification result is `success=false`; only an
   explicit, fully available requested set is `success=true`. B4-v2's own
   evidence keeps the explicit four-key selection, so it verifies those 75
   windows as complete while its report truthfully marks the wider boxing
   train/dev action inventory as partial (4 available of 64 expected).

The B4-v2 test suite retains the original 184 tests and adds seven B4-v2
regression tests, for 191 total. The B4-v2 real verification output includes
the coverage object; the explicit four-key selection is complete, the boxing
action inventory is not, and the A4/sequence data remain byte-identical to the
B4-v1 75-window evidence (4 people, 16 segments, 42+33 windows, 1,500 window
frames). The B4-v2 evidence directory reuses those verified files and adds the
v2 verification, positive/negative results, baseline digest comparison,
commands, and change note. No sealed-test video is extracted; no test ZIP member is opened,
decompressed, or decoded by B4-v2 generation, verification, or tests. The
recorded acquisition archive digest is used. No network, Git, model, training,
GPU, B6, or formal evaluation is used. B4 v2 remains limited to the acquired boxing d1
train/dev material.

## B6 offline split and coverage audit

Run from the repository root after preparing the B3 and B4 engineering
samples above. Use the Python environment with the KTH decoder installed.
The raw root contains `moving_mnist/` and `kth/`. The two evidence roots
each contain `data/derived/split.jsonl` and `sequences/`. Retain the
acquisition records and the original KTH archive. Use a new output directory.

```powershell
$env:B6_RAW_ROOT = '<absolute raw root>'
$env:B6_MOVING_EVIDENCE = '<absolute Moving MNIST evidence root>'
$env:B6_KTH_EVIDENCE = '<absolute KTH evidence root>'
$python = (Get-Command python).Source
& $python -B -m unittest discover -s tools/split_audit -p test_audit_splits.py -v
& $python -B tools/split_audit/audit_splits.py `
  --code-root (Get-Location).Path --raw-root $env:B6_RAW_ROOT `
  --moving-mnist-evidence $env:B6_MOVING_EVIDENCE `
  --kth-evidence $env:B6_KTH_EVIDENCE `
  --output '<new audit directory>' --verify-python $python
```

The test command runs 17 fixture tests without data. Setting all three
variables also runs five report integration tests. Those tests simulate
verifier responses. Run the audit command for both real upstream checks.
The audit runs offline, records verifier status, and writes coverage,
sample indexes, and intersections. A failed required check returns nonzero.
Read `audit_report.json` and `audit_summary.md` before using the tables.

The reference scope is eight generated videos per split for Moving MNIST
and four KTH boxing d1 sources (people 11, 12, 19 and 20). The audit
distinguishes recorded file metadata from verified contents. It leaves
official test contents unchecked. A pass covers these engineering samples
only. Expanded training and development lists require a new audit against
their own expected source sets and window counts.

## C1 v1 CPU prediction baselines

C1 v1 adds three CPU-only synthetic-fixture baselines in
`temporal_review/baselines.py`. It is a small engineering baseline stage, not
a model stage. It does not implement C2/C3, train a model, use a GPU, download
data, change B1/B2/B3/B4/B5/B6 generators, run the formal test split, run
`pilot_check`, or create A4 run/perturbation/formal-metric records. The
task-declared base commit is
`d956ee55f44494d8fe7832534f724246fcc93cab`; Git was not used and that commit
was not independently verified by C1.

### Interface and invariants

All prediction functions accept history `X` with shape `[B,T,1,64,64]`,
`dtype` float32, `T` in `{2,10}`, finite pixels in `[0,1]`, and return
`[B,10,1,64,64]` float32 values in `[0,1]` without mutating `X`. Prediction
APIs never receive a target. `score_predictions(predictions, targets)` is the
only function that reads targets and returns per-sample, per-step full-image
MSE and MAE arrays of shape `[B,10]`:

```python
from temporal_review.baselines import (
    BaselineError,
    DEFAULT_FLOW_CONFIG,
    LINEAR_REFERENCE_INFO,
    validate_history_batch,
    predict_last_frame_copy,
    predict_linear_syn01_reference,
    predict_two_frame_horn_schunck,
    estimate_horn_schunck_flow,
    warp_frame_bilinear,
    score_predictions,
)
```

The short context uses history frames `8..9`; the long context uses `0..9`;
the target is always `10..19`. The two-frame methods ignore frames `0..7` and
produce the same prediction for the same final two frames regardless of the
context length.

### Last-frame copy

`predict_last_frame_copy(X)` repeats the final history frame for all ten steps.
Every predicted step is pixel-exactly the final history frame. It uses history
only. The C1 tests independently recompute its per-step MSE/MAE from individual
pixels.

### SYN-01 analytic linear reference

`predict_linear_syn01_reference(X, appearance, *, return_diagnostics=False)`
is a **SYN-01-only analytic reference**. It uses only the final two history
frames and the known B1 `Appearance`:

- B1 `centroid_x` on frames `T-2` and `T-1` recovers `x(-1)`, `x(0)` and a
  constant velocity from pixels;
- B1 `centroid_y` on the final frame recovers integer `y`;
- B1 `render_sequence` repaints ten recovered positions.

It does not receive or read future frames, future positions, or a supplied
velocity. Its extra-information parameter is the true B1 Appearance
(`shape`, `radius`, `intensity`). Its scene assumptions are exactly SYN-01:
one clean symmetric object, integer y, constant velocity, no occlusion, noise,
clipping, reflection, or wrap, inside the 64x64 frame. It is **not** a general
pixel baseline and is not included in the pixel-only ranking; it must not be
applied as if valid to SYN-02 acceleration ambiguity, occlusion, Moving MNIST,
or KTH. It restores fixed and dev SYN-01 targets pixel-exactly in the checked
validation.

### Two-frame Horn-Schunck optical flow

`predict_two_frame_horn_schunck(X, *, config=DEFAULT_FLOW_CONFIG)` uses only
the last two history frames. It estimates dense flow once per sample and
directly extrapolates the final history frame for each step; it never reads a
target, future frame, generator position, or supplied velocity. The named
algorithm and fixed contract are:

| Parameter | Fixed value |
| --- | --- |
| algorithm | Horn-Schunck, multi-scale |
| pyramid | 3 levels; 5-tap binomial `[1,4,6,4,1]/16` filter, decimate by 2 |
| iterations | 50 per level |
| alpha | 0.5 |
| smoothing | 5x5 normalized box filter, edge replicate |
| flow direction | `u` column/right, `v` row/down |
| flow unit | pixels per frame |
| grayscale | float32 `[0,1]` as supplied, no gamma/rescale |
| interpolation | bilinear |
| boundary fill | replicate/clamp |
| extrapolation | step `k=1..10` samples the last history frame at `(x-k*u, y-k*v)`, direct and non-recursive |
| future use | none |

`estimate_horn_schunck_flow(previous, current)` exposes the dense flow field.
`warp_frame_bilinear(frame, flow_u, flow_v, *, step=1, border="replicate")`
exposes the fixed sampling rule and is separately tested with known right,
left, up, down, and two-step flow fields. A positive `u` moves content right;
a positive `v` moves content down. The known-field peak checks, the
replicate-only boundary check, and the constant/static zero-flow check are all
explicit in the unit tests and validation metadata.

### Files and commands

C1 v1 adds:

- `temporal_review/baselines.py` — prediction APIs, flow implementation,
  analytic reference, scoring, and frozen contracts.
- `tests/test_baselines.py` — 14 C1 tests.
- `tools/c1_validate.py` — small B1 fixed/dev validation run and CSV/metadata
  writer.
- `requirements-baselines.txt` — `numpy==2.3.5` pin for a clean isolated C1
  environment.

The checked run used the existing runtime interpreter 3.12.14 and its already
present `numpy==2.3.5`; no install or system-environment change was made. The
copied repository `.python-version` remains `3.12.16`. The B1 generator, copy
formula, and analytic-reference formulas are standard-library-only, but the
`temporal_review.baselines` module imports numpy for the optical-flow method
and raises an explicit dependency error rather than switching algorithms if it
is missing.

```text
python -B -m unittest tests.test_baselines -v
python -B -m unittest tests.test_synthetic -v
python -B -m temporal_review.synthetic --split dev --limit 2
python -B tools/c1_validate.py --output <new-C1-evidence-directory> --dev-limit 4
```

The checked C1 evidence run used `--dev-limit 4` and wrote only a new
`C1-v1-evidence` directory. It produced 7 samples and 380 per-step rows:
fixed SYN-01, dev SYN-01 groups `g000000..g000003`, and the fixed SYN-02 pair,
each at contexts `T=2` and `T=10`. The C1 tests (14) and B1 generator tests
(25) passed. The remaining 166 retained A/B tests and the retained B6 audit
were not rerun in the C1 round.

### C1 evidence and limitations

The C1 evidence directory contains:

- `c1_baselines_per_step.csv` — per-sample, per-method, per-context,
  per-prediction-step rows with mechanism, suite, split, group/sample/source
  IDs, method class, pixel-only flag, extra-info flag, context length,
  prediction step, target frame ID, MSE, MAE, per-step pixel equality (`exact_match_target`), source/target/
  last-two/prediction hashes, and the frozen method/sample parameters.
The prediction hash covers all ten steps. Sequence equality requires all ten flags.
- `c1_validation_metadata.json` — environment, commands, sample metadata,
  flow diagnostics, ambiguity/static/boundary/known-field checks, limitations,
  and explicit `not_a4_record`, no-training, no-formal-test, no-pilot_check,
  no-perturbation and no-run_id flags.
- `c1_summary.md` — scope, contracts, descriptive pixel-only means, separated
  analytic-reference checks, flow diagnostics, and limitations.
- test and generator-smoke logs from the checked run.

The C1 run records the SYN-02 fixed pair's identical last-two-frame
ambiguity: both two-frame methods produce identical predictions for two members
with different targets. It also records an honest flow failure on a dev
SYN-01 fixture with true displacement +2 where Horn-Schunck's object-mean
estimate is far below +2. These are engineering observations, not a ranking.
The linear reference is reported separately from the pixel-only methods and is
not compared in a general baseline ranking. No formal-test performance, model
training, GPU work, perturbation, or paper result is claimed.

## C2 v2 ConvLSTM and targeted trainer repair

C2 v2 starts from the C2-v1 code baseline and keeps the single-layer PyTorch
ConvLSTM model unchanged. It is a targeted trainer repair on a fixed two-sample
B1 SYN-01 **train** batch plus a fixed dev sample, not a C3 perturbation, C4
pilot, formal-test, or paper result. It declares upstream commit
`292c0472d2d3f503aa933e7b07dd0773dcde9423`; Git was not used for the C2 work.
Of the 40 C2-v1 technical files, only `temporal_review/trainer.py`,
`tests/test_trainer.py`, `tools/c2_validate.py`, this README and
`requirements-training.txt` are edited; the model and the other 35 files are
byte-identical.

### Model contract

`temporal_review/convlstm.py` implements one ConvLSTM layer:

- input one channel, 64x64, float32 in `[0,1]`, history T in `{2,10}`;
- hidden channels 32, 3x3 convolution, padding 1, spatial size preserved;
- gate-channel order is **input, forget, output, cell_candidate**;
- every forward call allocates fresh zero `(h,c)` state, independently per batch
  and per call; state is never cached across batches;
- the encoder consumes every history frame in time order;
- the first decoded frame is `sigmoid(output_head(final encoder hidden state))`;
  later frames feed only the previously predicted frame back into the same cell
  and carry `(h,c)`;
- a 1x1 hidden-to-one-channel output head plus sigmoid gives the final
  `[B,10,1,64,64]` prediction.

The model forward accepts history and horizon, never a target. It does not use
a target for recursion, teacher forcing, augmentation, or random inference. It
does not accept sample parameters, positions, appearance, group ids, or
future frames. The default model has 38,177 parameters. Torch is imported
safely: import succeeds without it, while construction/training raises a clear
`ConvLSTMError` dependency message. `forward` rejects wrong shapes, wrong T,
nonfinite values, and values outside `[0,1]`.

### Trainer contract

`temporal_review/trainer.py` exposes `TrainConfig`, `Trainer`, `make_model`,
`make_optimizer`, and `make_batches`. The reusable batch contract is:

- a batch iterator yields mappings with `x`, `y`, optional `sample_ids`, and
  optional `group_ids`, or plain `(x,y)` pairs;
- one yielded batch is one optimizer update; its sample count is the effective
  batch for that update;
- `make_batches(..., batch_size=8)` defaults to effective batch 8 and preserves
  the tail; the trainer itself never drops a batch;
- loss is full-image, all-ten-step MSE averaged over the samples in the batch
  (per-sample weighting; a smaller tail is not divided by the nominal batch
  size);
- defaults are AdamW, learning rate 0.001, weight decay 0.01, seed 2024,
  horizon 10, device CPU, torch threads 1, 1500 updates, dev every 150;
- `train_step` performs one finite-gradient update; `evaluate` is no-gradient
  and returns sample-weighted dev MSE/MAE; dev never updates parameters;
- `Trainer.fit` treats `max_updates` as an absolute target: a short stream
  raises `TrainingError` with completed/expected counts, writes `failure.json`
  when a run directory was supplied, and never cycles the iterator. Reaching
  the target with zero additional updates is legal; a 2+1 tail and normal
  continuation remain supported;
- step 0 and pause endpoints are diagnostic only. Only updates on the global
  `eval_every` grid participate in best selection; before the first grid point
  only `latest.pt` is written. The executed interval is checkpointed; resume
  keeps the saved interval. A load-time `eval_every_override` may only confirm
  that interval. A larger final update target remains supported.
- optimizer construction checks parameter **object identity** against the exact
  trainable model set (no other-model optimizer, missing, duplicate or extra
  parameter), including restore. Learning rate and weight decay must be finite
  real numbers (not booleans); actual optimizer values and nonfinite
  predictions/metrics are also rejected;
- `Trainer.new` is the new-run entry: it seeds Python `random` and Torch from
  `config.seed` before model creation. Restore uses the saved Python/Torch RNG
  states. The seed is also applied by `make_model`;
- best dev MSE wins, equal scores keep the earlier checkpoint; `latest.pt` and
  `best.pt` are written only into a new run directory; an existing run
  directory is refused and failure records are written on errors.

The model and optimizer intentionally know nothing about B1/B2 internals. The
B1/B2 adapters used by tests build ordinary `x`/`y` tensors; the same trainer
therefore accepts either generator through the batch iterator.

### Checkpoints and continuation

A checkpoint is marked with schema `c2-trainer-checkpoint-v2` and kind
`c2-trusted-trainer-checkpoint`. It stores the model state, optimizer state,
model architecture, optimizer class, configuration, compatibility fingerprint,
actual evaluation interval, context length/horizon, JSON data identity and
fingerprint, update/step/sample counters, batch cursor, sample order, batch
sizes, records, torch/Python RNG state, best metric/update/state, source
information, and actual environment. A restored run creates fresh model and
optimizer objects first, then loads only a trusted checkpoint and checks
architecture, optimizer class, window, data identity, configuration, and the
evaluation interval. The final update target may be increased; the evaluation
interval must always match the saved one, including explicit overrides.
Wrong window, data, configuration, interval, or checkpoint kind raises a
field-localized `TrainingError`. A checkpoint is CPU-loaded; no GPU path is
implemented.

### Files and commands

C2 v2 keeps the C2-v1 model file unchanged and edits the trainer, tests,
validator, README and requirements:

- `temporal_review/convlstm.py` — unchanged single-layer model, gate order,
  zero state, decoder, and architecture/validation errors.
- `temporal_review/trainer.py` — v2 short-budget failure, global-grid
  selection, optimizer/numeric validation, RNG seeding and checkpoint checks.
- `tests/test_trainer.py` — 30 C2-v2 tests (29 run with torch; the no-torch
  branch is the twenty-seventh).
- `tools/c2_validate.py` — v2 fixed short-budget validation, v2 counterexample
  evidence, independent-process seed probe and v1/v2 comparison.
- `requirements-training.txt` — CPU-index reproducible dependency pin without
  machine-specific paths or install history.
- This README section.

```text
python -B -m unittest tests.test_trainer -v
python -B tools/c2_validate.py --output <new-C2-evidence-directory> --max-updates 80
```

The checked C2-v2 validation used the explicit short budget 80, effective batch 2,
eval every 10, seed 2024, fixed train samples
`syn01-train-g000000-s1` and `syn01-train-g000001-s1`, and fixed dev sample
`syn01-dev-fixed-s1`. It trained separate fresh T=2 and T=10 models, saved
latest/best checkpoints, and used three fixed train samples in a `[2,1,2,1]`
batch schedule for exact continuation. On this fixed batch, train MSE fell
from `0.254705` to `0.023408` (T=2) and from `0.254720` to `0.003103` (T=10);
the final dev MSE was `0.027786`/`0.007461`. The all-black full reference was
`0.002526` and last-frame copy was `0.004384`; the model did **not** beat the
all-black full-image error in either window at 80 updates. Final foreground
errors were `0.437041`/`0.466398` and final motion-region errors were
`0.222945`/`0.230788`, versus all-black foreground `0.504674` and motion
`0.249419`; these remain high, so this is not a motion-prediction claim. The
best dev checkpoint was at update 80 in both windows, so this 80-update curve
is budget-limited and not converged. All
continuation comparisons passed with actual maximum absolute difference `0.0`
(sample order, counters, subsequent losses/gradients, final parameters,
optimizer state, predictions, best metric/update, Python random state and Torch
RNG state). Same-seed replay and best-tie-earlier checks passed; all ten
wrong-window/data/config/interval/checkpoint-kind resume attempts were rejected.
The v2 short-budget, selection-grid, optimizer-binding and numeric-contract
counterexamples all passed, the independent-process seed check matched, and all
178 v1/v2 comparison rows were exact. To repeat that optional comparison,
append `--v1-evidence <trusted-local-v1-directory>` to the validation command.
Only use trusted checkpoints. Without this flag the v1 comparison is skipped. The C2 test suite and this validation are
engineering evidence only. The checked run reused an existing isolated torch
environment and installed numpy 2.3.5 there; every model/trainer operation used
`device="cpu"` and no GPU operation was invoked. The clean official-CPU method
in `requirements-training.txt` was not verified by this run; detailed local
environment and installation notes remain in this round's local evidence.

### Evidence and limits

C2-v2 evidence is stored separately in `C2-v2-evidence`:
`c2_validation_plan.json` (written before training), fixed-sample metadata,
`c2_overfit_curve.csv`, `c2_overfit_reference_metrics.csv` (all-black,
last-frame-copy, model initial/final, foreground/motion masks),
`c2_resume_comparison.csv`/`.json`, `c2_same_seed_replay.csv`,
`c2_negative_resume_checks.csv`, `c2_v2_counterexamples.csv`,
`c2_v1_v2_comparison.csv`, `c2_validation_metadata.json`,
`c2_checkpoint_manifest.json`, `c2_summary.md`, `c2_test_log.txt`,
`c2_no_torch_discovery_log.txt`, `c2_validation_log.txt`, `c2_environment.txt`,
fixed checkpoints under `checkpoints/`, counterexample runs and failure records
under `counterexamples/`, and the deliberately invalid `negative_checks/`
payloads used only for rejection tests. The overfit is a short single-batch
engineering check, not a pilot: batch 2 differs from default 8, 80 updates
differ from 1500, and eval every 10 differs from 150. Full-image MSE can be
dominated by sparse background; foreground/motion errors are reported
separately, so a decrease in full MSE alone is not evidence of motion
prediction. See `c2_summary.md` for the exact initial/final/reference errors,
per-metric continuation differences and the v2 counterexample results. The
checked C2 tests are 30 methods: 29 torch cases pass and the no-torch branch is
skipped when torch is present; with the DSH no-torch interpreter the same
discovery skips 29 torch cases and passes the no-torch dependency-error case.
No A4 run_id, formal metric, C3 perturbation, C4 pilot, GPU memory claim, or
paper result is produced.

## Tests

`python -B -m unittest discover -s tests -v` runs the retained A3/A4 tests
(72 tests), the retained B1-v2 tests (25 tests), the B2 tests (28 tests), the
B5 tests (19 tests), the B3 tests (29 tests), and the B4 tests (18 tests), for
`191` total tests. C1 adds 15 tests in `tests/test_baselines.py`; they require
numpy and are not part of the 191-test standard-library A/B count. Without numpy,
the documented discovery command skips the C1 module and direct C1 test
execution fails with a missing dependency. With numpy available, `tests` discovery includes them in addition to the 191 retained A/B
tests. The C1 review ran `tests.test_baselines` (15 tests) and the
dependent `tests.test_synthetic` B1 generator suite (25 tests); it did not
rerun the remaining 166 retained A/B tests or the B6 audit. The checked C1 run
used the existing runtime `numpy==2.3.5`; no package or system-environment
change was made. C2-v2 adds 30 tests in `tests/test_trainer.py`. With torch
available, 29 cases run and the no-torch branch is skipped; with the DSH
no-torch interpreter, 29 cases are skipped and the explicit missing-dependency
case passes without importing a model. The C2 tests cover model architecture,
gate order, zero-state reset, output shape/range, T=2/10, target replacement
before an update, two-sample batch independence, same-seed replay, optimizer
contract, single-step updates, no-gradient dev evaluation, 2+1 tail/order,
empty/invalid/nonfinite/out-of-range inputs, best-tie-earlier, new-run-dir and
save/load behavior, incompatible checkpoint rejection, and B1/B2 sample
adapters feeding the same trainer. The checked C2 environment ran only
`tests.test_trainer`; it did not rerun the retained 191 or the B6 audit. The
retained suite uses standard-library
temporary directories,
checks CLI exit codes and stdout through subprocesses, exercises Unicode and
space-containing paths, covers the complete A4 main comparison (three samples,
70 rows each, 60 clean and 150 shuffle rows), merges and shuffles two-plus-one
batch metric sets for both the 210-row main table and the 270-row optional
table, and tests dropped-final-batch rejection, out-of-order metric input,
run-list-derived comparison groups (including A/B models, single-window,
duplicate-window, unreferenced-run, and missing-group negatives), mixed
`record_type` rejection, and per-treatment `pixels_changed` consistency. It
verifies that no real `configs/pilot.toml` is modified.

The B1 tests cover the fixed SYN-01 and SYN-02 examples, multiple non-fixed
groups in every split, group/sample counts and pairing, boundary safety,
total-brightness invariance, luminance-centroid recovery, two-frame ambiguity,
three-frame acceleration recovery, independent canonical hashes, mutation and
cross-split rejection, trajectory keys from positions/parameters/pixels,
quarter-pixel conversion, bucket ownership, candidate retry metadata, a
different-appearance/different-ID/different-hash same-trajectory negative,
same-speed different-path acceptance, allowed same-split trajectory duplication,
bounded retry failure, the previously reported SYN-01 train/pilot_check pair
now having distinct 2D keys, trajectory checker integration in the full builder,
and limit/order/batch/process reproducibility plus the temporary-root A4
roundtrip.
Most B1 tests use two groups per mechanism/split (12 groups and 18 samples)
rather than the full default pixel scale, and they verify that the retained
A3/A4 tests still pass.

The B2 tests cover the fixed pair's `x(t) = 32 +/- 2t` positions, 5-pixel object
width, exact 28..36 band, full occlusion and byte equality at `t = -1, 0`, still
occluded `t = +1`, visible `t = +2`, early-history motion, future reappearance,
horizontal mirror symmetry, observed-vs-unoccluded target separation, general
pairing and direction balance, style/mask sharing, boundary safety, mask
coverage, motion diversity, limit/prefix/reverse repetition, batch and
two-process hash-seed determinism, unoccluded pixel/parameter/group keys, bucket
ownership, candidate metadata, missing/split pairs, mask-boundary errors, a
different-appearance/different-ID/different-hash same-trajectory cross-split
negative, same-speed different-path acceptance, allowed same-split duplicates,
target misalignment, A4 target/source hashes, B1+SYN-03 combined temporary-root
roundtrip, explicit self-contained SVG export with required output and
no-overwrite behavior, and B2-v2 pair-digest regressions: shifted masks
(`29..36` and `28..35`) with valid per-row pixels rejected for conflicting
protected-tail hashes, the original `28..36` band accepted, a replaced
ten-frame target rejected for identical target hashes while retained history is
preserved, and missing or malformed tail/target digests rejected. The heavy B2
full audit is a separate explicit command, not a unit test.

The B5 tests cover the independent hand scalar case (`A=0, B=1, Z=0`, lower bound
`0.25`, average error `0.5`), the full identity for fixed SYN-02/SYN-03 pairs,
last-frame and all-zero common predictions, the midpoint reaching the bound,
whole lower-bound positivity with legitimately zero step lowers, equal-weight
pair structural checks, the required rejected failure mutations (last-frame
tamper, same target, misalignment, non-equal weights, missing member, wrong
shape, NaN, and target-specific future read), common-prediction output
identity, unoccluded/coordinate/member-ID independence of the common pair
results, future-masked analytic recovery invariance, fixed/dev separation,
group/member ownership and fixed-example/suite consistency, suite inference on
fixed and ordinary dev groups for both member-control and pair mechanisms,
pre-pair frame shape/finite validation (including NaN/infinite pixels, a NaN
that must not count as an early-history difference, and a negative-zero byte
regression), deduplicated zero-bound group-step units, explicit new-output-only
evidence writing, no-overwrite behavior, required CSV fields and raw hashes,
and the self-contained labeled SVG with its fixed value column and post-hoc
note. The full 128-group dev calibration is exercised by the explicit command,
not by the unit suite.

The B3 tests (29 tests) use small synthetic IDX fixtures, small configurable
author-length fixtures, mocked public downloads, and temporary directories,
never a real download. They cover IDX magic/count/dimension/payload and label
failures, an image duplicated at two source indices, disjoint train/dev source
pools, stable source and sample seeds, order/batch/prefix repetition,
source/combo/trajectory cross-split rejection, out-of-bounds trajectories,
target/frame misalignment, sequence target tampering and out-of-range pixels,
sealed-author access refusal, a fake undecodable author file that train/dev
ignore, the artificial `[20,N,64,64]` axis fixture, and `download_url`
reuse/no-overwrite behavior. v2 adds exact-row verification with outer-split
swaps, the nine v1-accepted field/ownership mutations, unique/complete/strict
index checks, legal row reordering, additional source/combo/seed/trajectory
mutations, false 1-byte v1 seals, empty/truncated/length states, equal-length
rewrites, sealed-baseline conflicts, manifest history, invalid/valid resume,
partial HTTP responses, changed-manifest fetch behavior, and SHA-origin
accounting. v3 adds the three first-seal cases (old-prefix 206, full unknown
part without remote, 206 body/span mismatch), failure-then-200 retry, complete
200 installation and sealing, trusted-digest resume, trusted 206 body-length
enforcement without `Content-Length`, unknown equal-length final rejection, and
local-transfer-versus-publisher verification fields. They write and read the A4
manifest, check source/protected-tail/target hashes and suffix alignment, rebuild
every sample directly from recorded sources/trajectories, check source-example
counts, and verify that a second write to the same evidence directory is refused.
Default generation/verification tests are offline; the fetch tests mock the
public network calls.

The B4 tests (18 tests) use small offline synthetic decode fixtures and
temporary directories, never real KTH sealed data, a real download, or the
optional decoder package. The retained 11 tests cover the exact 25-person
ownership checks, wrong/duplicate/missing person configurations, table
1-based-to-0-based conversion, missing/duplicate table rows and
overlap/reversal/gap reporting, 19/20/21-frame and cross-segment windows, real
filename/label mismatch and missing-video mapping, ZIP member path/type/duplicate
validation and train/dev-only selection, a test-person rejection that proves the
fake decoder was not called before the error, short/long-window suffix alignment,
full window/last-two/target hashes, A4 off-by-one, source/target hash and pixel
tampering rejection, legal A4 row reordering, limit/batch/last-batch and
source-enumeration invariance, a 16-window `synthetic_fixture` end-to-end
generation plus independent `verify`, bad frame/metadata rejection, and
out-of-range segment reporting. The seven B4-v2 tests add: instrumented
`ZipFile.open` proof for the normal test-only and swapped 02/11 mapping cases;
explicit source-key rejections before decode (absent, duplicate, unknown, action
conflict, sealed test, empty, wrong type); partial action-inventory coverage
with `success=false`; compatibility of `extracted=True` and `reused=True`
acquisition records; source identity mutations before decode (train/dev swap,
one-byte change, wrong member binding, missing manifest, changed table bytes);
out-of-order selection/A4 row acceptance; and missing-row/subject/split/origin/
target-A4 tampering rejection. The default test command runs without
`imageio-ffmpeg`; the real isolated decoder was measured separately at
`imageio-ffmpeg==0.8.2` with FFmpeg `9.0.2` on the four B4-v1 raw videos.

The C1 tests (15 tests, `tests/test_baselines.py`) require numpy. They cover
pixel-exact last-frame copy with independent per-step MSE/MAE recomputation,
fixed and dev SYN-01 analytic-reference pixel equality, final-two-frame-only
behavior, first-eight-frame and context-length invariance, target-label
independence, the fixed SYN-02 pair's identical last-two-frame ambiguity,
two-plus-one batch tails, row-order/batch invariance, input immutability,
target shape validation, known right/left/up/down and two-step flow-field
sampling, Horn-Schunck sign checks for right and left B1 motion, zero flow on
constant frames, replicate boundary behavior for large flow, output contract
and frozen parameters, and rejection of NaN/infinite/out-of-range/wrong-shape
history and target inputs. The per-step equality test checks a return to the origin at step 7.
These are 15 new tests in addition to the 191
retained A/B tests; the C1 round ran the 25-test B1 dependency suite named in
the C1 evidence but did not rerun the other 166 retained A/B tests.

Out of scope for A4: model implementation, perturbation generation, metric or
statistical computation, GPU configuration, the formal test set, GitHub
uploads, and later stages.

Out of scope for B3: training, GPU work, KTH, model implementation, formal test
evaluation, author-file decoding before E4, third-party substitutes for the
author test file, dataset uploads, and later stages.

Out of scope for B4: KTH model implementation, training, GPU work, B6,
perturbation or metric code, formal KTH evaluation, decoding/extracting or
evaluating sealed test subjects, using an alternative KTH partition, TLS
verification bypasses, unverified dataset substitutes, committing KTH data or
environments to the code tree, and later stages. The B4 engineering windows
remain a derived protocol. The B6 audit checks the selected sample boundaries
and reports the gaps in coverage.

Out of scope for B5: training, GPU work, real/formal data, model implementation,
statistical evaluation, paper figures, network downloads, and later B stages
beyond the E1 synthetic calibration. The B1-v2 and B2-v1 generators and their
results remain frozen. Fixed examples and these tests are engineering
validation, not model results.

Out of scope for C1: C2/C3, model training, GPU work, formal test or
pilot_check evaluation, downloads, model evaluation, changes to B1/B2/B3/B4/B5/
B6 generators or evidence protocols, A4 run_id/training/perturbation/formal
metric records, pure-pixel generalization of the appearance-dependent SYN-01
analytic reference, and any claim that Horn-Schunck must beat last-frame copy.
The C1 tests and validation are synthetic-fixture engineering evidence, not a
paper result.

Out of scope for C2: C3 perturbation or pairing experiments, C4 pilot training
or the 1500/3000-update protocol decision, formal-test or pilot_check
evaluation, real Moving MNIST/KTH training, GPU work, downloads, changing
B1/B2/A4/C1 or generators, A4 run_id/formal-metric/peak-GPU-memory records,
and any claim that a short single-batch fit is a pilot or paper result. C2's
checked run is an explicit 80-update, effective-batch-2 engineering smoke, not
a default 1500-update run.

## C3 v1 CPU temporal perturbations, scoring and paired summaries

C3 v1 starts from the recorded C2-v2 baseline and is deliberately separate from
A4 run ids, training, C4 pilots, and formal evaluation. It adds:

- `temporal_review/perturbations.py` — deterministic early-history perturbation
  generation, seed derivation, permutation/reverse/fill application, and
  changed-pixel counting.
- `temporal_review/evaluation.py` — float64 full-image step MSE/MAE, A4-compatible
  metric rows, per-sample/group/stratum summaries, and paired group bootstrap.
- `tests/test_evaluation.py` — C3 test suite.
- `tools/c3_validate.py` — A4 synthetic-fixture engineering validation and
  evidence writer.

The C3 modules do not import Torch and never load C2 weights. They accept only
finite float32 histories in [0,1] with shape `[B,10,1,64,64]`; predictions and
targets are checked for shape, finiteness and range before scoring. Prediction
is supplied by independent short and long test interfaces. The checked
engineering fixture uses the last-frame-copy interface for the T=2 window and an
explicit prefix-order probe for the T=10 window. Only the long history is
perturbed. The last-frame-copy long interface is a negative control; it is
identical under the perturbations. The prefix-order probe changes whenever the
ordered early history changes. These are deterministic engineering probes, not
trained models or claims about motion.

### Perturbation contract

- Only history indices 0..7 are shuffled. Frames 8..9 and targets 10..19 are
  preserved. The original array is never mutated.
- Each sample gets five distinct, non-identity permutations of indices 0..7 for
  repeats 1..5. Pixels are never used to reject a permutation, including an
  all-static history with zero changed pixels.
- Seeds use SHA-256 over a canonical JSON object containing the rule name, base
  seed (2024), dataset, split, mechanism, group_id, sample_id, origin and
  repeat. They do not use Python's process-randomized `hash`. Redrawing uses a
  per-repeat `random.Random(seed)`; identity and permutations already used by
  the same sample's earlier repeats are rejected. The number of attempts is
  recorded.
- The five-repeat shuffle, one reverse (frames 0..7 reversed), and one fill
  (frames 0..7 replaced by original frame index 8) are separate treatments.
  Each treatment records its actual changed-pixel count. The all-static fixture
  retains five distinct non-identity shuffle permutations and counts all rows
  with zero changed pixels.

### A4 synthetic-fixture fixture tables

The C3 validation uses four B1 dev samples: the fixed SYN-01 sample, both fixed
SYN-02 pair members, and the first SYN-01 dev group. The two window run ids are
distinct (`c3-fixture-short-dev` for T=2 and `c3-fixture-long-dev` for T=10).
Both run manifests are `record_type="synthetic_fixture"`, `updates=0`, and
`training=false`; they are schema-valid engineering fixtures, not training or
formal runs. Their `git_sha` records the task's declared baseline commit
`3026193149fc0bf9e7573a8642a16241f8da8fbd`; no Git command was run. The fixture
model name is `c3_prefix_order_probe_fixture`.

For each sample the main table has 70 A4 rows: ten short-window clean rows, ten
long-window clean rows, and five long-window shuffle repeats × ten horizons.
The extended table adds ten reverse rows and ten fill rows, for 90 rows per
sample. The checked fixture therefore writes 280 main rows and 360 extended
rows. Both tables are written, read back, and validated through the A4
`write_split_manifest`, `write_run_manifest`, `write_metrics`,
`read_*`, and `validate_evaluation` interfaces. Main uses
`include_optional=False`; extended uses `include_optional=True`. The A4 expected
split is the fixture's complete `dev` sample table supplied independently of the
metric rows. The run ids are paired across windows without requiring the same
run id. Config SHA-256, split-file SHA-256, distinct run ids, run/metric
binding, exact expected sample coverage, target ids, protected-tail and target
hashes, permutation structure, seed, and per-treatment pixel counts are checked
by A4 and C3. The two run ids are bound by A4's comparison group; a missing
sample, row, repeat, horizon, run manifest, or malformed permutation causes the
summary to stop rather than intersecting incomplete data automatically.

The A4 fixture roots are under `a4_fixture_main` and `a4_fixture_extended` in
the separate evidence directory; `c3_main_metrics.csv` and
`c3_extended_metrics.csv` are copies of their metric tables. All A4 metric rows
also carry `record_type="synthetic_fixture"`. The generated A4 manifests carry
`fixture_only=true` and explain that `dev_metric` is the mean clean full-image
MSE of the fixture window, not a training-selection metric. `peak_memory_bytes`
is a measured `tracemalloc` peak during fixture construction; no GPU memory is
claimed.

### Scoring and summaries

- Predictions and targets are float32; differences and full-image reductions are
  converted to float64 before arithmetic. MSE and MAE are per sample and per
  prediction step, averaged over all pixels and channels, with no silent
  broadcasting.
- For each sample, E2 is the mean of the ten T=2 clean step MSEs; E10 is the mean
  of the ten T=10 clean step MSEs; Ep first averages each shuffle repeat over ten
  prediction steps, then averages the five repeat means equally. S = Ep - E10,
  G = E2 - E10, and D = S - G = Ep - E2.
- Reverse and fill are reported separately and never enter Ep.
- Members are first averaged equally inside their group_id; complete groups are
  then averaged equally. The hand fixture with group sizes 2 and 1 verifies that
  a two-member group and a one-member group each receive half the stratum
  weight, not member-count weighting. A second hand fixture, including negative
  and zero effects, verifies the paired bootstrap.
- The hand E2=0.012, E10=0.010, Ep=0.019 check gives S=0.009, G=0.002, D=0.007.
- The protocol bootstrap sorts complete group_ids, draws with replacement for
  2000 resamples with seed 731 using Python `random.Random`, and applies the
  same group indices to S, G, and D. D is resampled from paired per-group
  differences. The reported 2.5% and 97.5% quantiles use
  `numpy.quantile(..., method="linear")`; generator, seed, quantile rule, group
  effects, resample indices, and draws are recorded for the fixture. A separate
  pure-Python recomputation verifies indices, draws, and intervals.
- No thresholds, significance tests, or G1 decisions are implemented.

The checked fixture has 4 samples, 3 groups, and 2 mechanisms. Its group-equal
results are:

| mechanism | group | members | E2 | E10 | Ep | S | G | D |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SYN-01 | syn01-dev-fixed | 1 | 0.011181640625 | 0.011042842054 | 0.010610547453 | -0.000432294601 | 0.000138798571 | -0.000571093172 |
| SYN-01 | syn01-dev-g000000 | 1 | 0.004699873924 | 0.004649460657 | 0.004460872491 | -0.000188588166 | 0.000050413267 | -0.000239001433 |
| SYN-02 | syn02-dev-fixed | 2 | 0.007696533203 | 0.009424329691 | 0.009225569332 | -0.000198760359 | -0.001727796488 | 0.001529036129 |

These numbers are deterministic fixture outcomes with a last-frame-copy short
interface and a prefix-order long probe. They are not C2 weight evaluations,
formal results, or motion-learning conclusions. The fixture's SYN-01 bootstrap
has two groups and SYN-02 one; the separate hand bootstrap fixture is the
resampling check with six groups. No claim is made that a single-fixture
interval is a significance test.

### Commands and checked results

From `C3-v1`:

```powershell
python -B -m unittest tests.test_evaluation -v
python -B tools/c3_validate.py --output <new-evidence-directory>
```

Checked results with the existing Python 3.12.14 runtime and numpy 2.3.5:

- C3 tests: 26 run, 26 pass, 0 skipped, 0 failed.
- C3 validation: 4 B1 dev fixture samples; main 280 rows; extended 360 rows.
- A4 main validation: 4 samples, 280 rows, 80 clean rows, 200 shuffle rows,
  0 optional rows, 2 runs. Extended: 360 rows, 80 optional rows.
- Perturbation evidence: 32 B1 rows plus 8 all-static rows; the 8 all-static
  rows have zero changed pixels (5 shuffle plus reverse/fill/clean), while the
  five shuffle permutations remain distinct and non-identity. Every checked
  treatment preserves the protected tail and target hashes.
- A4 negative cases: 16 of 16 failed as expected, including missing long clean,
  missing shuffle repeat, missing prediction step, both windows missing tail,
  duplicate row, identity shuffle permutation, wrong changed-pixel count,
  off-by-one target ids, non-finite metric, wrong run id, missing short run
  manifest, wrong config/data hash, and truncated/non-finite/out-of-range
  predictions. Failure rows are retained in the evidence; no condition is
  silently intersected away.
- Last-frame-copy negative control: all 28 B1 control rows identical; all 28
  prefix-probe rows changed. Cross-process perturbation/prediction payloads
  match with `PYTHONHASHSEED` fixed to 20241218.
- Row order was reversed and A4 validation still passed; 2+1 short-window tail
  batches produce identical predictions. The hand example and independent
  bootstrap recomputation pass; the group-size-2/1 fixture gives 0.055
  group-equal E2 rather than 0.04 member-weighted E2.

### Evidence layout and limits

The separate `C3-v1-evidence` directory contains the A4 fixture roots, main and
extended CSVs, `c3_perturbations.csv`, `c3_perturbation_plans.json`,
`c3_zero_change_summary.json`, `c3_per_sample_effects.csv`,
`c3_group_effects.csv`, `c3_stratum_effects.csv`,
`c3_sample_step_scores.csv`, `c3_bootstrap_main.json`,
`c3_bootstrap_fixture.json`, resample indices/draws, `c3_hand_checks.json`,
`c3_lastframe_control.csv`, `c3_prefix_probe.csv`, `c3_negative_checks.csv`,
`c3_cross_process.json`, `c3_a4_validation.json`, `c3_summary.md`, environment
and command logs. The evidence is synthetic-fixture engineering material, not
A4 formal training evidence, pilot_check, or a paper result.

Out of scope for C3 v1: C2 weight loading, training, GPU work, downloads, real
data, a pilot_check manifest, formal evaluation, C4, threshold/significance/G1
decisions, changes to A4/B1/generator/protocols/thresholds, and any claim that
the fixture probes demonstrate learned motion. The C3 evidence does not rerun
the C2 80-step check or the B6 audit.

## C3 v2 targeted validation and proof-path repair

C3-v2 starts from the C3-v1 44-file baseline. The 44 technical files are copied;
this round edits only `README.md`, `temporal_review/evaluation.py`,
`tools/c3_validate.py`, and `tests/test_evaluation.py`. The allowed
`temporal_review/perturbations.py` remains byte-identical, which preserves the
original seed, permutation and reverse/fill rules exactly. `records.py`, the
configuration, the protocol, B1/B2 generators, C2 model/trainer, A4 code and
upstream are unchanged. C3-v1 code and evidence remain in place, and the
synthetic fixture samples, scoring formulas, fixed perturbation base seed,
five-repeat permutation rule and bootstrap rule are unchanged.

### Checked entry and independent source basis

The explicit checked entry in `temporal_review/evaluation.py` is:

```python
checked_evaluation(
    split_rows,
    metric_rows,
    run_manifests,
    source_provider,
    *,
    expected_split,
    expected_config_sha256,
    expected_data_sha256,
    expected_dataset=None,
    include_optional=False,
    base_seed=2024,
) -> CheckedEvaluation
```

`source_provider` may be a callable receiving a split row or a mapping keyed by
the complete sample identity `(dataset, split, source_id, group_id, sample_id,
origin)`. It returns the original unperturbed float32 `[20,1,64,64]` source
frames. The checked entry returns the A4 summary, the original split and metric
rows, source checks, per-row metric checks, and the split-authoritative
`SampleEffect`, `GroupEffect` and `StratumEffect` objects.

Check order is fixed:

1. A4 validates structure, run manifests, complete pairing, config/data
   versions, and duplicate/incomplete rows.
2. C3 recomputes source, protected-tail and target SHA-256 digests directly
   from original pixels using contiguous little-endian float32 T/C/H/W bytes
   and compares them with the split (`verify_split_sources`).
3. C3 checks every metric row against the split and original pixels
   (`verify_metric_rows_against_sources`): actual target and protected-tail
   digests, unsplit target ids, mechanism from
   `split.parameters["mechanism"]`, complete sample membership, and the
   perturbation plan rebuilt from the complete sample identity, base seed 2024
   and the full five-repeat dedup order. It checks expected seed, permutation,
   processed pixels, changed-pixel count, reverse/fill transform and changed
   protected frames. Row-provided seeds are never used as truth.
4. Only after those checks does C3 compute split-authoritative per-sample,
   group and stratum effects. Production evidence calls the checked entry
   before producing summaries and bootstrap intervals.

`load_checked_evaluation(config_path, root, run_ids, source_provider, ...)`
reads split, metric and run-manifest files through the A4 interfaces and then
calls the same checked entry. `verify_split_sources` and
`verify_metric_rows_against_sources` are separately callable for a pre-write
gate. `metric_rows_for_prediction(..., history=history)` requires the actual
input given to the predictor. It checks the window length, target and final
two frames. It undoes reversible prefix transforms and verifies the source
digest. For fill, all eight prefix frames must equal frame 8. The readback
entry checks the actual configuration and split file digests before pairing.
The validation script checks the records before writing and again on readback.

### What C3-v2 changes

- Target content is checked, not only target ids or copied split hashes. A
  shifted `[9..18]` short-window target, a single-pixel target change, or a
  changed final-two-frame history is rejected by the metric-row gate.
- The first fixed sample's shuffle repeat 1 is independently rebuilt. Ten
  coherent rows that all report 0 or 999999 changed pixels, a seed plus one, or
  a legal cyclic rotation of the permutation are rejected; reverse and fill
  changed-pixel counts are independently checked.
- Mechanism and group membership are determined by the complete split and its
  `parameters.mechanism`. One SYN-02 member labelled SYN-01 or the whole SYN-02
  group relabelled SYN-01 is rejected. A constructed three-member group is
  handled from its split member list; there is no fixed two-member assumption.
- The static sample is a separate full positive control: its temporary A4 root
  has 1 sample, 70 main rows, 50 shuffle rows, five distinct non-identity
  permutations, zero changed pixels, checked source/readback and S/G/D all
  zero. It is never added to the four-sample research strata.
- The C3-v2 evidence adds a separate `c3_static_control.json`, checked-entry
  counts, new negative rows, and a v1/v2 common-data comparison. The v1 first
  failure records are preserved as `c3_v1_acceptance.md` and
  `c3_v1_first_failure_probe3.txt` alongside the new evidence.

### Pure algebraic helpers and preconditions

`group_effects`, `stratum_effects` and `paired_group_bootstrap` remain pure
algebraic functions over already supplied effects. The default
`per_sample_effects(metric_rows)` uses the metric mechanism labels and is only
for hand fixtures or already checked rows. Production C3 uses
`checked_evaluation` (or `per_sample_effects(metric_rows, split_rows=...)` after
the same checks); it should not be treated as a source-integrity validator by
itself.

### Tests and commands

From `C3-v2`:

```powershell
python -B -m unittest tests.test_evaluation tests.test_records -v
python -B tools/c3_validate.py --output <new-evidence-directory>
```

Shortest checked replay of the comparison after validation:

```powershell
python -B -c "from pathlib import Path; from tools.c3_validate import write_v1_v2_comparison; write_v1_v2_comparison(Path(r'..\C3-v1-evidence'), Path(r'..\C3-v2-evidence'))"
```

C3-v2 checked results with NumPy 2.3.5 (Python 3.12.14 for the integration tests):

- C3 tests: 34 passed including two integration regressions. A4: 42 passed.
- Main fixture: 4 samples, 280 rows, 80 clean, 200 shuffle, 0 optional,
  2 runs. Extended: 360 rows, 80 optional. Main pre-write/post-read checks:
  280/280 and 4 split source checks; extended: 360/360 and 4 source checks.
- Negative evidence: 52 rows, 52 rejected as expected (25 main and 27 extended
  rows); this includes the original 16 classes, target-shift, single-pixel
  target, changed protected tail, coherent ten-step pixel/seed/permutation
  forgeries, reverse/fill count forgeries, one-member mechanism and whole-group
  mechanism.
- Separate static control: 1 sample, 70 main rows, 50 shuffle rows, five
  distinct non-identity permutations, all 50 shuffle rows zero changed pixels,
  one group, S=G=D=0.0, and checked source/readback counts 1/70.
- Common v1/v2 data: 280 main rows and 360 extended rows have identical MSE and
  MAE; per-sample, group and stratum E2/E10/Ep/S/G/D are identical; the 6-group
  bootstrap fixture has identical 12,000 indices, 2,000 S/G/D draws and all
  intervals. There is no numeric change to explain; v2 only adds proof and
  separate controls.
- C3-v2 does not run C4, C2 training, the C2 80-step check, B6, real data,
  GPU work, downloads, Git, pilot_check or formal evaluation. All outputs are
  `synthetic_fixture` engineering evidence, not a research conclusion.

## C4a CPU inference-only model-to-C3 preparation

C4a starts from the C3-v2 repository baseline. It is **not** C4: no 1500-step
pilot, no 50-step hardware calibration, no training, no parameter update, no
GPU operation, no real data, no pilot_check, no formal evaluation, no network
and no Git. The only new files are:

- `temporal_review/pilot_adapter.py` — reviewed-checkpoint loader, two-model
  history-only inference adapter, input/parameter audit and real-model C3 row
  builder.
- `tests/test_pilot_adapter.py` — real-checkpoint adapter and C3 interface
  tests.
- `tools/c4a_validate.py` — CPU validation, C2 reference reconstruction,
  diagnostics, A4 engineering fixture and evidence writer.

Only `README.md` was edited; all other baseline files are unchanged.

### Checkpoint provenance

The validator takes `--checkpoint-manifest` and `--checkpoint-root` arguments.
It verifies every manifest file size/SHA-256, but loads **only** these two
entries:

- `checkpoints/overfit_T2/latest.pt`
- `checkpoints/overfit_T10/latest.pt`

For each selected file the adapter verifies the reviewed manifest digest and
size, C2-v2 checkpoint schema/kind and `checkpoint_type=current`, ConvLSTM
architecture, window T=2/T=10, horizon 10, seed 2024, 80 completed updates,
best update 80, 160 samples seen, 80 two-sample batches, the complete
`data_identity` for the first two SYN-01 train samples and the C2 source
provenance (`upstream_commit=292c047...`, no Git). The two model instances and
their context-specific bindings are independent; swapped checkpoints/models
are rejected. Actual selected checkpoint paths and hashes are in the evidence,
not in repository source.

### Adapter and C3 interface

```python
load_reviewed_models(manifest_path, checkpoint_root) -> PilotModels
PilotModels.predict(context, history) -> PredictionBatch
build_c3_metric_rows(
    models, split_rows, source_provider, *,
    short_run_id, long_run_id, model_name,
    seed=2024, base_seed=2024, batch_size=2,
) -> C3RowBuild
```

`predict` accepts only a CPU float32 history tensor with shape
`[B,T,1,64,64]` and range [0,1]; T must match the context and the paired model
binding. It uses eval mode and no-grad, verifies that the input tensor was not
modified, returns a copy of the actual input history, and records parameter
digests. `build_c3_metric_rows` reconstructs short and long histories from
unperturbed source pixels, applies the frozen C3 five-repeat shuffle plus
reverse/fill only to the long model, runs the real models in 2+1 batches, and
calls the repository's `metric_rows_for_prediction` with the exact history
that was passed to the model. The C3 source/target checks remain active. The
builder exposes batch input/prediction digests, source checks and perturbation
plans; no target enters a predictor.

### C2 reference and dev interface

The first diagnostic reconstructs the C2 two-sample SYN-01 train batch and
compares the real reviewed model_final predictions with
`c2_overfit_reference_metrics.csv`; it separately records float32 and float64
reductions, foreground/motion-region errors and all-black/last-frame-copy
controls. Input-swap and per-frame mean-brightness diagnostics are separate
from, and never mixed into, C3's five perturbations.

The second diagnostic uses the first three general SYN-01 dev groups (3
samples, 3 groups), 2+1 evaluation batches, and the accepted C3 checked path.
A4 records are explicitly `synthetic_fixture` engineering records. They bind
the actual reviewed checkpoint digests, evaluation sample ids/source hashes,
split/config hashes, seed and baseline commit; the A4 `updates` value is the
reviewed checkpoint's real 80, with
`training_performed_in_c4a=false`, and `elapsed_seconds`/`peak_memory_bytes`
describe C4a inference/scoring (CPU) rather than training time or GPU memory.
The `dev_metric` is the actual mean clean full-image MSE on the three
engineering dev groups, not a training-selection metric. The main table has
210 rows and the extended table 270 rows; both pass the checked C3 path and
S-G-D identity checks. This does not define a threshold or a formal lower
bound.

### Commands

From `C4a-v1`, with the reviewed manifest/root supplied as arguments:

```powershell
$env:C4A_CHECKPOINT_MANIFEST = '<reviewed-checkpoint-manifest.json>'
$env:C4A_CHECKPOINT_ROOT = '<reviewed-checkpoint-root>'
python -B -m unittest tests.test_pilot_adapter tests.test_evaluation tests.test_records -v
python -B tools/c4a_validate.py `
  --checkpoint-manifest '<reviewed-checkpoint-manifest.json>' `
  --checkpoint-root '<reviewed-checkpoint-root>' `
  --output '<new-c4a-evidence-directory>'
```

The validator defaults the C2 reference CSV to
`<reviewed-checkpoint-root>/c2_overfit_reference_metrics.csv`; pass
`--reference-metrics` to override it. Checkpoint weights are never copied into
the repository or evidence tree.

### Checked C4a results

Using the C2-v1-env environment (Python 3.13.9, Torch 2.6.0+cu124, NumPy 2.3.5,
CPU single thread):

- Checkpoint manifest: 16 entries verified, all size/SHA-256 valid; only the
  T=2 and T=10 latest checkpoints loaded.
- C2 reference: model_final full MSE reproduced exactly in float32
  (0.023407956585288048 for T=2 and 0.003103092312812805 for T=10); all-black
  0.002525836229324341 and last-frame copy 0.0043843211606144905 matched.
  Float32/float64 full-MSE reduction maximum difference was about 2.75e-9.
- Dev C3 interface: 210 main/270 extended rows, 18 2+1 batches, 3 independent
  source checks, 5 plans per sample, and S-G-D maximum absolute difference 0.0.
  The long-model shuffle effect S on the three dev groups is below 1.8e-9
  in magnitude (near zero); the short model's clean MSE is about 0.0228 and the
  long model's about 0.00256 on these engineering dev groups.
- Both models are worse than all-black in full-image MSE on the train and dev
  engineering checks; the long model is better than last-frame copy but still
  above all-black. Input swap/mean-prediction-frame diagnostics do not worsen
  the score. These engineering diagnostics are consistent with a
  background-dominated, low-early-history-sensitivity predictor; they do not
  demonstrate motion learning and are not a formal or C4 research conclusion.
- Real-checkpoint tests: 13 adapter tests, including checkpoint swap, digest
  and size mismatch, history-only/read-only inference, wrong context, raw
  long-history rejection, 2+1 tail batching, input order/duplicate
  determinism, actual model-input/C3-scoring-input equality, three-group dev
  C3, C2 reference reconstruction and negative checks.
- C3/A4 compatibility suites remain runnable; no upstream or old delivery was
  modified.

### CPU to single-GPU 50-step calibration gaps

C4a does not implement or calibrate GPU operation and gives no rental-cost
estimate. The following are missing interfaces or records before a future
single-card 50-step calibration; the CSV is
`c4a_cpu_to_gpu_gaps.csv` in the evidence:

| area | current C4a/C2 CPU path | needed for single-GPU 50-step record |
|---|---|---|
| device | CPU-only adapter and trainer | explicit GPU device, model/optimizer placement, deterministic device policy |
| RNG | CPU Torch + Python random states | CUDA RNG state, seed, deterministic flags |
| batch | protocol batch 8; reviewed physical batch 2; C4a 2+1 eval | physical batch, accumulation, effective batch 8, OOM fallback |
| time/memory | CPU wall time + tracemalloc | synchronized CUDA timing, warmup, peak allocated/reserved memory |
| checkpoint/resume | CPU model/optimizer/RNG checkpoint state | GPU state mapping, mid-run resume, CUDA RNG/optimizer device migration |
| data | B1 CPU generation and CPU copies | host-to-device transfer policy and per-run source hashes |
| history contract | C4a history-only T2/T10 and C3 checked path | device-aware history validation and mixed-precision/device adapter |
| evaluation | dev-only C3 checked engineering fixture | dev/pilot_check separation, fixed selection schedule, no threshold leakage |
| authorization | C4a only | explicit authorization for GPU calibration and later 1500/3000-step pilot |

C4a is a preparation result only. All its outputs are `synthetic_fixture`
engineering evidence; it does not start C4, execute the 1500-step pilot, build
pilot_check or formal-test data, or make a research conclusion.


The C4a adapter verifies model bindings before inference and checks the training
seed against both checkpoint records. The CPU reference check uses an absolute
tolerance of 1e-6 on float32 MSE values to allow for reduction differences.
This is an engineering check. It does not define an experimental effect size.
The CLI exits with an error on inconsistent references, invalid manifest
checks, unexpected negative-test results, or a failed D identity check.
Without NumPy or Torch, standard-library test discovery skips the adapter
suite. Set both checkpoint environment variables before running the suite.

## C4b-1 v2 offline repair for single-GPU 50-step calibration

C4b-1 v2 is code and CPU regression only. It does not start the 50-step
calibration, use a GPU, access real data, run the 1500/3000-step pilot, build
a pilot_check, use the network or execute Git. It is a preparation result and
still needs a separate, later single-card measurement and signoff.

### Files and preservation

The 50-file C4b-1 v1 baseline is preserved; only four files are changed:

- `temporal_review/c4b_calibration.py`
- `tests/test_c4b_calibration.py`
- `tools/c4b_calibrate.py` (CLI compatibility only where needed)
- `README.md`

B5's `temporal_review/calibration.py` and `tests/test_calibration.py` keep
their existing names and are not overwritten. The new C4b code remains
`temporal_review/c4b_calibration.py` and
`tests/test_c4b_calibration.py`. The C2 trainer, C2 model/loss, B1/B2
generators, C3 scoring, C4a adapter and frozen protocol are unchanged. No
C4a old-weight test, B6 run, C2 training or 80-step run was executed in this
v2 round; the CPU evidence in this round is the C4b v2 suite, dry-run and one-
update CPU smoke. The v1 run remains byte-preserved separately.

### Execution-entry preflight

`run_calibration` now performs a mandatory preflight before any optimizer
update, model construction or condition directory can run:

- Exactly four conditions: SYN-01 and SYN-03, each with T=2 and T=10. Names
  must be unique and match their mechanism/window identity; empty conditions,
  missing windows, duplicate identities and malformed names fail.
- Mode, explicit device, seed 2024, effective batch 8, physical batch, update
  cap (cpu-smoke exactly 1, gpu-calibrate at most 50), per-condition physical
  batch and plan/condition fields must agree.
- Batch count, sequential update indices, batch id uniqueness, sample counts,
  no repeats within a batch, actual `sample_order`, paired T2/T10 sample order,
  paired target digests and paired metadata must match. A one-window reorder
  with a recomputed digest or a single-window physical-batch change is rejected.
- The frozen B1/B2 train generators are regenerated. Every sample must match
  mechanism, train split, group, sample and source identity; origin must be 9,
  target ids 10..19, history must be 0..9 or 8..9, and dtype, shape, range,
  all history/target pixels and the complete 20-frame sequence must match.
  Source and target SHA-256 values are recomputed from little-endian contiguous
  float32 pixels, and actual batch target digests are recomputed from target
  pixels rather than read from stored strings.
- A source validation is outside the per-step training timing and happens only
  in the preflight, not once per update.

A preflight failure performs zero updates, writes an independent
`preflight_failure.json` plus the failed run summary, does not create condition
directories or model/state files, and does not overwrite an existing output
directory. Failure records include config, attempted/completed updates, stage,
field, reason and recommendation.

### Post-update and validation finiteness

Every `optimizer.step` is followed by checks of all model parameters and all
floating optimizer-state tensors. This happens even with `--no-validation`;
the last update is checked too. Validation separately checks every prediction
and chunk loss, and the weighted validation loss. An invalid update is never
counted as a completed update: failure records distinguish `attempted_updates`
from `completed_updates`. A failed condition stops the run before the next
condition and is never saved as a successful calibration state. JSON files use
standard JSON with non-finite values represented by error descriptions, and
CPU `tracemalloc` cleanup runs on all exception paths.

The CPU tests include a simulated optimizer last-step parameter NaN, optimizer
state NaN, validation-only NaN, simulated OOM, a multi-step internal OOM with
one completed update, and a no-validation post-step NaN case.

### Physical-batch limits, warmup, validation and peaks

Every training, warmup and validation forward respects `physical_batch`.
Effective batch 8 with physical batch 3 is processed as 3+3+2 in all three
phases. One warmup pass is defined as one complete effective batch (8 samples,
chunked, no optimizer update); the result records effective-batch passes,
forward calls, actual samples, chunks and seconds. Validation uses one fixed
train batch, split into physical chunks and weighted by sample count; it is a
calibration proxy, not a full dev validation or selection result.

Each update records loss, finite gradient norm, physical chunk sizes,
data-prep/transfer/update/synchronization seconds, and first/stable update
times. Training-segment memory is read after the final update and
synchronization. Whole-process memory is read after the last enabled stage
(validation and/or save) and synchronization, and covers warmup, updates,
validation and save.
CPU GPU-memory fields stay blank; CPU tracemalloc is separate. Simulated-device
tests record actual memory-read and forward-size call order with validation
and save enabled/disabled, not only synchronization count. Physical batches 1
and 3 are tested with no full 8-sample forward in the calibration path, and
the validation proxy is compared with an independent same-weight full-batch
reference.

### Corrected budget

The frozen extension rule is: if either window's last-300-step dev MSE relative
decrease exceeds 5%, with a denominator floor of 1e-12, both windows extend
from 1500 to 3000 updates. It is documentation/formula only and implements no
pilot decision.

Each 1500-update segment costs
`1500*t_update + 10*t_validation + 10*t_save` per condition. Validation and
save are itemized inside that segment and are not added a second time. Four
start segments total 6080, six with SYN-02 additions total 9120, and six plus
one extended pair (two incremental segments) total 12160 at virtual unit
times. Rate fields are per condition and window; SYN-02 remains unmeasured and
null. The 50-step calibration updates, warmup, one-train-batch validation
proxy and calibration-state save are separate terms counted once, not full dev
validation costs. No rental price, hardware price or CPU timing is substituted
for GPU time.

### CPU regression results

Environment: C2-v1-env, Python 3.13.9, Torch 2.6.0+cu124, NumPy 2.3.5, CPU
single thread, `CUDA_VISIBLE_DEVICES=-1`. No GPU, rent, 50-step calibration,
1500/3000-step pilot, network, Git, real data, B6, C2 training or C4a old-weight
test was run.

- `tests.test_c4b_calibration`: 37 passed, 0 skipped, 0 failed.
- Full dry-run: four paired conditions, 50 planned updates and 400 planned
  samples per condition, physical batch 8; no weights.
- CPU smoke: effective batch 8, physical batch 3 (3+3+2), one update per
  condition; all four conditions completed. GPU metrics remained null.
- v1/v2 comparison used the same sample order, initial digest, training loss,
  gradient norm and final digest for all four conditions. The maximum
  validation-proxy difference was 9.31e-9, caused solely by v1's one 8-sample
  validation forward versus v2's 3+3+2 weighted reduction.
- The counterexample/call-trace probe shows preflight failures for empty,
  physical-mismatch, unpaired, target-pixel, frame-shift, history-future and
  origin mutations; no model forward occurs. The normal trace shows warmup
  3+3+2, training 3+3+2, training peak read, validation 3+3+2 and the later
  whole-process peak read. The no-validation trace omits validation forwards.

### Retained C4a diagnostic motivation

C4a's accepted SYN-01 dev engineering check found full-image MSE 0.02284416
(T=2) and 0.00256298 (T=10), against 0.00201523 all-black. Its post-hoc first
two-step MSE was 0.10543296/0.00256340 and steps 3–10 were
0.00219696/0.00256287. S was about 1.13e-9, G about 0.02028118 and D about
-0.02028118. These remain C4a diagnostics only, not a threshold, primary-metric
change, sample reselection or motion-learning claim. C4b-1 v2 keeps the full
ten-step MSE and does not delete first-two-step predictions.

### Integration checks

The integrated preflight rebuilds the batch IDs and ordered sample IDs from
seed 2024 and the verified training samples. It rejects coordinated changes
to both windows even when their target digests have been recomputed.
The budget calculator rejects a second extension of the same mechanism.
The two additional regression tests supplement the 37 delivery tests above.

### Future command

After separate authorization and device selection, the future command remains:

```powershell
python -B tools/c4b_calibrate.py --mode gpu-calibrate --device cuda `
  --output '<new-calibration-evidence-directory>' `
  --train-group-limit 8 --physical-batch 8 --max-updates 50
```

That command was not run. Real GPU timing, GPU peak allocated/reserved memory,
CUDA RNG behavior and OOM recovery remain to be measured on the selected card.

## C4b-3 v1 independent paired pilot trainer

C4b-3 is the offline trainer for the four-window SYN-01/SYN-03 pilot and the
optional explicit SYN-02 pair. This delivery is **not yet accepted** and has no
GPU measurement, no real 1500-step or 3000-step run, no sealed-data result and
no `pilot_check` access. C4b-2 calibration is still pending; its real memory and
time are not used here. Codex/acceptance review is the next gate.

### Source, files and preservation

The code root was extracted from `C4b2-4090D.zip` under `c4b2/code` (50 files,
manifest commit `b4d2e932b8f992300a38e8097c8a66af546d6cf0`) and every one of
the 50 manifest SHA-256 values was checked. The C4b-3 delivery has 54 files:
49 baseline files are unchanged, `README.md` is this section's only modified
baseline file, and four files are new:

- `temporal_review/pilot_data.py` - real/fixture plans, A4 identity and hashes,
  cross-split validation, deterministic schedule and lazy CPU group cache.
- `temporal_review/pilot_training.py` - paired pilot trainer, full-dev
  selection, checkpoints, extension/resume and strict failure records.
- `tools/c4b_pilot.py` - CLI with default dry-run, separate cpu-smoke and
  explicit CUDA pilot-train.
- `tests/test_pilot_training.py` - offline regression suite.

No C4b1 v2 source directory, old checkpoint, C4b2 calibration checkpoint,
C4a reviewed weight, C2 `Trainer` state or repository upload is used. No Git,
network, GPU, real data, `pilot_check`, perturbation, confidence interval,
paper plot or G1 decision is involved.

### Data and plan

The data layer imports the frozen B1 SYN-01/SYN-02 and B2 SYN-03 generators and
the A4 identity fields. Real plans use 1024 train groups and 128 dev groups per
mechanism, base seeds 1101/1102, SYN-01 one member per group and SYN-02/SYN-03
pairs. Only the train and dev splits are generated; `pilot_check` is never
read. The plan validates train/dev cross-split uniqueness and trajectory
isolation, time axes, content, member weights and A4 rows. It retains complete
groups, source and sample identity, source/protected-tail/target pixel hashes,
split digest, plan digest, the schedule algorithm, the full planned per-update
schedule for each mechanism (sample IDs, batch IDs, sizes and target digests)
and the schedule digest. The real dry-run plan files are large by design.

The schedule is the stable sample-id base order plus a deterministic per-epoch
shuffle keyed by training seed 2024 and mechanism. Both windows of a mechanism
use the same reconstructed schedule. A resumed run reconstructs the expected
sample and batch sequence from the plan and seed; modifying both windows' saved
order in the same way is still rejected. The training input is history only:
frames 8..9 for T2 or 0..9 for T10, with the shared target 10..19. The data
loader regenerates groups on demand, validates pixel/target hashes at load and
keeps only a bounded CPU cache; it never moves the whole library to the device.
Training uses effective batch 8 and a physical batch of 1..8 for both training
and full dev evaluation, with actual sample-count weighting.

### Trainer, selection and extension

The model is the upstream single-layer 32-channel 3x3 ConvLSTM, FP32, with no
AMP and with TF32/CUDA deterministic settings made explicit and recorded. The
optimizer is AdamW with learning rate 0.001 and weight decay 0.01. There is no
augmentation and no teacher forcing. The training loss is equal-pixel MSE over
all ten future frames. The verified gradient-accumulation helper from the
integrated C4b code is reused; the C2 CPU `Trainer` and C4a old-weight loader are
not used. Backend, device, randomness, versions and per-update loss, gradient
norm, sample order, peak memory, data/transfer/update timing and RNG are logged.

The initial target is 1500 updates per window. Full dev is evaluated without
gradients at the step-0 diagnostic and every 150 updates (and at the final
target). Each sample is first averaged over the ten prediction steps, members
are averaged equally inside a group, then groups are averaged equally. Best is
the lowest dev MSE with strict improvement, so ties keep the earlier update.
Per-step MSE, sample/group counts, all-black and last-frame-copy controls are
saved for diagnosis but never select weights. The first two prediction steps
are retained. Next-150-step evaluation, the best checkpoint and the full
original dev curve are preserved.

After both windows finish at 1500, the ratio
`(MSE1200 - MSE1500) / max(MSE1200, 1e-12)` is computed for each window. Any
window strictly above 5% marks both windows for extension, writes the basis and
stops. Automatic extension is never performed. The explicit continuation command
loads each window's 1500 `latest` checkpoint (never `best`), continues both to
3000 and checks the same ratio at 2700/3000; still-improving either window is
reported as budget-limited. Best-from-start, single-window and repeated
extension are rejected. The source latest, source best, original curve, window
identity and data fingerprint are verified on resume.

The pilot checkpoint schema is `c4b3-pilot-checkpoint-v1` and is distinct from
C4b calibration state and C2 checkpoints. Latest and best files are written
atomically and listed with run-relative paths and SHA-256 in window/run
manifests. A checkpoint contains config/data fingerprint, mechanism/window,
model/optimizer states, RNG, update/sample position, consumed sample/batch
history, dev/train logs association, save history, historical best, source and
environment. Missing or non-finite checkpoints, wrong windows, wrong plan/data,
fixture-to-real, old calibration payloads and best-to-resume are rejected.
Failures write a strict separate failure record with stage, attempted/completed
updates and cause; the CLI exits non-zero and stops the pair. OOM never changes
only one window.

### Commands and dependencies

Run from the code root. The default mode is dry-run and plans the three
mechanisms at their real sizes. It writes only plans and a summary:

```powershell
python -B tools/c4b_pilot.py --mode dry-run --output '<new-dry-run-directory>'
```

The CPU smoke is the separate synthetic fixture (SYN-01, 8 train groups, 3 dev
groups, physical batch 3, one update per window, small dev evaluation). It uses
the real ConvLSTM only for this smoke. It writes a fixture record type and cannot
be used as a real resume source:

```powershell
python -B tools/c4b_pilot.py --mode cpu-smoke --output '<new-fixture-directory>' --physical-batch 3
```

Real training requires **explicit** `--device cuda`, one mechanism and a new
output. It never auto-starts and never falls back to CPU. The future command
has not been run:

```powershell
python -B tools/c4b_pilot.py --mode pilot-train --mechanism SYN-01 `
  --device cuda --physical-batch 8 --output runs/pilot/<new-run-id>
```

The explicit extension command is only valid after an initial run whose
`extension_decision.json` marks both windows:

```powershell
python -B tools/c4b_pilot.py --mode pilot-train --mechanism SYN-01 `
  --device cuda --physical-batch 8 --resume-dir runs/pilot/<initial-run-id> `
  --extend --output runs/pilot/<new-extension-run-id>
```

SYN-02 must be selected by its explicit `--mechanism SYN-02` value; the initial
pair remains SYN-01 and SYN-03. `--mechanism all` is dry-run only. Output
directories are never overwritten. The two target platforms use the same source
and commands: Windows in the existing `C2-v1-env` (Python 3.13.9, Torch
2.6.0+cu124, CUDA 12.4 build in this offline environment, with CUDA masked), and
the Linux single-4090D target with Python 3.12, Torch 2.8.0 and the CUDA 12.8
build. The trainer uses the installed Torch/NumPy stack; it does not require or
install a CPU-only Torch build. No package installation, network operation or
GPU operation was performed here.

### Checked results and limits

The offline suite has 22 tests and covers plan counts/identities, 3+3+2 against
a full batch, dev tail and hand group means, object-independent same
initialization, target misalignment, coordinated window reordering, cross-split
duplicates, non-finite updates and checkpoints, simulated OOM, overwrite
refusal, exactly 5%, slightly above 5%, denominator floor, single-window trigger
of both-window extension, tie-earlier best, second extension and single-source
rejection, wrong-window/calibration/best resume, fixture-to-real rejection,
continued-versus-resumed final weights/order/logs, and the CLI's explicit
mechanism/CUDA boundaries. The dry-run and CPU-smoke evidence are in
`<evidence-directory>`; the CPU smoke is the only real-ConvLSTM run
and is one step per window in the separate fixture.

Unverified on this host: real RTX 4090D time, allocated/reserved memory, CUDA
RNG stream, GPU OOM recovery, full 1500/3000-step statistics, C4b-2 calibration
results, C4a old-weight compatibility, real-data/sealed evaluation,
`pilot_check`, perturbations, intervals, plots, G1 and C4b-2. This round does
not run B6, C2 training, C4a old-weight tests, real 50-step calibration,
1500/3000 pilot or any GPU path.

## C4b-3 v2 targeted repair

C4b-3 v2 fixes the four issues from the v1 acceptance while preserving the v1
code and evidence. The C4b-2 4090D calibration passed; this v2 work itself has
no real GPU run, no real 1500/3000 run and no `pilot_check` access. It is not
accepted yet and is returned for Codex review.

### Scope and unchanged plans

`C4b3-v2` is copied from the 54-file v1 tree and the 34-file v1 evidence is kept
as `v1-baseline` inside the v2 evidence. Only `README.md`,
`temporal_review/pilot_training.py`, `tools/c4b_pilot.py` and
`tests/test_pilot_training.py` changed; `temporal_review/pilot_data.py` and all
other upstream files are unchanged. The v2 dry-run plan files for SYN-01,
SYN-02 and SYN-03 are byte-identical to v1: sample definitions, sample order,
split/schedule digests and plan digests are unchanged. No old v1 evidence was
overwritten.

### Device and optimizer order

Both fresh and resume paths move the complete model (parameters and buffers) to
the target device **before** constructing the optimizer. The constructor then
checks optimizer parameter identity, AdamW hyperparameters and optimizer-state
devices. Resume loads model/optimizer state on the target and moves optimizer
state tensors to that device, with the framework-legal CPU `step` scalar
allowed. Model and buffer/parameter/input devices are checked and recorded;
the finite/digest checks are skipped only for the meta-device test harness.
The optimizer must reach the model parameters by identity, not a copied list.
A changed learning rate/weight decay or other training identity is rejected
before any update, and the loaded model digest is checked. The two windows
still have equal initialization within one environment but independent models,
optimizers and states; no initialization digest is hard-coded across
environments.

The test suite records the separate `model -> to`, optimizer construction,
state load, first validation and training order for new and resumed windows.
A meta-device test reproduces the v1 failure mode and now sees meta input and
meta model parameters. The new explicit `--mode gpu-smoke --device cuda` entry
uses the same trainer/model/full-dev/training/save path on the SYN-01 fixture
(8 train groups, 3 dev groups, one update per window, physical batch 8). It
refuses when CUDA is unavailable, records the real device/input/parameter
information, timings and memory, and has the independent record identity
`pilot_gpu_smoke_run`; it is never a pilot source. The CPU smoke retains
physical batch 3 and `pilot_cpu_smoke_run`.

### Entry validation and frozen protocol

`run_pilot` now validates the completed plan and its schedule before any model
or update. Reversed or coordinated window order, wrong schedule target digests
or plan/config seed mismatches are rejected with zero updates and a root
`failure.json`. Non-fixture runs are bound to 1024 train/128 dev groups, base
seeds 1101/1102, training seed 2024, effective batch 8, physical batch 1..8,
dev every 150, initial 1500 or explicit 3000 extension, AdamW lr 0.001 /
weight_decay 0.01, CUDA and the default upstream model/AdamW factories. Fixture
runs keep the targeted custom values needed by CPU/GPU smoke and tests.

### Resume, extension, best and curves

Resume validates the plan, window, full configuration, optimizer
hyperparameters, model summary and optimizer/model state before updates. The
explicit extension preflight validates both source windows before starting
either: the source run, plan, latest and best roles, relative paths,
SHA-256, configuration, data identity, update/sample counts, exact 1500-step
latest, complete 150-update dev points (step 0 retained but never selectable),
unique finite curves, full train/dev/save logs, recomputed historical best and
recomputed extension basis. Forged decisions, omissions, duplicates,
non-finite curves, missing/swapped best, single-window sources and a second
extension are rejected. An unrefreshed source best is copied byte-for-byte and
verified against the source SHA and new manifest; the new output directory is
never overwritten.

The ratio rule now uses `Decimal(str(value))` for the difference and compares
against `0.05 * max(base, 1e-12)`. Thus `0.01 -> 0.0095` is not an extension;
`0.0094` is; the denominator floor and the 1500/3000 budget check use the same
implementation.

### Failure records and timing

Failure records are written for plan/config, initialization, source restore,
initial dev, training, subsequent dev, save and summary stages, with mechanism,
window, attempted/completed updates, stage and cause. Both window and run-level
records exist where applicable. A failed stage stops the pair and the CLI exits
non-zero without overwriting an old output. The duplicate final latest save was
removed while preserving checkpoint recovery and earlier-tie best selection.
Per-window and per-update records carry data-preparation, transfer, update and
synchronization timing plus complete-dev and save overhead; the run manifest has
the full-flow wall time and phase sums for cost estimation.

### Commands and evidence

Future GPU smoke command (not run here; requires an available CUDA device):

```powershell
python -B tools/c4b_pilot.py --mode gpu-smoke --device cuda `
  --physical-batch 8 --output runs/smoke/<new-gpu-smoke-run>
```

The future real pair command and explicit extension command remain as in the
v1 section, with the v2 validation. The local v2 checks use `C2-v1-env` with
`CUDA_VISIBLE_DEVICES=-1`: 33 tests pass, three real-size dry-run plans are
byte-identical to v1, and the two-window CPU smoke runs in the independent
`pilot_cpu_smoke_run` identity. No GPU, 50-step calibration, real 1500/3000
run, sealed data, `pilot_check`, C4a old-weight test, B6 or C2 training was
executed. The v2 evidence contains the v1 baseline, fix probe, plan comparison,
test log, CPU smoke, source-preflight construction and unverified limits.

### Pilot integration checks

The pilot trainer resolves the selected CUDA index before comparing devices.
Both windows must have identical initialization digests before training.
The trainer rechecks the optimizer settings after loading state and reports
failure counts for the affected window. Four additional offline tests cover
these cases. A physical GPU smoke run is still required to verify placement
on the target machine.

## Frozen-weight motion diagnosis (C4c-D1)

Run the diagnostic from the project root with a local copy of the original
1500-step result archive. Keep its original filename. The diagnostic checks
the archive digest and the training code at commit f6e9b45. It reports any
text files that match only after line-ending conversion. The two configuration
files retain byte-level checks. Run the diagnostic at this revision if later
changes to the training code cause a mismatch.

```text
python -B -m unittest tests.test_c4c_diagnose -v
python -B tools/c4c_diagnose.py --result-zip "<result-directory>/c4c-1500-20261218-201037-1602.zip" --output-dir "<new-directory>"
```

Optional independent references are supplied with --expected-recomputed
and --expected-checks. The latter compares G and the 5% screening threshold
for both mechanisms. The diagnostic writes per-sample and per-step tables,
model digests, a gradient breakdown, summary.json and diagnosis.md.
A changed pixel differs from the final observed frame by more than 1e-6.
The mask is used only for offline analysis. Error shares over pooled pixels
and means of group-level shares have different denominators. The gradient
comparison covers only the first eight training groups per mechanism at
the saved best weights and at local initialization. The local initialization
can differ from the original GPU initialization.

## Paired pilot training with MSE or BCE

Use `--train-loss mse` (default, v1.0) or `--train-loss bce_logits` (v1.1).
Both objectives use the same sample plan, initialization, optimizer and
ten-step rollout. The output head produces logits once per step. The next
step receives the sigmoid frame with gradients retained. BCE uses continuous
float32 grayscale targets in [0, 1] and a mean over all samples, forecast
steps and pixels. With physical batches of 3, 3 and 2, the three means are
weighted by 3/8, 3/8 and 2/8 before a single AdamW step.

Use a fresh output path per run. The following CPU commands test both
contexts on the SYN-01 fixture. Run these from the repository root with the
training environment installed.

```bash
python -B -m unittest tests.test_pilot_bce tests.test_pilot_training -v
python -B tools/c4b_pilot.py --mode cpu-smoke --device cpu --mechanism SYN-01 --physical-batch 3 --output runs/smoke/mse
python -B tools/c4b_pilot.py --mode cpu-smoke --device cpu --mechanism SYN-01 --physical-batch 3 --train-loss bce_logits --output runs/smoke/bce
```

For a separate CUDA fixture use the following command on a CUDA host.

```bash
python -B tools/c4b_pilot.py --mode gpu-smoke --device cuda --mechanism SYN-01 --physical-batch 8 --train-loss bce_logits --output runs/smoke/bce-gpu
```

For paired development runs, first verify that the plans, initial parameter
digests, first sample IDs and target digests match the MSE controls on the
same platform. Then use the pilot commands above with explicit
`--train-loss bce_logits` and separate output directories. Use the same loss
flag when extending from a verified source run. Fixture outputs cannot serve
as pilot checkpoints.

Training logs record the objective as `loss` and the sigmoid-frame MSE from
the same forward pass as `train_mse`. Compare models on full ten-step dev MSE.
Raw BCE and MSE objectives have different scales. Best selection and the
strict 5% paired extension rule both use dev MSE.

Recovery checks the run, windows, training records, latest checkpoint and
best checkpoint for consistent loss identities. A legacy MSE history retains
its original records. Its prefix metadata includes the source checkpoint
digest, window, mechanism, length and a digest of the records. Later records
require the current fields. Unmarked mixed histories are rejected. Resume
those runs from the original legacy MSE source. BCE always starts from a
fresh initialization or a matching BCE latest checkpoint. The frozen D1
diagnostic remains specific to its original run.

## Paired public development training

`temporal_review.public_loader.block(root, dataset, role)` reads a digest-bound
train/select bundle. The video arrays and original dataset files are kept
outside Git. The CPU integration tests use generated tensors and need none of
those files. Run them in an environment with the training dependencies.

```sh
python -B -m unittest tests.test_public_training tests.test_window_selection -v
```

For the seed 2024 run, form epochs by sorting the zero-based training row
indices by (SHA-256 bytes of the UTF-8 string
`public-v2.1|{dataset}|2024|{epoch}|{index}`, index), starting at epoch 0.
Concatenate epochs and take 24,000 positions. Both windows and architectures
use that identical order in batches of eight. Dataset names are `MovingMNIST`
and `KTH`. `public_training.train_case` requires the model spec, bound train
and select blocks, ordered index list, expected initial state digest, fresh
output directory and explicit torch device. The default interval saves a
checkpoint and per-video, per-horizon MSE at step 0 and every 150 updates.
Each checkpoint includes optimizer state and the next sample offset.

The selection score averages horizons, then windows within each independent
unit, then units equally. `window_selection.choose_pair` consumes two complete
21-point chains, short first. Pass dictionaries with `step`, `mse`, `ready_s`
and a budget of 1500 or 3000 updates. Ready time includes validation and
checkpoint writing. The common time limit is the earlier budget endpoint.
Only fully available candidates count. Equal errors favor the earlier step.
These scores select checkpoints on development data. Evaluation on withheld
data is separate.

### Reproducing paired training orders

Use `temporal_review.public_schedule.training_order(dataset, seed)` for the
ordered training rows of the fixed development split. Dataset names are
`MovingMNIST` (512 rows) and `KTH` (3,415 rows). Training seeds are 2024,
2025 and 2026. These schedules specify inputs and do not imply completed
training. Keep the row order of the underlying data manifest unchanged.
Each epoch sorts zero-based indices by the SHA-256 of the UTF-8 string
`public-v2.1|{dataset}|{seed}|{epoch}|{index}`, breaking ties by index.
Concatenate epochs starting at zero and take 24,000 positions. Split this
stream into 3,000 consecutive batches of eight, retaining partial epochs.
Use the same stream for both architectures and both history lengths.
Training seeds also control initialization. The history shuffle seed stays
at 2024 across models and runs. To check all six orders against the frozen
little-endian uint16 byte digests, run
`python -B -m unittest tests.test_public_schedule`.

### Audit paired checkpoint selection from logs

Run `python -B tools/verify_training_matrix.py` to print a 24-row CSV.
NumPy and the checked-in training and selection logs suffice. Each run
has 3,000 updates and 21 candidates including initialization. The script
rebuilds ten-horizon MSE with equal weight per selection unit, breaks ties
by earlier step, and checks both windows against the saved decision rules.
The last-300-update flag marks a relative improvement above 5%. A flag
does not change the selected step. Each pair shares one policy decision.
This verifies the numerical choices only. It cannot authenticate private
checkpoint bytes or establish performance on unseen videos.
Run `python -B -m unittest tests.test_training_matrix` for regression checks.

### Nine-person KTH breakdown from paired error arrays

`temporal_review.kth_profiles.kth_profiles` accepts a precommitted ordered
clip list, the observed list, a float64 squared-error array shaped
`[clips,9,10]`, an input-only boolean motion mask and the frozen shuffle
window (2 or 10). Each list contains triples of clip ID, subject and action.
The nine channels are short, long, five shuffles, reverse and fill. Only the
five shuffles enter the mean perturbed error. The function checks coverage
of all 54 subject/action combinations. It weights subjects equally and
recomputes the better fixed window after each subject omission.

The caller must independently bind the expected roster, row order, policy
actions and error arrays before aggregation. This function cannot detect
the same omission in two lists derived from the same incomplete export.
Run `python -B -m unittest tests.test_kth_profiles` for artificial examples.
These fixtures contain no benchmark scores or videos.

### Memory-bounded paired policy replay

Use `temporal_review.paired_policy_replay.replay_policies` to independently
check the four clean-window risks, gains, intervals and hypothetical costs
from numerical arrays. Pass float64 MSE in shape `[clips, 2, 10]`, contiguous
integer unit labels starting at zero, an input-derived Boolean motion mask,
and the frozen selection signal and selection copy MSE. The input columns
are short then long. Output vectors use short, long, shuffle and motion order.
The 2,000 paired unit bootstrap draws use seed 731 and bounded chunks. Each
draw chooses its own better global fixed reference. The main rule uses a
strict 5% threshold and no penalty. The cost curve varies both the threshold
and the penalty. Run `python -B -m unittest tests.test_paired_policy_replay`.

## Per-frame metrics on the prediction device

`temporal_review.device_metrics.frame_errors(pred, target)` accepts float32
tensors of shape `[B, 10, 1, 64, 64]` in [0, 1] on the same CPU or CUDA device,
with 1 to 8 sequences. It returns float64 `[B, 10, 3]` scores in MSE, MAE and
SSIM order. The two independently callable parts are `mse_mae` and `ssim`.
For SSIM, use valid 11 by 11 Gaussian windows (sigma 1.5), population
moments, data range 1 and constants 0.01 squared and 0.03 squared. Each
frame contributes the mean over 54 by 54 valid centers. This module performs
no training, sample selection or aggregation across videos. Run
`python -B -m unittest tests.test_device_metrics` for the CPU comparison to
a NumPy two-dimensional filter. These CPU tests do not establish hardware
equivalence or GPU performance.

## Input integrity checks

`temporal_review.input_audit` provides model-free readers for time-major
uint8 arrays and for KTH annotations and clips. The caller supplies approved
local inputs, expected identities, and historical digest records. Inspect
the full ZIP inventory first and read only the selected members. Derive
the expected window order from annotations before decoding. One-based
inclusive segments use stride 20. Segment digests cover the full segment,
including the final frames left over after windowing. Pixel digests use
little-endian float32 in time, channel, row and column order.

`temporal_review.input_identity.audit_identity(expected, rows, prior)`
requires the complete ordered sample IDs. Counts compare like fields
(whole clip, protected suffix and future) within one dataset. A connected
component is labeled by its smallest row index. Components report exact
matches only. They cannot establish that unpublished source images or
trajectories are independent. Keep all records and inspect hold flags
before using any data. A successful file check gives no scoring permission.

Run the artificial tests without any dataset or GPU using NumPy and the
standard library from the repository root.

```bash
python -B -m unittest tests.test_input_identity tests.test_input_audit
```

## History-only motion measurements

`temporal_review.history_only.audit_history(expected, batches)` checks a
one-pass stream of independent history arrays. Supply an ordered list of
`(clip_id, tail_sha256)` pairs and batches of `(ids, x)`, with IDs in
the same order. Each `x` must own its memory, be C-contiguous and contain
little-endian float32 values in [0, 1] with shape `[B, 10, 1, 64, 64]`.
Copy the ten input frames before passing them to this interface. A slice
can otherwise retain its full parent array, including targets.

The function checks the last two frames against the supplied digest and
returns one float64 motion measurement and one ten-frame history digest
per clip. Motion is the mean absolute pixel difference between frames 8
and 9 after converting both frames to float64, using zero-based indexing.
Check the returned full-history digests against the frozen record when
replaying decisions. Ownership checks alone cannot prove frame provenance.
The test cases use only in-memory arrays.

```bash
python -B -m unittest tests.test_history_only
```

### Paired speed checks

[Reproduce the procedural tests and identity lists](REPRODUCIBILITY.md#additional-moving-mnist-source-and-speed-checks).
The additional Moving MNIST checks isolate a change in motion within eligible
pairs. The current commands validate sampling and arithmetic with no new
trained-model results.

### Residual predictor and screening cost checks

The offline smoke test generates moving shapes in memory. It exercises the
two-slot and ten-slot models with a common two-frame Horn–Schunck forecast,
zero initial residual, and a separate optimizer for each fit. After a save
and reload it checks the next minibatch, optimizer state, and model weights.
The measured times are specific to the device and the fixture sizes. They
do not estimate accuracy on real videos. The package contains no videos
or trained weights.

From the repository root with NumPy and PyTorch installed (tested on CPU
with NumPy 2.3.5 and PyTorch 2.6.0), run

```bash
python -B -m unittest tests.test_screen_cost tests.test_ucf_engineering tests.test_flow_residual
python -B -m tools.ucf_calibrate --cpu-smoke
```

The smoke test uses 16 training fixtures, 9 validation fixtures, and two
updates per timing replicate. It deliberately does not output a deployable
prefix. For an action-balanced calibration at the actual split sizes,
append `--layout counts.json`. This optional JSON object must contain exactly
`train_counts` and `selection_counts`, each a list of 101 positive integers
in the same sorted action order. The maxima are 14 and 3, respectively.
Only generated clips are used. The supplied counts replace both default
fixture sizes, including in CPU mode. Every validation pass averages over
groups within each action, then equally over actions. The output records
a digest of the canonical counts, batch count, and final batch size.
Run `python -B -m unittest tests.test_ucf_calibrate tests.test_ucf_layout`
to check the weighted path and the final partial batch.

The CUDA calibration path targets the Linux PyTorch stack in
`requirements-public.txt` on one RTX 4090 D. It accounts for five additional
permutations when clean losses already exist. Recomputing clean predictions
is timed separately. An empty prefix means that the measured allowance
could not accommodate 150 updates and both validation passes.

The offline unit tests for `ucf_engineering` use simulated member headers.
Applying its memory reader to a real single-member RAR4 slice requires
a compatible libarchive library and FFmpeg. It checks native cadence
and full-frame continuity before extracting a central 20-frame window.
The horizon is ten frames, so the elapsed time depends on the source rate.

### Rebuild the UCF101 group roster

Download the [UCF101 action recognition split lists](https://www.crcv.ucf.edu/wp-content/uploads/2019/03/UCF101TrainTestSplits-RecognitionTask.zip).
The following commands need only Python's standard library and the text
archive. They do not open any videos.

```bash
python -B -m unittest tests.test_ucf_roster
python -B -m tools.ucf_roster UCF101TrainTestSplits-RecognitionTask.zip --output candidate-groups.csv
```

The optional output must be a new file. Omitting `--output` checks the
roster in memory. The program verifies the split ZIP and the study CSV
against their recorded SHA-256 digests. The expected CSV digest is
`522efc848bba7139922482706ee340b46a0398f7f28389deee6f7facdeb61d34`.

Split 01 keeps seven groups per action for evaluation. Within each
action the 18 remaining groups are ordered by the SHA-256 of
`ucf-meta-v1/group/<action>/gNN`. The first group is for engineering,
the next three for selection and the remaining 14 for training. For
each group the representative minimizes the digest of
`ucf-meta-v1/clip/<action>/<filename>` using the original spelling.
This produces 2,525 representatives before source eligibility checks.
Action labels define the sampling and averaging strata. The predictor
only receives video inputs. A failed representative is never replaced.

### Offline eligibility checks for grouped UCF101 clips

Run the unit tests without the source archive or a GPU.

```bash
python -B -m unittest tests.test_ucf_eligibility tests.test_ucf_engineering tests.test_screen_cost
```

The `temporal_review.ucf_eligibility` module takes preselected groups and
a verified archive inventory. Call `join_roster(rows, inventory, limit)`
with CSV records and the archive length in bytes. It requires 14 train,
3 selection, 1 engineering and 7 evaluation groups per action. Preserve
the original directory and file spelling, including the single case
difference in HandstandPushups.

For a verified AVI member in memory, `inspect(avi, ffmpeg, deadline)`
checks the packet index and native timeline first. `deadline` is an
absolute time from Python's monotonic clock. A gap must be accounted
for within the declared frame span to qualify as a source exclusion.
Unexplained failures stop processing. Each eligible clip has two
independent crop checks and hashes for the AVI, central window, history,
last two frames and future. No model runs in these checks.

Pass one record per group to `audit(picks, records)` with the member name,
CRC and role attached. Preserve excluded groups in the original counts.
Read the returned status before using a roster. Exact matches across groups
and missing actions require review. A single eligible evaluation group in
any action limits the results to descriptive estimates. Exact hashes
cannot establish actor independence. The combined audit is for checking
eligibility only. Training and model selection must each receive a separate
role-specific input list.

### Calibration counts after source checks

Only use `calibration_layout(report, actions)` from
`temporal_review.ucf_layout` after independently reconciling the
eligibility summary with the expected members. It rejects a missing action,
a single remaining evaluation group in any action, or unresolved overlap.
Its `payload()` contains just training and selection counts in sorted
action order. It excludes all evaluation counts, file identifiers and images.

`selection_mean` takes a flat vector of per-group losses, sorted by action,
then group. Compute the mean within each action before averaging the 101
means. When only one of three groups survives in an action, its remaining
group represents that whole action. The tests compare the arithmetic
against exact fractions and the paired selection analysis on synthetic
arrays. The original 1,414/303 timing example above assumes complete
coverage. Its measured budget does not carry over to a different layout.

```bash
python -B -m unittest tests.test_ucf_layout tests.test_group_comparison
```

### G4L UCF101 train/select entry

`configs/ucf_g4l_v1.json` freezes the G4L train/select contract. It binds the
UCF101 metadata manifest, the 1,390 train members and 298 selection members,
the 2/10-frame windows, seeds 2024/2025/2026, batch size 8, 3,000 updates,
150-update checkpoints, Horn--Schunck offsets from the final two history
frames, unclipped residual MSE for training and clipped action-balanced MSE
for selection. The config SHA-256 is
`5533b61996400e5969bc08fd434c561df04ac64273173847cbd900e6507be4ea`.

The manifest and cache APIs have no evaluation or test role. A cache build
reads only the pinned RAR members for `train` or `selection`, decodes frames in
memory, verifies archive and pixel hashes, then writes a new cache. A changed
archive leaves the partial directory for inspection and fails closed. Training
requires completed train and selection caches and writes one run directory
without overwriting an existing directory.

Run the synthetic engineering check without UCF101 data or a GPU.

```bash
python -B tools/ucf_train.py smoke
python -B -m unittest tests.test_ucf_public tests.test_ucf_training
```

The real entry points are intentionally explicit. They require a previously
audited manifest and an existing archive or cache. No command downloads data,
opens evaluation members, or retries a failed pass.

```bash
python -B tools/ucf_train.py cache --manifest study-manifest-v2.json \
  --archive UCF101.rar --role train --output cache/train
python -B tools/ucf_train.py cache --manifest study-manifest-v2.json \
  --archive UCF101.rar --role selection --output cache/selection
python -B tools/ucf_train.py train --manifest study-manifest-v2.json \
  --train-cache cache/train --selection-cache cache/selection \
  --seed 2024 --window 2 --device cuda --output runs/seed2024-w2
```

The example does not grant permission to use an evaluation split. Formal
evaluation and any GPU run remain separate authorization decisions.

### G5 standard-forecaster replication

`configs/standard_replication_v1.json` and
`temporal_review/standard_training.py` define the frozen standard-model
replication requested by the first Weak Reject review. The adapter follows the
SimVPv2 gSTA implementation at commit
`eecf8a3078f0a178dbc7b28723da20f94ce36985` and records its Apache 2.0
provenance in `third_party/`. It reads only the existing public-v2
`train-select-1` bundle, supports KTH and Moving MNIST, both context windows,
three seeds, and the 3,000-update budget with 150-update checkpoints.

The two-frame interface uses explicit temporal and skip projections to produce
the fixed ten-frame horizon. The resulting parameter count is reported per
window. This is an adaptation for the frozen protocol, so it must be described
as a SimVPv2-style audited adapter rather than silently claimed to be an
unchanged upstream training script. The standard model is a replication check,
not evidence that the original lightweight result has already generalized.
