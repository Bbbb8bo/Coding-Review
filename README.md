# Coding-Review

A3 bootstrap checks and A4 synthetic-fixture record interfaces for a temporal
video-prediction study. A3 provides a portable pilot configuration, a
read-only artifact-location check, and standard-library unit tests. A4 adds
validated split manifests, run manifests, long-form metric tables, batch
checks, and evaluation pairing for synthetic-fixture pilot records.

All A4 data are `synthetic_fixture`. This stage does not implement models,
perturbation generation, metric computation, statistical analysis, or formal
test access, and no example or fixture is a research result. It does not claim
that GPU training or a paper has been reproduced.

## Requirements

- Python 3.11 or 3.12 using only the standard library (`tomllib`, `pathlib`,
  `argparse`, and `unittest` are part of it).
- `.python-version` records `3.12.16` as the reference interpreter for local
  reproduction. The supported range remains Python 3.11 and 3.12.
- `requirements-bootstrap.txt` contains comments only; the bootstrap stage has
  no third-party dependencies, so there is nothing to install.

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

No `pip install` step is needed. Run the commands below from the repository
root; spaces and non-ASCII characters in the working directory and its parents
are supported.

```text
python -B -m temporal_review.bootstrap --config configs/pilot.toml --root "../本地科研 空间" --check
python -B -m unittest discover -s tests -v
```

`--root` may be absent and is never created by the bootstrap check. `--config`
and `--root` are resolved relative to the caller's current working directory;
the four values under `[paths]` are resolved relative to the root.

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

## Tests

`python -B -m unittest discover -s tests -v` runs the retained A3 tests and the
A4 record tests. The suite uses standard-library temporary directories, checks
CLI exit codes and stdout through subprocesses, exercises Unicode and
space-containing paths, covers the complete main comparison (three samples,
70 rows each, 60 clean and 150 shuffle rows), merges and shuffles two-plus-one
batch metric sets for both the 210-row main table and the 270-row optional
table, and tests dropped-final-batch rejection, out-of-order metric input,
run-list-derived comparison groups (including A/B models, single-window,
duplicate-window, unreferenced-run, and missing-group negatives), mixed
`record_type` rejection, and per-treatment `pixels_changed` consistency. It
verifies that no real `configs/pilot.toml` is modified.

Out of scope for A4: model implementation, perturbation generation, metric or
statistical computation, GPU configuration, the formal test set, GitHub
uploads, and later stages.
