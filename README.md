# Coding-Review

A3 bootstrap entry point for a temporal video-prediction study. This stage
contains a portable pilot configuration, a read-only artifact-location check,
and standard-library unit tests. It does not implement data structures, models,
training, experiments, GPU configuration, or downloads, and it makes no claim
that training results or a paper have been reproduced.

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

`--root` may be absent and is never created. `--config` and `--root` are
resolved relative to the caller's current working directory; the four values
under `[paths]` are resolved relative to the root.

## Pilot configuration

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

## CLI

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

## Python API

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

## Tests

`python -B -m unittest discover -s tests -v` uses standard-library temporary
directories, covers successful and failing paths, checks CLI exit codes and
stdout through subprocesses, exercises Unicode and space-containing paths, and
asserts that neither successful nor failing checks create the root. The real
`configs/pilot.toml` is never edited. Out of scope: A4 data structures, models,
training, experiments, GPU configuration, GitHub uploads, and later stages.
