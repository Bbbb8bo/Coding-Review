"""Read-only bootstrap checks for the temporal review project.

Importing this module has no command-line side effects.  The CLI is entered
only through :func:`main`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
PHASE = "pilot"
REQUIRED_CONTEXTS = (2, 10)
HORIZON = 10
PROTECTED_TAIL = 2
SHUFFLE_REPEATS = 5
TRAIN_SEED = 2024
REQUIRED_SPLITS = ("train", "dev", "pilot_check")
REQUIRED_PATHS = {
    "raw": "data/raw",
    "derived": "data/derived",
    "runs": "runs/pilot",
    "figures": "figures",
}

_TOP_LEVEL_FIELDS = (
    "schema_version",
    "phase",
    "contexts",
    "horizon",
    "protected_tail",
    "shuffle_repeats",
    "train_seed",
    "splits",
    "paths",
)
_PATH_FIELDS = tuple(REQUIRED_PATHS)
_SAFE_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")

_MISSING_HINTS = {
    "schema_version": f"add schema_version = {SCHEMA_VERSION}",
    "phase": f'add phase = "{PHASE}"',
    "contexts": "add contexts = [2, 10] as the exact two-entry array",
    "horizon": f"add horizon = {HORIZON}",
    "protected_tail": f"add protected_tail = {PROTECTED_TAIL}",
    "shuffle_repeats": f"add shuffle_repeats = {SHUFFLE_REPEATS}",
    "train_seed": f"add train_seed = {TRAIN_SEED}",
    "splits": 'add splits = ["train", "dev", "pilot_check"]',
    "paths": "add a [paths] table with raw, derived, runs, and figures",
}


class ConfigError(ValueError):
    """A configuration problem with one field name and one repair direction."""

    def __init__(self, field: str, problem: str, fix: str) -> None:
        self.field = field
        self.problem = problem
        self.fix = fix
        super().__init__(f"{field}: {problem}; {fix}")


def _safe_key(key: object) -> str:
    """Return a safe field name without echoing arbitrary configuration text."""

    if isinstance(key, str) and _SAFE_FIELD.fullmatch(key):
        return key
    return "<unknown>"


def _require_exact_int(value: object, field: str, expected: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            field,
            f"must be an integer equal to {expected}",
            f"set {field} = {expected}",
        )
    if value != expected:
        raise ConfigError(
            field,
            f"must equal {expected} for schema_version {SCHEMA_VERSION}",
            f"set {field} = {expected}",
        )


def _validate_contexts(value: object) -> list[int]:
    if not isinstance(value, list):
        raise ConfigError(
            "contexts",
            "must be an ordered TOML array of exactly two strict integers: 2 then 10",
            "set contexts = [2, 10]",
        )
    for item in value:
        if type(item) is not int:
            raise ConfigError(
                "contexts",
                "must contain only strict integers; booleans and floats are not accepted",
                "set contexts = [2, 10]",
            )
    if len(value) != len(REQUIRED_CONTEXTS):
        raise ConfigError(
            "contexts",
            "must contain exactly two integers: 2 then 10",
            "set contexts = [2, 10]; do not sort, deduplicate, truncate, or pad the array",
        )
    if tuple(value) != REQUIRED_CONTEXTS:
        raise ConfigError(
            "contexts",
            "must be [2, 10] in that exact order",
            "set contexts = [2, 10]; the first entry is 2 and the second entry is 10",
        )
    return value


def _validate_splits(value: object) -> None:
    if not isinstance(value, list):
        raise ConfigError(
            "splits",
            "must be a TOML array of strings",
            'set splits = ["train", "dev", "pilot_check"]',
        )
    if any(not isinstance(item, str) for item in value):
        raise ConfigError(
            "splits",
            "must contain only strings",
            'set splits = ["train", "dev", "pilot_check"]',
        )
    if "test" in value or "formal" in value:
        raise ConfigError(
            "splits",
            'must not contain "test" or "formal" in the pilot stage',
            'use only ["train", "dev", "pilot_check"]',
        )
    if tuple(value) != REQUIRED_SPLITS:
        raise ConfigError(
            "splits",
            'must be exactly ["train", "dev", "pilot_check"] in that order',
            'reset splits to ["train", "dev", "pilot_check"]',
        )


def _validate_relative_path_syntax(value: object, field: str) -> str:
    """Validate a portable, forward-slash relative path without resolving it."""

    if not isinstance(value, str):
        raise ConfigError(field, "must be a string path", "use a forward-slash relative path")
    if not value:
        raise ConfigError(field, "must not be empty", "use a forward-slash relative path")
    if value != value.strip():
        raise ConfigError(
            field,
            "must not start or end with whitespace",
            "remove leading or trailing whitespace",
        )
    if "\x00" in value:
        raise ConfigError(field, "must not contain a NUL character", "use a normal relative path")
    if "\\" in value:
        raise ConfigError(
            field,
            "must use forward slashes, not backslashes",
            "replace backslashes with '/' separators",
        )
    if ":" in value:
        raise ConfigError(
            field,
            "must not contain a drive letter or ':'",
            "use a relative path below the root, without a drive",
        )
    if value.startswith("/"):
        raise ConfigError(
            field,
            "must be relative to the root, not absolute",
            "remove the leading '/' or absolute prefix",
        )
    parts = value.split("/")
    if any(part == "" for part in parts):
        raise ConfigError(
            field,
            "must not contain empty components or a trailing '/'",
            "use single '/' separators between directory names",
        )
    if any(part in (".", "..") for part in parts):
        raise ConfigError(
            field,
            "must not contain '.' or '..' components",
            "use a path that stays below the root without parent traversal",
        )
    if any(part.endswith((" ", ".")) for part in parts):
        raise ConfigError(
            field,
            "components must not end with a space or dot",
            "use portable directory names without trailing spaces or dots",
        )
    return value


def _require_pilot_path(field: str, value: str) -> None:
    required = REQUIRED_PATHS[field]
    dotted = f"paths.{field}"
    if value != required:
        raise ConfigError(
            dotted,
            f'must stay at the required pilot location "{required}"',
            f'set {dotted} = "{required}"; changing pilot paths requires a new schema_version and tests',
        )


def _resolve_root(root: str | os.PathLike[str]) -> Path:
    if not isinstance(root, (str, os.PathLike)):
        raise ConfigError(
            "root",
            "must be a directory path",
            "pass a directory path whose parent exists, or a path that does not exist yet",
        )
    try:
        raw_root = os.fspath(root)
    except TypeError:
        raise ConfigError(
            "root",
            "must be a directory path",
            "pass a directory path whose parent exists, or a path that does not exist yet",
        ) from None
    if not isinstance(raw_root, str) or raw_root == "":
        raise ConfigError(
            "root",
            "must be a non-empty directory path",
            "pass a directory path whose parent exists, or a path that does not exist yet",
        )
    try:
        absolute = Path(os.path.abspath(raw_root))
        if absolute.exists():
            if not absolute.is_dir():
                raise ConfigError(
                    "root",
                    "exists but is not a directory",
                    "choose a directory path for --root; an existing file cannot be used as the root",
                )
        else:
            for parent in absolute.parents:
                if parent.exists():
                    if not parent.is_dir():
                        raise ConfigError(
                            "root",
                            "an existing parent of the root is not a directory",
                            "choose a directory path whose existing parents are directories",
                        )
                    break
        resolved = absolute.resolve(strict=False)
        if resolved.exists() and not resolved.is_dir():
            raise ConfigError(
                "root",
                "resolves to a non-directory",
                "choose a directory path for --root",
            )
    except ConfigError:
        raise
    except (OSError, ValueError):
        raise ConfigError(
            "root",
            "could not be inspected as a directory",
            "pass a valid directory path; a missing root is allowed",
        ) from None
    return resolved


def _resolve_contained_path(root: Path, value: str, field: str) -> Path:
    parts = value.split("/")
    for index in range(1, len(parts) + 1):
        relative = "/".join(parts[:index])
        component = root.joinpath(*parts[:index])
        try:
            occupied = os.path.lexists(component) and not component.is_dir()
        except (OSError, ValueError):
            raise ConfigError(
                field,
                f'could not inspect existing path component "{relative}"',
                "make the root accessible and use only directories along this path",
            ) from None
        if occupied:
            raise ConfigError(
                field,
                f'existing path component "{relative}" is not a directory',
                f'move or rename the conflicting entry at "{relative}" (or choose another --root); this check is read-only',
            )
    try:
        resolved = (root / value).resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        raise ConfigError(
            field,
            "could not be resolved",
            "use a normal relative location below the root",
        ) from None
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ConfigError(
            field,
            "resolves outside the root directory",
            "remove symlinks or other indirections that leave --root",
        ) from None
    if resolved == root:
        raise ConfigError(
            field,
            "must not resolve to the root itself",
            "choose a subdirectory inside the root",
        )
    return resolved


def _read_config_bytes(path: str | os.PathLike[str]) -> bytes:
    try:
        config_path = Path(path)
    except TypeError:
        raise ConfigError(
            "config",
            "path has an invalid type",
            "pass the path to an existing TOML file with --config",
        ) from None
    try:
        return config_path.read_bytes()
    except FileNotFoundError:
        raise ConfigError(
            "config",
            "file does not exist",
            "pass an existing TOML file with --config",
        ) from None
    except IsADirectoryError:
        raise ConfigError(
            "config",
            "is a directory, not a file",
            "pass the path to a TOML file with --config",
        ) from None
    except PermissionError:
        raise ConfigError(
            "config",
            "cannot be read due to permissions",
            "make the TOML file readable and pass it with --config",
        ) from None
    except (OSError, ValueError):
        raise ConfigError(
            "config",
            "cannot be read as a file",
            "pass an existing readable TOML file with --config",
        ) from None


def _parse_config(raw: bytes) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ConfigError(
            "config",
            "must be encoded as UTF-8",
            "save the TOML file using UTF-8 encoding",
        ) from None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        raise ConfigError(
            "config",
            "is not valid TOML",
            "fix the TOML syntax, quoting, and table sections",
        ) from None


def _load_config_with_digest(
    path: str | os.PathLike[str],
) -> tuple[dict[str, Any], str]:
    raw = _read_config_bytes(path)
    return _parse_config(raw), hashlib.sha256(raw).hexdigest()


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse a TOML config file and return its raw table.

    This function handles reading and TOML decoding only.  Call
    :func:`validate_config` to check the schema and resolve paths.
    """

    return _load_config_with_digest(path)[0]


def validate_config(
    config: Mapping[str, Any],
    root: str | os.PathLike[str],
) -> dict[str, Path]:
    """Validate the pilot config and return the four full artifact paths.

    ``root`` is resolved relative to the current working directory and may
    not exist.  Existing files are never used as directories.  Validation is
    read-only and never creates or modifies anything.
    """

    if not isinstance(config, Mapping):
        raise ConfigError(
            "config",
            "top-level configuration must be a TOML table",
            "use a TOML document with scalar fields and a [paths] table",
        )

    for field in _TOP_LEVEL_FIELDS:
        if field not in config:
            raise ConfigError(field, "required field is missing", _MISSING_HINTS[field])
    for field in config:
        if field not in _TOP_LEVEL_FIELDS:
            raise ConfigError(
                _safe_key(field),
                "unknown field is not accepted by schema_version 1",
                "remove the field or introduce a new schema_version together with tests",
            )

    _require_exact_int(config["schema_version"], "schema_version", SCHEMA_VERSION)

    phase = config["phase"]
    if not isinstance(phase, str):
        raise ConfigError("phase", "must be a string", f'set phase = "{PHASE}"')
    if phase != PHASE:
        raise ConfigError(
            "phase",
            f'must be "{PHASE}" in the pilot stage',
            f'set phase = "{PHASE}"',
        )

    contexts = _validate_contexts(config["contexts"])
    horizon = config["horizon"]
    protected_tail = config["protected_tail"]
    _require_exact_int(horizon, "horizon", HORIZON)
    _require_exact_int(protected_tail, "protected_tail", PROTECTED_TAIL)
    _require_exact_int(config["shuffle_repeats"], "shuffle_repeats", SHUFFLE_REPEATS)
    _require_exact_int(config["train_seed"], "train_seed", TRAIN_SEED)

    # These relations are intentionally explicit even though the locked
    # constants above already imply them.  Future schema versions must keep
    # this check aligned with their own bounds.
    if protected_tail >= horizon:
        raise ConfigError(
            "protected_tail",
            "must be smaller than horizon",
            "keep the protected tail inside the prediction horizon",
        )
    if max(contexts) > horizon:
        raise ConfigError(
            "contexts",
            "must not exceed horizon",
            "use context lengths within the prediction horizon",
        )

    _validate_splits(config["splits"])

    paths_table = config["paths"]
    if not isinstance(paths_table, Mapping):
        raise ConfigError(
            "paths",
            "must be a TOML table",
            "add a [paths] table with raw, derived, runs, and figures",
        )
    for field in _PATH_FIELDS:
        if field not in paths_table:
            raise ConfigError(
                f"paths.{field}",
                "required path is missing",
                f'add {field} = "{REQUIRED_PATHS[field]}" under [paths]',
            )
    for field in paths_table:
        if field not in REQUIRED_PATHS:
            raise ConfigError(
                f"paths.{_safe_key(field)}",
                "unknown path field is not accepted by schema_version 1",
                "remove the path field or introduce a new schema_version together with tests",
            )

    relative_paths: dict[str, str] = {}
    for field in _PATH_FIELDS:
        dotted = f"paths.{field}"
        value = _validate_relative_path_syntax(paths_table[field], dotted)
        _require_pilot_path(field, value)
        relative_paths[field] = value

    resolved_root = _resolve_root(root)
    return {
        field: _resolve_contained_path(resolved_root, relative_paths[field], f"paths.{field}")
        for field in _PATH_FIELDS
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="temporal_review.bootstrap",
        description="Read-only bootstrap check for the temporal review pilot configuration.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--config",
        required=True,
        metavar="PATH",
        help="TOML config path, relative to the caller's current directory",
    )
    parser.add_argument(
        "--root",
        required=True,
        metavar="PATH",
        help="artifact root, relative to the caller's current directory; it may not exist",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="request the read-only check (the only mode in A3; also the default)",
    )
    return parser


def _write_text(stream_name: str, text: str) -> None:
    """Write UTF-8 bytes even when the console code page is not UTF-8."""

    stream = getattr(sys, stream_name)
    data = text.encode("utf-8")
    buffer = getattr(stream, "buffer", None)
    if buffer is not None:
        buffer.write(data)
        buffer.flush()
    else:
        stream.write(text)
        stream.flush()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the read-only bootstrap check and return a process exit code."""

    args = _build_parser().parse_args(argv)
    try:
        config, digest = _load_config_with_digest(args.config)
        paths = validate_config(config, args.root)
    except ConfigError as error:
        _write_text("stderr", f"error: {error.field}: {error.problem}; {error.fix}\n")
        return 2
    except Exception:
        _write_text(
            "stderr",
            "error: check: unexpected failure; verify the config file and root directory, then rerun\n",
        )
        return 2

    report = {
        "status": "ok",
        "python": platform.python_version(),
        "config_sha256": digest,
        "contexts": list(config["contexts"]),
        "horizon": config["horizon"],
        "paths": {field: str(paths[field]) for field in _PATH_FIELDS},
    }
    try:
        line = json.dumps(report, ensure_ascii=False)
    except (TypeError, ValueError):
        _write_text(
            "stderr",
            "error: report: could not encode the check result; verify the configured types\n",
        )
        return 2
    _write_text("stdout", line + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
