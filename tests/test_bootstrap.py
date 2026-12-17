"""Unit tests for the A3 read-only bootstrap entry point."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from temporal_review.bootstrap import ConfigError, load_config, validate_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "pilot.toml"
PATH_FIELDS = ("raw", "derived", "runs", "figures")
REQUIRED_RELATIVE_PATHS = {
    "raw": "data/raw",
    "derived": "data/derived",
    "runs": "runs/pilot",
    "figures": "figures",
}
REQUIRED_CONFIG_SHA256 = (
    "8e3f1c5a58aadc5d3714ed41b47708bb88487db8128cf487009fdd58a8fe3155"
)
INVALID_CONTEXTS = (
    ([2], "[2]"),
    ([10], "[10]"),
    ([5], "[5]"),
    ([10, 2], "[10, 2]"),
    ([2, 5, 10], "[2, 5, 10]"),
    ([3, 9], "[3, 9]"),
    ([2, 10.0], "[2, 10.0]"),
    ([2, True], "[2, true]"),
)
OCCUPIED_PATH_CASES = (
    ("data/raw", ("paths.raw",)),
    ("data/derived", ("paths.derived",)),
    ("runs/pilot", ("paths.runs",)),
    ("figures", ("paths.figures",)),
    ("data", ("paths.raw", "paths.derived")),
    ("runs", ("paths.runs",)),
)
TOP_LEVEL_FIELDS = (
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


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[bytes]:
    """Run the CLI with interpreter-specific import environment removed."""

    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "PYTHONSAFEPATH"):
        env.pop(name, None)
    return subprocess.run(
        [sys.executable, "-B", "-m", "temporal_review.bootstrap", *args],
        cwd=os.fspath(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=60,
    )


def _remove_directory_link(link: Path) -> None:
    """Remove a directory symlink or junction without touching its target."""

    try:
        if os.name == "nt":
            os.rmdir(link)
        else:
            link.unlink()
    except OSError:
        pass


def _create_directory_link(link: Path, target: Path) -> None:
    """Create a directory link, using a Windows junction if symlinks lack rights."""

    try:
        link.symlink_to(target, target_is_directory=True)
        return
    except OSError:
        if os.name != "nt":
            raise
    completed = subprocess.run(
        ["cmd", "/c", "mklink", "/J", os.fspath(link), os.fspath(target)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0:
        raise OSError("could not create a directory link")


def _tree_snapshot(root: Path) -> dict[str, object]:
    """Record directories and file bytes so read-only checks can be compared."""

    snapshot: dict[str, object] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            snapshot[relative] = ("directory",)
        else:
            snapshot[relative] = ("file", path.read_bytes())
    return snapshot


def _write_file_at(root: Path, relative: str, content: bytes) -> Path:
    path = root.joinpath(*relative.split("/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


class _TempRootCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory(prefix="temporal-review-")
        self.addCleanup(self._temp_dir.cleanup)
        self.temp_path = Path(self._temp_dir.name)
        self.root = self.temp_path / "missing root"

    def fresh_config(self) -> dict:
        return load_config(CONFIG_PATH)


class CliTests(_TempRootCase):
    def assert_success(self, completed: subprocess.CompletedProcess[bytes]) -> dict:
        self.assertEqual(
            completed.returncode,
            0,
            completed.stderr.decode("utf-8", errors="replace"),
        )
        self.assertEqual(completed.stderr, b"")
        stdout = completed.stdout.decode("utf-8")
        self.assertTrue(stdout.endswith("\n"))
        self.assertEqual(stdout.count("\n"), 1)
        report = json.loads(stdout)
        self.assertEqual(report["status"], "ok")
        return report

    def test_default_cli_success_is_one_utf8_json_line_and_read_only(self) -> None:
        config_bytes = CONFIG_PATH.read_bytes()
        completed = _run_cli(
            [
                "--config",
                "configs/pilot.toml",
                "--root",
                os.fspath(self.root),
                "--check",
            ],
            cwd=REPO_ROOT,
        )
        report = self.assert_success(completed)

        self.assertEqual(
            set(report),
            {"status", "python", "config_sha256", "contexts", "horizon", "paths"},
        )
        self.assertEqual(report["python"], platform.python_version())
        self.assertEqual(
            hashlib.sha256(config_bytes).hexdigest(),
            REQUIRED_CONFIG_SHA256,
        )
        self.assertEqual(report["config_sha256"], REQUIRED_CONFIG_SHA256)
        self.assertEqual(report["contexts"], [2, 10])
        self.assertEqual(report["horizon"], 10)
        expected_paths = {
            field: str((self.root.resolve() / REQUIRED_RELATIVE_PATHS[field]).resolve(strict=False))
            for field in PATH_FIELDS
        }
        self.assertEqual(report["paths"], expected_paths)
        self.assertFalse(self.root.exists())
        self.assertEqual(CONFIG_PATH.read_bytes(), config_bytes)

    def test_cli_runs_from_unicode_space_directory_with_relative_paths(self) -> None:
        work = self.temp_path / "项目 工作区"
        repo = work / "仓库 副本"
        repo.mkdir(parents=True)
        shutil.copytree(
            REPO_ROOT / "temporal_review",
            repo / "temporal_review",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
        config_dir = repo / "配置 目录"
        config_dir.mkdir()
        shutil.copyfile(CONFIG_PATH, config_dir / "小试 配置.toml")
        root = work / "本地科研 空间"

        completed = _run_cli(
            [
                "--config",
                "配置 目录/小试 配置.toml",
                "--root",
                "../本地科研 空间",
                "--check",
            ],
            cwd=repo,
        )
        report = self.assert_success(completed)
        stdout = completed.stdout.decode("utf-8")
        self.assertIn("本地科研 空间", stdout)
        self.assertEqual(
            report["paths"]["raw"],
            str((root.resolve() / "data" / "raw").resolve(strict=False)),
        )
        self.assertFalse(root.exists())

    def test_config_sha256_is_stable_for_different_roots(self) -> None:
        expected = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
        digests: list[str] = []
        for name in ("root one", "第二个 根"):
            root = self.temp_path / name
            completed = _run_cli(
                [
                    "--config",
                    "configs/pilot.toml",
                    "--root",
                    os.fspath(root),
                    "--check",
                ],
                cwd=REPO_ROOT,
            )
            report = self.assert_success(completed)
            digests.append(report["config_sha256"])
            self.assertFalse(root.exists())
        self.assertEqual(digests, [expected, expected])

    def test_cli_failure_is_nonzero_clean_and_does_not_create_root(self) -> None:
        secret = "TOPSECRET-credential-value-4f8c"
        broken_config = self.temp_path / "broken.toml"
        broken_config.write_text(
            f'credential = "{secret}"\nbroken = [\n',
            encoding="utf-8",
        )

        completed = _run_cli(
            [
                "--config",
                os.fspath(broken_config),
                "--root",
                os.fspath(self.root),
                "--check",
            ],
            cwd=REPO_ROOT,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stdout, b"")
        stderr = completed.stderr.decode("utf-8")
        self.assertIn("config", stderr)
        self.assertIn("fix", stderr.lower())
        self.assertNotIn(secret, stderr)
        self.assertFalse(self.root.exists())

    def test_cli_missing_config_fails_without_creating_root(self) -> None:
        missing_config = self.temp_path / "没有 配置文件.toml"
        completed = _run_cli(
            [
                "--config",
                os.fspath(missing_config),
                "--root",
                os.fspath(self.root),
                "--check",
            ],
            cwd=REPO_ROOT,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stdout, b"")
        stderr = completed.stderr.decode("utf-8")
        self.assertIn("config", stderr)
        self.assertIn("existing TOML file", stderr)
        self.assertNotIn(os.fspath(missing_config), stderr)
        self.assertNotIn(os.fspath(self.root), stderr)
        self.assertFalse(self.root.exists())

    def test_cli_rejects_each_invalid_contexts_without_side_effects(self) -> None:
        original_text = CONFIG_PATH.read_text(encoding="utf-8")
        original_bytes = CONFIG_PATH.read_bytes()
        self.assertIn("contexts = [2, 10]", original_text)

        root = self.temp_path / "context failure root"
        root.mkdir()
        (root / "keep.txt").write_bytes(b"context fixture must stay intact\n")
        before = _tree_snapshot(root)
        config_dir = self.temp_path / "invalid context configs"
        config_dir.mkdir()

        for index, (contexts, literal) in enumerate(INVALID_CONTEXTS):
            with self.subTest(contexts=contexts):
                config_text = original_text.replace(
                    "contexts = [2, 10]",
                    f"contexts = {literal}",
                    1,
                )
                self.assertNotEqual(config_text, original_text)
                config_path = config_dir / f"invalid-contexts-{index}.toml"
                config_path.write_text(config_text, encoding="utf-8", newline="\n")

                completed = _run_cli(
                    [
                        "--config",
                        os.fspath(config_path),
                        "--root",
                        os.fspath(root),
                        "--check",
                    ],
                    cwd=REPO_ROOT,
                )
                self.assertEqual(completed.returncode, 2)
                self.assertEqual(completed.stdout, b"")
                stderr = completed.stderr.decode("utf-8")
                self.assertIn("contexts", stderr)
                self.assertIn("set contexts = [2, 10]", stderr)
                self.assertNotIn("Traceback", stderr)
                self.assertEqual(_tree_snapshot(root), before)

        self.assertEqual(CONFIG_PATH.read_bytes(), original_bytes)

    def test_cli_rejects_file_occupying_path_component(self) -> None:
        config_bytes = CONFIG_PATH.read_bytes()
        for index, (relative, expected_fields) in enumerate(OCCUPIED_PATH_CASES):
            with self.subTest(occupied=relative):
                root = self.temp_path / f"occupied cli root {index}"
                root.mkdir()
                content = f"KEEP:{relative}".encode("utf-8")
                _write_file_at(root, relative, content)
                before = _tree_snapshot(root)

                completed = _run_cli(
                    [
                        "--config",
                        "configs/pilot.toml",
                        "--root",
                        os.fspath(root),
                        "--check",
                    ],
                    cwd=REPO_ROOT,
                )
                self.assertEqual(completed.returncode, 2)
                self.assertEqual(completed.stdout, b"")
                stderr = completed.stderr.decode("utf-8")
                self.assertNotIn("Traceback", stderr)
                self.assertTrue(
                    any(field in stderr for field in expected_fields),
                    stderr,
                )
                self.assertIn(relative, stderr)
                self.assertIn("move", stderr.lower())
                self.assertEqual(_tree_snapshot(root), before)
                self.assertEqual(
                    root.joinpath(*relative.split("/")).read_bytes(),
                    content,
                )

        self.assertEqual(CONFIG_PATH.read_bytes(), config_bytes)

    def test_cli_success_with_all_existing_directories_is_read_only(self) -> None:
        root = self.temp_path / "existing directories root"
        for relative in REQUIRED_RELATIVE_PATHS.values():
            root.joinpath(*relative.split("/")).mkdir(parents=True, exist_ok=True)
        before = _tree_snapshot(root)
        config_bytes = CONFIG_PATH.read_bytes()

        completed = _run_cli(
            [
                "--config",
                "configs/pilot.toml",
                "--root",
                os.fspath(root),
                "--check",
            ],
            cwd=REPO_ROOT,
        )
        report = self.assert_success(completed)
        for field, relative in REQUIRED_RELATIVE_PATHS.items():
            expected = root.resolve().joinpath(*relative.split("/"))
            self.assertEqual(report["paths"][field], str(expected))
            self.assertTrue(expected.is_dir())
        self.assertEqual(report["contexts"], [2, 10])
        self.assertEqual(_tree_snapshot(root), before)
        self.assertEqual(CONFIG_PATH.read_bytes(), config_bytes)


class LoadConfigTests(_TempRootCase):
    def test_package_level_exports_are_available(self) -> None:
        import temporal_review

        self.assertIs(temporal_review.load_config, load_config)
        self.assertIs(temporal_review.validate_config, validate_config)
        self.assertIs(temporal_review.ConfigError, ConfigError)

    def test_load_config_parses_real_file_without_modifying_it(self) -> None:
        config_bytes = CONFIG_PATH.read_bytes()
        config = load_config(CONFIG_PATH)
        self.assertIsInstance(config, dict)
        self.assertEqual(config["schema_version"], 1)
        self.assertEqual(config["phase"], "pilot")
        self.assertEqual(config["contexts"], [2, 10])
        self.assertEqual(config["horizon"], 10)
        self.assertEqual(config["protected_tail"], 2)
        self.assertEqual(config["shuffle_repeats"], 5)
        self.assertEqual(config["train_seed"], 2024)
        self.assertEqual(config["splits"], ["train", "dev", "pilot_check"])
        self.assertEqual(config["paths"], REQUIRED_RELATIVE_PATHS)
        self.assertEqual(load_config(str(CONFIG_PATH)), config)
        self.assertEqual(CONFIG_PATH.read_bytes(), config_bytes)

    def test_load_config_missing_file_raises_config_error(self) -> None:
        missing = self.temp_path / "absent.toml"
        with self.assertRaises(ConfigError) as caught:
            load_config(missing)
        self.assertEqual(caught.exception.field, "config")
        self.assertIn("does not exist", str(caught.exception))
        self.assertFalse(missing.exists())

    def test_load_config_rejects_broken_toml_and_non_utf8_bytes(self) -> None:
        broken = self.temp_path / "broken.toml"
        broken.write_text("schema_version = [\n", encoding="utf-8")
        not_utf8 = self.temp_path / "not-utf8.toml"
        not_utf8.write_bytes(b'phase = "\xff"\n')

        for path in (broken, not_utf8):
            with self.subTest(path=path.name):
                with self.assertRaises(ConfigError) as caught:
                    load_config(path)
                self.assertEqual(caught.exception.field, "config")
                self.assertIn("config", str(caught.exception))
        self.assertFalse(self.root.exists())


class ValidateConfigTests(_TempRootCase):
    def assert_field_error(self, field: str, config: dict) -> ConfigError:
        with self.assertRaises(ConfigError) as caught:
            validate_config(config, self.root)
        self.assertEqual(caught.exception.field, field)
        return caught.exception

    def test_validate_returns_four_resolved_paths_without_creating_root(self) -> None:
        config = self.fresh_config()
        snapshot = copy.deepcopy(config)
        paths = validate_config(config, self.root)

        self.assertEqual(set(paths), set(PATH_FIELDS))
        self.assertEqual(config, snapshot)
        for field in PATH_FIELDS:
            self.assertIsInstance(paths[field], Path)
            self.assertEqual(
                paths[field],
                (self.root.resolve() / REQUIRED_RELATIVE_PATHS[field]).resolve(strict=False),
            )
        self.assertFalse(self.root.exists())

    def test_check_does_not_create_directories_inside_existing_root(self) -> None:
        self.root.mkdir()
        before = sorted(path.relative_to(self.root) for path in self.root.rglob("*"))
        paths = validate_config(self.fresh_config(), self.root)
        after = sorted(path.relative_to(self.root) for path in self.root.rglob("*"))

        self.assertEqual(before, [])
        self.assertEqual(after, before)
        self.assertFalse((self.root / "runs").exists())
        self.assertTrue(all(not path.exists() for path in paths.values()))

    def test_existing_file_cannot_be_root(self) -> None:
        self.root.write_text("not a directory\n", encoding="utf-8")
        error = self.assert_field_error("root", self.fresh_config())
        self.assertIn("not a directory", str(error))
        self.assertTrue(self.root.is_file())
        self.assertEqual(self.root.read_text(encoding="utf-8"), "not a directory\n")

    def test_missing_top_level_fields_are_rejected(self) -> None:
        for field in TOP_LEVEL_FIELDS:
            with self.subTest(field=field):
                config = self.fresh_config()
                del config[field]
                error = self.assert_field_error(field, config)
                self.assertIn("missing", str(error))
                self.assertFalse(self.root.exists())

    def test_missing_path_fields_are_rejected(self) -> None:
        for field in PATH_FIELDS:
            with self.subTest(field=field):
                config = self.fresh_config()
                del config["paths"][field]
                error = self.assert_field_error(f"paths.{field}", config)
                self.assertIn("missing", str(error))

    def test_unknown_fields_are_rejected(self) -> None:
        config = self.fresh_config()
        config["unexpected"] = True
        error = self.assert_field_error("unexpected", config)
        self.assertIn("unknown field", str(error))
        self.assertNotIn("True", str(error))

        config = self.fresh_config()
        config["paths"]["unexpected"] = "data/other"
        self.assert_field_error("paths.unexpected", config)

    def test_booleans_are_not_integers(self) -> None:
        for field in (
            "schema_version",
            "horizon",
            "protected_tail",
            "shuffle_repeats",
            "train_seed",
        ):
            with self.subTest(field=field):
                config = self.fresh_config()
                config[field] = True
                error = self.assert_field_error(field, config)
                self.assertIn("integer", str(error))

        config = self.fresh_config()
        config["contexts"] = [2, True]
        self.assert_field_error("contexts", config)

    def test_wrong_types_are_rejected(self) -> None:
        cases = [
            ("schema_version", "1"),
            ("phase", 1),
            ("contexts", "2,10"),
            ("contexts", [2, 10.0]),
            ("horizon", 10.0),
            ("protected_tail", "2"),
            ("shuffle_repeats", 5.0),
            ("train_seed", "2024"),
            ("splits", "train,dev,pilot_check"),
            ("splits", ["train", "dev", 1]),
            ("paths", []),
        ]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                config = self.fresh_config()
                config[field] = value
                self.assert_field_error(field, config)

        config = self.fresh_config()
        config["paths"]["raw"] = 1
        self.assert_field_error("paths.raw", config)

        with self.assertRaises(ConfigError) as caught:
            validate_config([], self.root)
        self.assertEqual(caught.exception.field, "config")

    def test_fixed_experiment_values_are_enforced(self) -> None:
        cases = [
            ("schema_version", 2),
            ("phase", "formal"),
            ("phase", "Pilot"),
            ("horizon", 9),
            ("horizon", 11),
            ("protected_tail", 1),
            ("protected_tail", 3),
            ("shuffle_repeats", 4),
            ("shuffle_repeats", 6),
            ("train_seed", 2025),
            ("train_seed", 0),
        ]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                config = self.fresh_config()
                config[field] = value
                self.assert_field_error(field, config)

    def test_contexts_must_be_exactly_two_then_ten(self) -> None:
        invalid_contexts = [[], [1, 10], [2, 11], [0, 10], [2, 2], [2, 10, 10]]
        invalid_contexts.extend(contexts for contexts, _literal in INVALID_CONTEXTS)
        for contexts in invalid_contexts:
            with self.subTest(contexts=contexts):
                config = self.fresh_config()
                config["contexts"] = contexts
                error = self.assert_field_error("contexts", config)
                self.assertIn("[2, 10]", str(error))
                self.assertEqual(config["contexts"], contexts)

    def test_splits_are_limited_to_the_three_pilot_partitions(self) -> None:
        invalid_splits = [
            ["train", "dev", "pilot_check", "test"],
            ["train", "dev", "pilot_check", "formal"],
            ["train", "dev"],
            ["train", "dev", "pilot_check", "pilot_check"],
            ["dev", "train", "pilot_check"],
            ["test"],
            ["formal"],
        ]
        for splits in invalid_splits:
            with self.subTest(splits=splits):
                config = self.fresh_config()
                config["splits"] = splits
                self.assert_field_error("splits", config)

    def test_paths_are_fixed_to_the_pilot_locations(self) -> None:
        alternatives = {
            "raw": "data/other",
            "derived": "other/derived",
            "runs": "runs/other",
            "figures": "other/figures",
        }
        for field, value in alternatives.items():
            with self.subTest(field=field):
                config = self.fresh_config()
                config["paths"][field] = value
                error = self.assert_field_error(f"paths.{field}", config)
                self.assertNotIn(value, str(error))

    def test_path_syntax_rejects_absolute_drive_parent_and_other_escapes(self) -> None:
        invalid_paths = [
            "/absolute/path",
            "C:/drive/path",
            "C:\\drive\\path",
            "../escaped",
            "data/../../escaped",
            "data\\..\\escaped",
            "\\\\server\\share",
            "",
            "data//raw",
            "data/./raw",
            "data/raw/",
            " data/raw",
        ]
        sentinel = "TOPSECRETPATHVALUE"
        for value in invalid_paths:
            with self.subTest(value=value):
                config = self.fresh_config()
                config["paths"]["raw"] = value
                error = self.assert_field_error("paths.raw", config)
                if value:
                    self.assertNotIn(value, str(error))

        config = self.fresh_config()
        config["paths"]["raw"] = f"../{sentinel}"
        error = self.assert_field_error("paths.raw", config)
        self.assertNotIn(sentinel, str(error))

    def test_symlink_path_resolving_outside_root_is_rejected(self) -> None:
        outside = self.temp_path / "outside"
        outside.mkdir()
        self.root.mkdir()
        (self.root / "data").mkdir()
        link = self.root / "data" / "raw"
        try:
            _create_directory_link(link, outside)
        except OSError:
            self.skipTest("directory links are unavailable in this environment")
        self.addCleanup(_remove_directory_link, link)

        error = self.assert_field_error("paths.raw", self.fresh_config())
        self.assertIn("outside", str(error).lower())
        self.assertFalse((outside / "data").exists())

    def test_file_occupying_path_component_is_rejected(self) -> None:
        for index, (relative, expected_fields) in enumerate(OCCUPIED_PATH_CASES):
            with self.subTest(occupied=relative):
                root = self.temp_path / f"occupied api root {index}"
                root.mkdir()
                content = f"KEEP:{relative}".encode("utf-8")
                _write_file_at(root, relative, content)
                before = _tree_snapshot(root)

                with self.assertRaises(ConfigError) as caught:
                    validate_config(self.fresh_config(), root)

                self.assertIn(caught.exception.field, expected_fields)
                self.assertIn(relative, str(caught.exception))
                self.assertEqual(_tree_snapshot(root), before)
                self.assertEqual(
                    root.joinpath(*relative.split("/")).read_bytes(),
                    content,
                )

    def test_existing_and_missing_directories_are_both_accepted(self) -> None:
        cases = (
            ("all existing", ("data/raw", "data/derived", "runs/pilot", "figures")),
            ("some missing", ("data/raw", "runs/pilot")),
            ("all missing", ()),
        )
        for index, (label, existing) in enumerate(cases):
            with self.subTest(case=label):
                root = self.temp_path / f"success api root {index}"
                root.mkdir()
                for relative in existing:
                    root.joinpath(*relative.split("/")).mkdir(parents=True, exist_ok=True)
                before = _tree_snapshot(root)

                paths = validate_config(self.fresh_config(), root)

                self.assertEqual(_tree_snapshot(root), before)
                for field, relative in REQUIRED_RELATIVE_PATHS.items():
                    expected = root.resolve().joinpath(*relative.split("/"))
                    self.assertEqual(paths[field], expected)

    def test_validation_failure_does_not_create_root(self) -> None:
        config = self.fresh_config()
        config["horizon"] = 9
        with self.assertRaises(ConfigError):
            validate_config(config, self.root)
        self.assertFalse(self.root.exists())

    def test_validate_config_can_resolve_a_different_existing_root(self) -> None:
        root = self.temp_path / "另一 个 root"
        root.mkdir()
        paths = validate_config(self.fresh_config(), root)
        for field in PATH_FIELDS:
            self.assertEqual(paths[field], (root.resolve() / REQUIRED_RELATIVE_PATHS[field]).resolve(strict=False))
        self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
