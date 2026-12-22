"""Integration checks for the exact tables used with the released numerical logs."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def run_tool(tool, *flags, ok=True):
    ret = subprocess.run(
        [sys.executable, "-I", "-B", str(ROOT / "tools" / tool), *flags],
        cwd=ROOT, capture_output=True, text=True,
    )
    if ok and ret.returncode:
        raise AssertionError(ret.stderr)
    return ret


class WindowTableReplay(unittest.TestCase):
    def test_numeric_replay_to_six_tex_tables(self):
        with tempfile.TemporaryDirectory() as base:
            replay = Path(base) / "reproduction"
            tables = Path(base) / "tables"
            run_tool("replay_heldout.py", "--out", replay)
            run_tool("render_window_tables.py", "--replay", replay, "--out", tables)
            sizes = {"transfer": 12, "actions": 6, "metrics": 12, "charges": 11,
                     "heldout-policy": 12, "heldout-diagnostic": 4}
            self.assertEqual({p.stem for p in tables.glob("*.tex")}, set(sizes))
            for stem, size in sizes.items():
                doc = (tables / (stem + ".tex")).read_text(encoding="utf8")
                data = doc.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
                self.assertEqual(sum(line.endswith(r"\\") for line in data.splitlines()), size)
            data = (tables / "metrics.tex").read_text(encoding="utf8")
            self.assertEqual(data.count(" & Copy & "), 2)
            self.assertEqual(data.count(" & Flow & "), 2)
            partitions = json.loads((tables / "cutoffs.json").read_bytes())
            self.assertEqual([r[1] for r in partitions], [3, 4, 5, 6, 5, 4, 3])
            self.assertAlmostEqual(min(r[2] for r in partitions), 4.6662421, places=6)
            digest = hashlib.sha256((tables / "transfer.tex").read_bytes()).hexdigest()
            again = run_tool("render_window_tables.py", "--replay", replay, "--out", tables, ok=False)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(hashlib.sha256((tables / "transfer.tex").read_bytes()).hexdigest(), digest)
            with (replay / "costs.csv").open("ab") as stream:
                stream.write(b"\n")
            bad = Path(base) / "invalid"
            changed = run_tool("render_window_tables.py", "--replay", replay, "--out", bad, ok=False)
            self.assertNotEqual(changed.returncode, 0)
            self.assertFalse(bad.exists())


if __name__ == "__main__":
    unittest.main()
