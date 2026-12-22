"""Independent public rerun. Each step uses an unused destination."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "train", "score", "summarize"):
        p = sub.add_parser(stage)
        p.add_argument("--out", type=Path, required=True)
        if stage in ("prepare", "score"):
            p.add_argument("--raw", type=Path, required=True)
        if stage in ("train", "score"):
            p.add_argument("--bundle", type=Path, required=True)
        if stage == "train":
            p.add_argument("--seed", type=int, choices=(2024, 2025, 2026), required=True)
        if stage in ("train", "score"):
            p.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
        if stage == "score":
            p.add_argument("--fits", type=Path, required=True)
        if stage == "summarize":
            p.add_argument("--logs", type=Path, required=True)
            p.add_argument("--digest", required=True)
    a = parser.parse_args()
    if a.out.exists():
        parser.error("use a new output directory")
    if a.stage == "prepare":
        from temporal_review.reproduction.data import prepare
        prepare(a.raw, a.out)
    elif a.stage == "summarize":
        from temporal_review.reproduction.scoring import summarize_rerun
        summarize_rerun(a.logs, a.out, a.digest)
    else:
        import torch
        if a.stage == "train":
            from temporal_review.reproduction.training import fit
            fit(a.bundle, a.out, a.seed, torch.device(a.device))
        else:
            from temporal_review.reproduction.scoring import score
            print(score(a.raw, a.bundle, a.fits, a.out, torch.device(a.device)))


if __name__ == "__main__":
    main()
