#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PACKAGE_ROOT="$(cd "$ROOT/.." && pwd)"
BASE="$(cd "$PACKAGE_ROOT/.." && pwd)"
ENTRY="$PACKAGE_ROOT/G4L-4090D-11.py"
RUNS="$BASE/runs/g4l-evaluation-v2"
INPUT="$BASE/input"
DEADLINE=$((SECONDS + 5400))

test ! -e "$RUNS"
mkdir -p "$RUNS"

remaining_seconds() {
  local left=$((DEADLINE - SECONDS))
  test "$left" -gt 0
  printf '%s' "$left"
}

run_logged() {
  local label="$1"
  shift
  local left
  left="$(remaining_seconds)"
  echo "START $label remaining_seconds=$left"
  timeout --foreground "${left}s" "$@" 2>&1 | tee "$RUNS/$label.log"
  echo "DONE $label"
}

sha256sum "$BASE/input/G4L-4090D-11.zip" "$INPUT/UCF101.rar" \
  "$INPUT/g4l-formal-2024-02-evidence.zip" \
  "$INPUT/g4l-formal-multiseed-01-evidence.zip" | tee "$RUNS/input-sha256.txt"
nvidia-smi > "$RUNS/nvidia-smi.txt"
python --version > "$RUNS/python-version.txt" 2>&1
python -m pip list --format=freeze > "$RUNS/packages.txt"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
run_logged smoke python -I -B -u "$ENTRY" smoke
run_logged prepare python -I -B -u "$ENTRY" prepare \
  --evidence-zip "$INPUT/g4l-formal-2024-02-evidence.zip" \
  --evidence-zip "$INPUT/g4l-formal-multiseed-01-evidence.zip" \
  --output "$RUNS/checkpoints"
run_logged reindex python -I -B -u "$ENTRY" reindex \
  --archive "$INPUT/UCF101.rar" --output "$RUNS/reindex" \
  --limit-seconds "$(( $(remaining_seconds) - 600 ))"
run_logged scores bash "$ROOT/tools/run_eval_scores.sh" "$RUNS" cuda \
  "$RUNS/reindex/evaluation-manifest-v2.json" "$ENTRY" \
  "$RUNS/reindex/cache"
echo 'G4L_EVALUATION_COMPLETE'
