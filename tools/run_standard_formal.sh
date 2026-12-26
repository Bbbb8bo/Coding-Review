#!/usr/bin/env bash
set -euo pipefail

# Run the frozen twelve-case G5 matrix in a fixed order. The caller should wrap
# this script in the approved global timeout. A failed case stops the matrix.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/G5-4090D-01.py" ]]; then
  PACKAGE_ROOT="$SCRIPT_DIR"
else
  PACKAGE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
fi
DATA_ROOT="${1:-$PACKAGE_ROOT/../data/derived/public-v2/train-select-1}"
RUN_ROOT="${2:-$PACKAGE_ROOT/../runs}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ ! -f "$DATA_ROOT/manifest.json" ]]; then
  echo "missing frozen data root: $DATA_ROOT" >&2
  exit 2
fi
mkdir -p "$RUN_ROOT"

declare -a CASES=(
  "KTH 2024 2" "KTH 2024 10"
  "KTH 2025 2" "KTH 2025 10"
  "KTH 2026 2" "KTH 2026 10"
  "MovingMNIST 2024 2" "MovingMNIST 2024 10"
  "MovingMNIST 2025 2" "MovingMNIST 2025 10"
  "MovingMNIST 2026 2" "MovingMNIST 2026 10"
)

for entry in "${CASES[@]}"; do
  read -r dataset seed window <<< "$entry"
  tag="g5-standard-formal-${dataset}-seed${seed}-w${window}"
  output="$RUN_ROOT/$tag"
  log="$RUN_ROOT/$tag.log"
  if [[ -e "$output" || -e "$log" ]]; then
    echo "output already exists: $tag" >&2
    exit 2
  fi
  echo "START $tag"
  timeout --foreground 900s "$PYTHON_BIN" -I -B -u "$PACKAGE_ROOT/G5-4090D-01.py" train \
    --data-root "$DATA_ROOT" --dataset "$dataset" --window "$window" \
    --seed "$seed" --updates 3000 --device cuda --output "$output" \
    2>&1 | tee "$log"
  echo "DONE $tag"
done

echo "FORMAL_MATRIX_COMPLETE"
