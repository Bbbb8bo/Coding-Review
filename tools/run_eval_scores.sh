#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUNS="${1:-$ROOT/../runs/g4l-evaluation-v1}"
DEVICE="${2:-cuda}"
CACHE="$RUNS/cache"
CHECKPOINTS="$RUNS/checkpoints"

test -d "$CACHE"
test -d "$CHECKPOINTS"

score_case() {
  local seed="$1" window="$2" kind="$3"
  local checkpoint="$CHECKPOINTS/seed${seed}-window${window}-${kind}.pt"
  local output="$RUNS/metrics-seed${seed}-window${window}-${kind}.json"
  test -f "$checkpoint"
  test ! -e "$output"
  python -I -B -u "$ROOT/../G4L-4090D-10.py" score \
    --cache "$CACHE" --checkpoint "$checkpoint" \
    --seed "$seed" --window "$window" --kind "$kind" \
    --device "$DEVICE" --output "$output"
}

for seed in 2024 2025 2026; do
  for window in 2 10; do
    score_case "$seed" "$window" endpoint
  done
done
for seed in 2024 2025 2026; do
  for window in 2 10; do
    score_case "$seed" "$window" selection_best
  done
done
printf '%s\n' 'ALL_EVALUATION_SCORES_COMPLETE'
