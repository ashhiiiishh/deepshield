#!/usr/bin/env bash
# End-to-end Phase 2 image pipeline.
#
#   prepare -> leakage check -> format probe -> train baseline -> evaluate
#   (benchmark + external) -> tune fusion on val -> robustness slices -> report
#
# Usage:
#   scripts/run_phase2.sh [variant]
#
# The external split is never used for tuning: the tuner only reads `val`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PARENT="$(cd "$ROOT/.." && pwd)"
VENV="$PARENT/.venv"
VARIANT="${1:-letterbox}"
BRANCH_B="${BRANCH_B:-swin_smogy}"

export PATH="$HOME/.local/bin:$VENV/bin:$PATH"
export PYTHONPATH="$PARENT"

PY="$VENV/bin/python"
cd "$ROOT"

echo "== 1/8 prepare data =="
"$PY" -m deepshield.training.prepare_data --dataset all --variant all

echo "== 2/8 leakage check =="
"$PY" -m deepshield.training.leakage_check

echo "== 3/8 format/geometry probe =="
"$PY" -m deepshield.training.probes

echo "== 4/8 train branch-A baseline (frozen backbone) =="
"$PY" -m deepshield.training.train --variant "$VARIANT" --epochs "${EPOCHS:-3}" --batch-size 32

echo "== 5/8 evaluate benchmark + external =="
for model in "$BRANCH_B" finetuned; do
    "$PY" -m deepshield.training.evaluate \
        --model "$model" --variant "$VARIANT" \
        --split val --split test_benchmark --split external_test \
        --tune --batch-size 32
done

echo "== 6/8 tune fusion on validation only =="
"$PY" -m deepshield.training.tune_fusion --variant "$VARIANT" --branch-b "$BRANCH_B"

echo "== 7/8 robustness slices (external only) =="
"$PY" -m deepshield.training.robustness --variant "$VARIANT" --split external_test

echo "== 8/8 report =="
"$PY" -m deepshield.training.report_metrics

echo "Phase 2 pipeline finished for variant=$VARIANT"
