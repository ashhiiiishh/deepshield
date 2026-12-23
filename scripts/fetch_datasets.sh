#!/usr/bin/env bash
# Detached, resumable dataset download for DeepShield.
#
# Usage:
#   scripts/fetch_datasets.sh synthbuster
#   scripts/fetch_datasets.sh tiny-genimage
#
# The loop retries on failure; every attempt resumes at chunk granularity.
# All streams are redirected to a real file so the job survives the caller's
# session ending.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PARENT="$(cd "$ROOT/.." && pwd)"
VENV="$PARENT/.venv"
DATASET="${1:-synthbuster}"
LOG_DIR="$ROOT/data/raw/$DATASET"
LOG="$LOG_DIR/download.log"
MAX_ROUNDS="${MAX_ROUNDS:-40}"

mkdir -p "$LOG_DIR"
export PATH="$HOME/.local/bin:$VENV/bin:$PATH"
export PYTHONPATH="$PARENT"

echo "=== $(date -Is) starting download of '$DATASET' (max $MAX_ROUNDS rounds) ===" >>"$LOG"

for round in $(seq 1 "$MAX_ROUNDS"); do
    echo "--- round $round $(date -Is) ---" >>"$LOG"
    if "$VENV/bin/python" -m deepshield.training.download_data --dataset "$DATASET" >>"$LOG" 2>&1; then
        echo "=== $(date -Is) download completed ===" >>"$LOG"
        exit 0
    fi
    echo "--- round $round failed, retrying in 15s ---" >>"$LOG"
    sleep 15
done

echo "=== $(date -Is) giving up after $MAX_ROUNDS rounds ===" >>"$LOG"
exit 1
