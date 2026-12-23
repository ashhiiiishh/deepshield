#!/usr/bin/env bash
# Launch the Streamlit app with the project venv and user-local tools on PATH.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PARENT="$(cd "$ROOT/.." && pwd)"
VENV="$PARENT/.venv"

export PATH="$HOME/.local/bin:$VENV/bin:$PATH"
export PYTHONPATH="$PARENT${PYTHONPATH:+:$PYTHONPATH}"
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
export STREAMLIT_SERVER_HEADLESS="${STREAMLIT_SERVER_HEADLESS:-false}"

if [[ ! -x "$VENV/bin/streamlit" ]]; then
    echo "DeepShield venv not found at $VENV" >&2
    echo "Run: make setup" >&2
    exit 1
fi

for tool in ffmpeg ffprobe exiftool; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "WARNING: $tool not found on PATH (checked ~/.local/bin and system PATH)" >&2
    fi
done

cd "$PARENT"
exec "$VENV/bin/streamlit" run "$ROOT/app.py" "$@"
