#!/usr/bin/env bash
# DeepShield single-command launcher.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/scripts/run.sh" "$@"
