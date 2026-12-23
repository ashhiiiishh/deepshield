"""Pytest bootstrap: make the ``deepshield`` package importable from anywhere."""

from __future__ import annotations

import sys
from pathlib import Path

PARENT = Path(__file__).resolve().parents[2]
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))
