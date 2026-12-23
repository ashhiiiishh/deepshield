"""CLI smoke scan over the fixed sample files.

``make verify`` runs this so a broken scan pipeline fails the gate.  The
samples live in ``data/samples/<kind>/`` (gitignored, populated from the
prepared datasets).  When no samples are present the check reports that and
exits successfully, so a fresh checkout still verifies.

Usage::

    python -m deepshield.scripts.verify_scan
    python -m deepshield.scripts.verify_scan --strict
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

from deepshield.config import DATA_DIR

SAMPLES_DIR = DATA_DIR / "samples"
EXPECTED_KINDS = ("real", "faceswap", "ai_generated", "video")
VALID_VERDICTS = {"REAL", "LIKELY AI-GENERATED", "DEEPFAKE", "UNCERTAIN"}


def collect_samples() -> dict[str, list[Path]]:
    """Return sample files grouped by kind."""
    grouped: dict[str, list[Path]] = {}
    if not SAMPLES_DIR.is_dir():
        return grouped
    for kind in EXPECTED_KINDS:
        folder = SAMPLES_DIR / kind
        if not folder.is_dir():
            continue
        files = sorted(
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".mp4"}
        )
        grouped[kind] = files[:2]
    return grouped


def scan_file(path: Path) -> tuple[int, dict]:
    """Run the scan CLI on one file and return ``(exit_code, payload)``."""
    result = subprocess.run(
        [sys.executable, "-m", "deepshield.scan", str(path)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    try:
        payload = json.loads(result.stdout.strip() or "{}")
    except json.JSONDecodeError:
        payload = {"error": "scan produced no JSON", "stdout": result.stdout[-500:]}
    return result.returncode, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepShield CLI smoke scan")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when a sample kind is missing (used once samples exist).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    samples = collect_samples()

    if not samples:
        message = f"No sample files under {SAMPLES_DIR}; CLI smoke scan skipped."
        if args.strict:
            print(message)
            return 1
        print(message)
        return 0

    failures = 0
    for kind, files in sorted(samples.items()):
        for path in files:
            code, payload = scan_file(path)
            verdict = payload.get("verdict")
            ok = code == 0 and verdict in VALID_VERDICTS
            status = "OK " if ok else "FAIL"
            print(f"[{status}] {kind:<12} {path.name:<28} verdict={verdict} exit={code}")
            if not ok:
                failures += 1
                print(f"       error: {payload.get('error', payload)}")

    missing = [kind for kind in EXPECTED_KINDS if kind not in samples]
    if missing:
        print(f"missing sample kinds: {missing}")
        if args.strict:
            failures += 1

    print("CLI smoke scan passed" if not failures else f"CLI smoke scan FAILED ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
