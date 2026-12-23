"""Download and verify external model files.

Fetches:
- YuNet (face detection), SHA256-verified against a pinned digest.
- Optionally the branch-B Hugging Face detectors (``--branches``), which are
  cached under ``models/hf`` and verified by loading them and resolving their
  fake label index.

Usage::

    python -m deepshield.scripts.fetch_models
    python -m deepshield.scripts.fetch_models --force
    python -m deepshield.scripts.fetch_models --branches
"""

from __future__ import annotations

import argparse
import logging

from deepshield.config import YUNET_SHA256, ensure_dirs
from deepshield.core.face import ensure_yunet_model, sha256_file
from deepshield.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def fetch_branches() -> int:
    """Load every branch-B detector so its weights are cached and verified."""
    from deepshield.core.ai_detectors import DETECTORS, verify_detector

    failures = 0
    for spec in DETECTORS.values():
        try:
            report = verify_detector(spec)
        except Exception as exc:
            logger.error("Branch-B %s failed: %s", spec.key, exc)
            failures += 1
            continue
        status = "OK " if report["ok"] else "FAIL"
        print(
            f"[{status}] {spec.key:<18} id2label={report['id2label']} "
            f"fake_index={report['fake_index']}"
        )
        if not report["ok"]:
            failures += 1
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch DeepShield model files")
    parser.add_argument("--force", action="store_true", help="Re-download and re-verify YuNet")
    parser.add_argument(
        "--branches",
        action="store_true",
        help="Also cache and verify the branch-B Hugging Face detectors",
    )
    args = parser.parse_args(argv)

    setup_logging()
    ensure_dirs()
    try:
        path = ensure_yunet_model(force=args.force)
    except Exception as exc:
        logger.error("Model fetch failed: %s", exc)
        print(f"FAILED: {exc}")
        return 1

    digest = sha256_file(path)
    if digest != YUNET_SHA256:
        print(f"FAILED: hash mismatch for {path}: {digest}")
        return 1
    print(f"YuNet OK: {path}")
    print(f"  sha256 {digest}")
    print(f"  size   {path.stat().st_size} bytes")

    if args.branches:
        failures = fetch_branches()
        if failures:
            print(f"FAILED: {failures} branch-B detector(s) failed")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
