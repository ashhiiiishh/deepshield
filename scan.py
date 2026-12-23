"""DeepShield command-line scanner.

Usage::

    python -m deepshield.scan path/to/image.jpg
    python -m deepshield.scan path/to/image.jpg --pretty --no-metadata
    python -m deepshield.scan path/to/image.jpg --branch-b swin_umm --branch-a baseline_b0

The result is written to stdout as JSON so it can be piped into other tools.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from deepshield.config import ALLOWED_VIDEO_EXTENSIONS, FAKE_THRESHOLD
from deepshield.core.errors import DeepShieldError
from deepshield.logging_setup import setup_logging

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m deepshield.scan",
        description="Scan an image or video for deepfake / AI-generation evidence.",
    )
    parser.add_argument("path", help="File to scan")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print the JSON output")
    parser.add_argument("--no-metadata", action="store_true", help="Skip metadata forensics")
    parser.add_argument("--branch-a", default="hybrid", help="Branch-A model name")
    parser.add_argument("--branch-b", default="swin_smogy", help="Branch-B detector key")
    parser.add_argument("--threshold", type=float, default=FAKE_THRESHOLD)
    parser.add_argument(
        "--save-scan",
        action="store_true",
        help="Record the scan in the local database (history).",
    )
    parser.add_argument("--username", default=None, help="User for --save-scan")
    parser.add_argument("--video-fps", type=float, default=None, help="Video sampling rate")
    return parser


def scan_video(
    path: Path,
    *,
    branch_a_model: str,
    branch_b_model: str,
    use_metadata: bool,
    threshold: float,
    fps: float | None = None,
) -> dict:
    """Scan a video file and return the JSON payload."""
    from deepshield.core.errors import InvalidInputError

    try:
        from deepshield.core.video_detector import analyze_video
    except ImportError as exc:
        raise InvalidInputError(
            "Video analysis is delivered in Phase 4; the video module is not "
            "installed in this build."
        ) from exc

    result = analyze_video(
        path,
        branch_a_model=branch_a_model,
        branch_b_model=branch_b_model,
        use_metadata=use_metadata,
        threshold=threshold,
        sample_fps=fps,
    )
    return result.as_dict()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging()

    target = Path(args.path)
    if not target.is_file():
        print(json.dumps({"error": f"File not found: {target}"}))
        return 2

    suffix = target.suffix.lower()
    try:
        if suffix in ALLOWED_VIDEO_EXTENSIONS:
            payload = scan_video(
                target,
                branch_a_model=args.branch_a,
                branch_b_model=args.branch_b,
                use_metadata=not args.no_metadata,
                threshold=args.threshold,
                fps=args.video_fps,
            )
        elif suffix in IMAGE_SUFFIXES:
            from deepshield.core.image_detector import analyze_image

            analysis = analyze_image(
                target,
                branch_a_model=args.branch_a,
                branch_b_model=args.branch_b,
                use_metadata=not args.no_metadata,
                threshold=args.threshold,
            )
            payload = analysis.as_dict()
        else:
            print(json.dumps({"error": f"Unsupported file type: {suffix}"}))
            return 2
    except DeepShieldError as exc:
        logger.error("Scan failed: %s", exc)
        print(json.dumps({"error": str(exc), "type": type(exc).__name__}))
        return 1
    except (OSError, ValueError) as exc:
        logger.error("Scan failed: %s", exc)
        print(json.dumps({"error": str(exc), "type": type(exc).__name__}))
        return 1

    if args.save_scan:
        payload["history_saved"] = _save_to_history(target, payload, args.username)

    print(json.dumps(payload, indent=2 if args.pretty else None, default=str))
    return 0


def _save_to_history(path: Path, payload: dict, username: str | None) -> dict:
    """Store the scan in SQLite (best effort, reports failures)."""
    try:
        from deepshield.core import db

        db.init_db()
        user = db.get_user_by_username(username) if username else None
        scan_id = db.record_scan(
            user_id=int(user["id"]) if user else None,
            filename=path.name,
            media_type="video" if path.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS else "image",
            verdict=str(payload.get("verdict", "UNCERTAIN")),
            confidence=float(payload.get("confidence", 0.0)),
            model_used=str(payload.get("branches", {}).get("branch_b", {}).get("model", "unknown")),
            device=str(payload.get("performance", {}).get("device", "cpu")),
            processing_ms=float(payload.get("performance", {}).get("processing_ms", 0.0)),
            metadata=payload.get("metadata"),
            evidence=payload.get("evidence"),
        )
        return {"scan_id": scan_id, "user_id": user["id"] if user else None}
    except Exception as exc:  # history is best effort, never fatal for the scan
        logger.warning("Could not save scan to history: %s", exc)
        return {"error": str(exc)}


if __name__ == "__main__":
    sys.exit(main())
