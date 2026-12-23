"""Build the fixed sample set used by the CLI smoke scan.

Copies a handful of prepared images into ``data/samples/<kind>/`` and renders
a short video from a few frames so the smoke scan covers an image, a
face-swap frame, an AI-generated frame and a video.

Usage::

    python -m deepshield.scripts.make_samples --variant letterbox
"""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
import subprocess

from deepshield.config import DATA_DIR, MANIFEST_DIR, resolve_tool

logger = logging.getLogger(__name__)

SAMPLES_DIR = DATA_DIR / "samples"


def _load_rows(variant: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    directory = MANIFEST_DIR / variant
    for path in sorted(directory.glob("*.csv")):
        with path.open(encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def _copy_samples(rows: list[dict[str, str]], variant: str) -> int:
    """Copy up to two images per kind into the sample folders."""
    wanted = {
        "real": lambda row: row["label"] == "real" and row["role"] != "external",
        "ai_generated": lambda row: row["label"] == "fake" and row["role"] != "external",
        "faceswap": lambda row: row["dataset"] == "tiny-genimage" and row["label"] == "fake",
    }
    copied = 0
    for kind, predicate in wanted.items():
        target_dir = SAMPLES_DIR / kind
        target_dir.mkdir(parents=True, exist_ok=True)
        taken = 0
        for row in rows:
            if taken >= 2:
                break
            if not predicate(row):
                continue
            source = DATA_DIR / row["processed_path"]
            if not source.is_file():
                continue
            shutil.copy2(source, target_dir / f"{variant}_{source.name}")
            taken += 1
            copied += 1
    return copied


def _make_video(rows: list[dict[str, str]], variant: str) -> bool:
    """Render a 2 second video from a few prepared frames."""
    ffmpeg = resolve_tool("ffmpeg")
    if ffmpeg is None:
        logger.warning("ffmpeg unavailable: skipping the video sample")
        return False
    frames = [
        DATA_DIR / row["processed_path"]
        for row in rows
        if row["role"] != "external" and (DATA_DIR / row["processed_path"]).is_file()
    ][:12]
    if len(frames) < 4:
        logger.warning("Not enough frames for a video sample")
        return False
    target_dir = SAMPLES_DIR / "video"
    target_dir.mkdir(parents=True, exist_ok=True)
    listing = target_dir / "frames.txt"
    listing.write_text(
        "\n".join(f"file '{frame.resolve()}'\nduration 0.2" for frame in frames), encoding="utf-8"
    )
    output = target_dir / f"{variant}_sample.mp4"
    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-pix_fmt",
            "yuv420p",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    listing.unlink(missing_ok=True)
    if result.returncode != 0:
        logger.warning("ffmpeg failed: %s", result.stderr[-300:])
        return False
    return output.is_file()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the DeepShield sample set")
    parser.add_argument("--variant", default="letterbox")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    rows = _load_rows(args.variant)
    if not rows:
        print(f"No manifest rows for variant '{args.variant}'; run make prepare-data first.")
        return 1

    copied = _copy_samples(rows, args.variant)
    video = _make_video(rows, args.variant)
    print(f"copied {copied} sample images into {SAMPLES_DIR}")
    print(f"video sample: {'created' if video else 'skipped'}")
    for path in sorted(SAMPLES_DIR.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(SAMPLES_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
