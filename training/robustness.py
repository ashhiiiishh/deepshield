"""Robustness slices: re-compressed, rescaled and social-media re-saved media.

Applied to evaluation sets only (never to training data) so that the reported
degradation numbers describe real-world redistribution pipelines.

Slices
------
``jpeg_q30`` ... ``jpeg_q90``  re-compression at the given quality
``resize_0_5`` / ``resize_0_75``  downscale, then re-encode at q75
``social_resave``  max side 1600 px, q75, light unsharp mask (messaging apps)

Usage::

    python -m deepshield.training.robustness --variant letterbox --split external_test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageFilter

from deepshield.config import (
    DATA_DIR,
    MANIFEST_DIR,
    NORMALIZE_JPEG_QUALITY,
    PREPROCESS_VARIANTS,
    PROCESSED_DIR,
    ROBUSTNESS_DIR,
    ROBUSTNESS_JPEG_QUALITIES,
    ROBUSTNESS_RESIZE_SCALES,
    ROBUSTNESS_SOCIAL_MAX_SIDE,
    ROBUSTNESS_SOCIAL_QUALITY,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Slice:
    """One degradation recipe."""

    name: str
    kind: str
    parameter: float

    def apply(self, image: Image.Image) -> Image.Image:
        """Return the degraded image."""
        if self.kind == "jpeg":
            return image
        if self.kind == "resize":
            width, height = image.size
            scale = float(self.parameter)
            return image.resize(
                (max(1, int(width * scale)), max(1, int(height * scale))),
                Image.Resampling.LANCZOS,
            )
        if self.kind == "social":
            width, height = image.size
            longest = max(width, height)
            if longest > ROBUSTNESS_SOCIAL_MAX_SIDE:
                scale = ROBUSTNESS_SOCIAL_MAX_SIDE / longest
                image = image.resize(
                    (max(1, int(width * scale)), max(1, int(height * scale))),
                    Image.Resampling.LANCZOS,
                )
            return image.filter(ImageFilter.UnsharpMask(radius=1.2, percent=80, threshold=3))
        raise ValueError(f"Unknown slice kind: {self.kind}")


def build_slices() -> list[Slice]:
    """Return every robustness slice definition."""
    slices = [Slice(f"jpeg_q{quality}", "jpeg", quality) for quality in ROBUSTNESS_JPEG_QUALITIES]
    slices.extend(
        Slice(f"resize_{str(scale).replace('.', '_')}", "resize", scale)
        for scale in ROBUSTNESS_RESIZE_SCALES
    )
    slices.append(Slice("social_resave", "social", ROBUSTNESS_SOCIAL_QUALITY))
    return slices


def _process(args: tuple[str, str, str, str]) -> str:
    slice_name, kind, parameter, source = args
    source_path = Path(source)
    destination = (
        ROBUSTNESS_DIR
        / slice_name
        / source_path.relative_to(PROCESSED_DIR)
    )
    if destination.exists():
        return str(destination)
    recipe = Slice(slice_name, kind, float(parameter))
    with Image.open(source_path) as handle:
        image = handle.convert("RGB")
        image = recipe.apply(image)
        quality = int(recipe.parameter) if recipe.kind == "jpeg" else NORMALIZE_JPEG_QUALITY
        if recipe.kind == "social":
            quality = ROBUSTNESS_SOCIAL_QUALITY
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(
            destination,
            format="JPEG",
            quality=quality,
            subsampling=0,
            optimize=False,
            progressive=False,
        )
    return str(destination)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate DeepShield robustness slices")
    parser.add_argument(
        "--variant",
        action="append",
        choices=list(PREPROCESS_VARIANTS),
        help="Variant to degrade (repeatable).",
    )
    parser.add_argument("--split", default="external_test", help="Split to degrade.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    variants = args.variant or list(PREPROCESS_VARIANTS)
    slices = build_slices()

    manifest_rows: list[dict[str, str]] = []
    for variant in variants:
        directory = MANIFEST_DIR / variant
        if not directory.exists():
            logger.warning("No manifests for %s", variant)
            continue
        for manifest in sorted(directory.glob("*.csv")):
            with manifest.open(encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row["variant"] != variant or row["split"] != args.split:
                        continue
                    source = Path(row["processed_path"])
                    if not source.is_absolute():
                        source = DATA_DIR / source
                    if not source.exists():
                        continue
                    for recipe in slices:
                        relative = source.relative_to(PROCESSED_DIR)
                        destination = ROBUSTNESS_DIR / recipe.name / relative
                        manifest_rows.append(
                            {
                                "variant": variant,
                                "slice": recipe.name,
                                "split": args.split,
                                "label": row["label"],
                                "generator": row["generator"],
                                "overlap_class": row["overlap_class"],
                                "source_sha256": row["source_sha256"],
                                "source_path": str(source),
                                "path": str(destination),
                            }
                        )

    if not manifest_rows:
        logger.warning("Nothing to degrade (no matching manifest rows)")
        return 0

    jobs = [
        (
            row["slice"],
            next(s.kind for s in slices if s.name == row["slice"]),
            next(str(s.parameter) for s in slices if s.name == row["slice"]),
            row["source_path"],
        )
        for row in manifest_rows
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(_process, jobs, chunksize=32))

    out_path = MANIFEST_DIR / "robustness.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    digest = hashlib.sha256(str(len(manifest_rows)).encode()).hexdigest()[:8]
    logger.info(
        "Wrote %d degraded files across %d slices -> %s",
        len(manifest_rows),
        len(slices),
        out_path,
    )
    print(f"robustness manifest: {out_path} ({len(manifest_rows)} rows, digest {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
