"""Dataset discovery, normalization and split preparation.

Two preprocessing variants are produced for every source image:

``letterbox``
    Aspect-preserving pad to a square, resized to 224x224.
``nativecrop``
    Random 224x224 crop taken at the **native** resolution (no resampling).

Both variants are re-encoded to JPEG q75 4:4:4 without EXIF so that real and
fake images share one format/resize/compression distribution.  Source
geometry (width/height/megapixels) is recorded so the format-only probe can
test whether geometry alone predicts the label.

Splits are assigned by hashing the *source* file, so duplicate files always
land in the same split and no image can leak across train/val/test/external.

Usage::

    python -m deepshield.training.prepare_data --dataset tiny-genimage
    python -m deepshield.training.prepare_data --dataset synthbuster --variant all
    python -m deepshield.training.prepare_data --dataset all --dry-run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from deepshield.config import (
    CANONICAL_SIZE,
    DATA_DIR,
    EXTERNAL_BONUS_GENERATORS,
    EXTERNAL_OVERLAP_OVERRIDES,
    MANIFEST_DIR,
    NATIVE_CROP_SIZE,
    NORMALIZE_JPEG_QUALITY,
    NORMALIZE_JPEG_SUBSAMPLING,
    NORMALIZE_SIZE,
    PREPROCESS_VARIANTS,
    PROCESSED_DIR,
    RANDOM_CROP_SEED,
    RAW_DATA_DIR,
    SLICE_BENCHMARK,
    SLICE_BONUS,
    SLICE_OFFICIAL,
    SLICE_REAL,
)

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
try:  # pragma: no cover - optional dependency
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test_benchmark": 0.15}

# --- generator name inference ------------------------------------------------
GENERATOR_ALIASES: dict[str, tuple[str, ...]] = {
    "real": ("real", "nature", "photo", "photos", "raise1k", "raise"),
    "midjourney": ("midjourney", "midjourneyv5", "mj5"),
    "flux_1_dev": ("flux1dev",),
    "flux_1_schnell": ("flux1schnell",),
    "imagen_3": ("imagen3",),
    "stable_diffusion_1_3": ("stablediffusion13", "sd13", "stablediffusionv13"),
    "stable_diffusion_1_4": ("stablediffusion14", "sd14", "stablediffusionv14"),
    "stable_diffusion_1_5": ("stablediffusion15", "sd15", "stablediffusionv15"),
    "stable_diffusion_2": ("stablediffusion2", "sd2", "stablediffusionv2"),
    "stable_diffusion_xl": ("stablediffusionxl", "sdxl", "stablediffusionxl"),
    "stable_diffusion_3": ("stablediffusion3", "sd3", "stablediffusion3", "sd3medium"),
    "dalle_2": ("dalle2", "dalle2", "openai2"),
    "dalle_3": ("dalle3", "dalle3", "openai3"),
    "firefly": ("firefly", "adobefirefly"),
    "glide": ("glide",),
    "adm": ("adm",),
    "biggan": ("biggan",),
    "vqdm": ("vqdm",),
    "wukong": ("wukong",),
}

FAKE_TOKENS = {"ai", "fake", "fakeimages", "synthetic", "syntheticimages", "generated"}
REAL_TOKENS = {
    "nature",
    "real",
    "realimages",
    "pristine",
    "original",
    "live",
    "raise",
    "raise1k",
}

GENERATOR_FAMILY = {
    "stable_diffusion_1_3": "stable_diffusion",
    "stable_diffusion_1_4": "stable_diffusion",
    "stable_diffusion_1_5": "stable_diffusion",
    "stable_diffusion_2": "stable_diffusion",
    "stable_diffusion_xl": "stable_diffusion",
    "stable_diffusion_3": "stable_diffusion",
    "flux_1_dev": "flux",
    "flux_1_schnell": "flux",
}


def _normalize_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def infer_generator(parts: tuple[str, ...]) -> str:
    """Infer a canonical generator name from path components."""
    for part in parts:
        token = _normalize_token(part)
        if not token:
            continue
        for canonical, aliases in GENERATOR_ALIASES.items():
            for alias in aliases:
                alias_token = _normalize_token(alias)
                if (
                    token == alias_token
                    or token.endswith(alias_token)
                    or token.startswith(alias_token)
                ):
                    return canonical
    return "unknown"


def infer_label(parts: tuple[str, ...]) -> str | None:
    """Infer ``fake``/``real`` from path components, or ``None`` if unclear."""
    for part in parts:
        token = _normalize_token(part)
        if token in FAKE_TOKENS:
            return "fake"
        if token in REAL_TOKENS:
            return "real"
    return None


@dataclass
class SourceItem:
    """One discovered source image."""

    path: Path
    label: str
    generator: str
    dataset: str
    role: str
    source_sha256: str = ""
    orig_width: int = 0
    orig_height: int = 0
    orig_bytes: int = 0
    orig_format: str = ""
    overlap_class: str = ""
    duplicates: int = 0
    rows: list[dict[str, object]] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    """Hex SHA256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_for_hash(digest: str, fractions: dict[str, float] = SPLIT_FRACTIONS) -> str:
    """Map a content hash to a deterministic split."""
    bucket = int(digest[:8], 16) % 10_000 / 10_000
    cumulative = 0.0
    for split, fraction in fractions.items():
        cumulative += fraction
        if bucket < cumulative:
            return split
    return "test_benchmark"


def overlap_class_for(generator: str, benchmark_generators: set[str]) -> str:
    """Classify an external generator as unseen / overlapping-exact / family."""
    if generator in benchmark_generators:
        return "overlapping-exact"
    family = GENERATOR_FAMILY.get(generator)
    if family and any(GENERATOR_FAMILY.get(other) == family for other in benchmark_generators):
        return "overlapping-family"
    if generator.replace("_", " ") in EXTERNAL_OVERLAP_OVERRIDES:
        return "overlapping-forced"
    generator_text = generator.replace("_", " ")
    if any(
        override.replace("_", " ") in generator_text for override in EXTERNAL_OVERLAP_OVERRIDES
    ):
        return "overlapping-forced"
    return "unseen"


#: Datasets that provide only synthetic images and act as the external set.
EXTERNAL_DATASETS = {"synthbuster", "synthbuster-hf"}


def discover(dataset: str, root: Path) -> list[SourceItem]:
    """Discover source images under ``root`` with inferred labels/generators."""
    items: list[SourceItem] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        parts = tuple(part.lower() for part in path.relative_to(root).parts[:-1])
        label = infer_label(parts)
        if label is None:
            label = "fake" if dataset in EXTERNAL_DATASETS else None
        if label is None:
            logger.warning("Skipping (no label): %s", path)
            continue
        role = "external" if dataset in EXTERNAL_DATASETS else "benchmark"
        items.append(
            SourceItem(
                path=path,
                label=label,
                generator=infer_generator(parts),
                dataset=dataset,
                role=role,
                orig_bytes=path.stat().st_size,
                orig_format=path.suffix.lower().lstrip("."),
            )
        )
    return items


def read_normalized(path: Path, variant: str) -> tuple[Image.Image, int, int]:
    """Load an image, apply EXIF orientation, and produce a variant crop.

    Returns:
        ``(image, orig_width, orig_height)`` where the image is RGB.
    """
    with Image.open(path) as handle:
        handle = ImageOps.exif_transpose(handle)
        if handle.mode in {"RGBA", "LA"}:
            background = Image.new("RGBA", handle.size, (255, 255, 255, 255))
            handle = Image.alpha_composite(background, handle.convert("RGBA"))
        image = handle.convert("RGB")
        orig_width, orig_height = image.size

        if variant == "letterbox":
            image = _letterbox(image, NORMALIZE_SIZE)
        elif variant == "nativecrop":
            image = _native_crop(image, NATIVE_CROP_SIZE, path)
        elif variant == "squash224":
            image = image.resize((NORMALIZE_SIZE, NORMALIZE_SIZE), Image.Resampling.LANCZOS)
        elif variant == "square224":
            image = _square_crop(image, NORMALIZE_SIZE)
        elif variant == "canonical224":
            image = _canonical_resize(image, NORMALIZE_SIZE)
        else:
            raise ValueError(f"Unknown variant: {variant}")
    return image, orig_width, orig_height


def _letterbox(image: Image.Image, size: int) -> Image.Image:
    """Pad to a square with edge-replicated pixels, then resize to ``size``."""
    width, height = image.size
    side = max(width, height)
    if (width, height) != (side, side):
        canvas = Image.new("RGB", (side, side))
        canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        image = canvas
    return image.resize((size, size), Image.Resampling.LANCZOS)


def _canonical_resize(image: Image.Image, size: int) -> Image.Image:
    """Squash the full frame to a canonical resolution, then resize to ``size``.

    Every image is resampled through the same intermediate size, so the
    *resampling history* (and therefore the sharpness statistics) is far more
    comparable across the dataset than when each image is resized directly
    from its own native resolution.
    """
    canonical = image.resize((CANONICAL_SIZE, CANONICAL_SIZE), Image.Resampling.LANCZOS)
    return canonical.resize((size, size), Image.Resampling.LANCZOS)


def _square_crop(image: Image.Image, size: int) -> Image.Image:
    """Centre-crop the largest square at native resolution, then resize.

    This removes the aspect-ratio cue: every output is a square window of the
    original frame, so a model cannot infer the source shape from the pixels.
    """
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize(
        (size, size), Image.Resampling.LANCZOS
    )


def _native_crop(image: Image.Image, size: int, path: Path) -> Image.Image:
    """Take a deterministic random ``size`` crop at native resolution."""
    width, height = image.size
    if width < size or height < size:
        canvas = Image.new("RGB", (max(width, size), max(height, size)))
        canvas.paste(image, (0, 0))
        image = canvas
        width, height = image.size
    seed = int(hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed ^ RANDOM_CROP_SEED)
    left = rng.randint(0, width - size)
    top = rng.randint(0, height - size)
    return image.crop((left, top, left + size, top + size))


def encode_jpeg(image: Image.Image, path: Path, quality: int = NORMALIZE_JPEG_QUALITY) -> None:
    """Write a JPEG without EXIF/ICC so all images share one format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(
        path,
        format="JPEG",
        quality=quality,
        subsampling=NORMALIZE_JPEG_SUBSAMPLING,
        optimize=False,
        progressive=False,
    )


def output_path(
    dataset: str, split: str, label: str, generator: str, digest: str, variant: str
) -> Path:
    """Deterministic destination path for a normalized image."""
    return (
        PROCESSED_DIR
        / variant
        / dataset
        / split
        / label
        / generator
        / f"{digest[:20]}.jpg"
    )


def slice_for(item: SourceItem) -> str:
    """Return the evaluation slice of one item.

    Benchmark rows are ``benchmark``.  External rows are ``bonus`` for the
    generators that are not part of the original Synthbuster release,
    ``real`` for the matched real images, and ``synthbuster`` for the original
    nine generators.
    """
    if item.role != "external":
        return SLICE_BENCHMARK
    if item.generator in EXTERNAL_BONUS_GENERATORS:
        return SLICE_BONUS
    if item.label == "real":
        return SLICE_REAL
    return SLICE_OFFICIAL


def process_item(args: tuple[SourceItem, str]) -> SourceItem:
    """Normalize one source image for one variant (worker function)."""
    item, variant = args
    image, orig_width, orig_height = read_normalized(item.path, variant)
    item.orig_width = orig_width
    item.orig_height = orig_height

    split = "external_test" if item.role == "external" else split_for_hash(item.source_sha256)
    slice_name = slice_for(item)
    destination = output_path(
        item.dataset, split, item.label, item.generator, item.source_sha256, variant
    )
    if not destination.exists():
        encode_jpeg(image, destination)
    item.rows.append(
        {
            "variant": variant,
            "dataset": item.dataset,
            "role": item.role,
            "split": split,
            "slice": slice_name,
            "label": item.label,
            "generator": item.generator,
            "overlap_class": item.overlap_class,
            "source_path": str(item.path),
            "source_sha256": item.source_sha256,
            "processed_path": str(destination.relative_to(DATA_DIR)),
            "orig_width": orig_width,
            "orig_height": orig_height,
            "orig_megapixels": round(orig_width * orig_height / 1_000_000, 4),
            "orig_format": item.orig_format,
            "orig_bytes": item.orig_bytes,
        }
    )
    return item


def write_manifest(rows: list[dict[str, object]], variant: str, dataset: str) -> Path:
    """Write a CSV manifest for one dataset/variant."""
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    path = MANIFEST_DIR / variant / f"{dataset}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "variant",
        "dataset",
        "role",
        "split",
        "slice",
        "label",
        "generator",
        "overlap_class",
        "source_path",
        "source_sha256",
        "processed_path",
        "orig_width",
        "orig_height",
        "orig_megapixels",
        "orig_format",
        "orig_bytes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Manifest written: %s (%d rows)", path, len(rows))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare DeepShield datasets")
    parser.add_argument(
        "--dataset",
        action="append",
        choices=[
            "tiny-genimage",
            "tiny-genimage-hf",
            "synthbuster",
            "synthbuster-hf",
            "all",
        ],
        help="Dataset to process (repeatable).",
    )
    parser.add_argument(
        "--variant",
        default="all",
        choices=[*PREPROCESS_VARIANTS, "all"],
        help="Preprocessing variant.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report only, write nothing.")
    parser.add_argument(
        "--limit", type=int, default=0, help="Process at most N images per dataset."
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    datasets = (
        ["tiny-genimage", "tiny-genimage-hf", "synthbuster", "synthbuster-hf"]
        if args.dataset and "all" in args.dataset
        else (args.dataset or [])
    )
    if not datasets:
        parser.error("choose --dataset")
    variants = list(PREPROCESS_VARIANTS) if args.variant == "all" else [args.variant]

    all_rows: dict[tuple[str, str], list[dict[str, object]]] = {}
    benchmark_generators: set[str] = set()

    for dataset in datasets:
        root = RAW_DATA_DIR / dataset / "extracted"
        if not root.exists():
            logger.warning("Missing %s (download it first)", root)
            continue
        items = discover(dataset, root)
        if args.limit:
            items = items[: args.limit]
        for item in items:
            item.source_sha256 = sha256_file(item.path)
        logger.info("%s: discovered %d images", dataset, len(items))
        if dataset not in EXTERNAL_DATASETS:
            benchmark_generators.update(item.generator for item in items)

        for variant in variants:
            rows: list[dict[str, object]] = []
            for item in items:
                if item.role == "external":
                    item.overlap_class = overlap_class_for(item.generator, benchmark_generators)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                jobs = [(item, variant) for item in items]
                for processed in pool.map(process_item, jobs, chunksize=32):
                    rows.extend(processed.rows)
            all_rows[(dataset, variant)] = rows
            if not args.dry_run:
                write_manifest(rows, variant, dataset)

    if args.dry_run:
        for (dataset, variant), rows in all_rows.items():
            counts: dict[tuple[str, str], int] = {}
            for row in rows:
                key = (str(row["split"]), str(row["label"]))
                counts[key] = counts.get(key, 0) + 1
            print(f"{dataset} [{variant}] {len(rows)} images")
            for key in sorted(counts):
                print(f"   {key[0]:<16} {key[1]:<5} {counts[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
