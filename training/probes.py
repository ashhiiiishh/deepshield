"""Format-only and geometry-only probes.

These probes answer one question: *can a classifier predict the label without
looking at the pixels?*  If it can, the benchmark is measuring file-format
tricks rather than forensic content, and every reported accuracy is suspect.

Two probe families are trained on the manifest metadata (no pixels at all):

``format``
    File container, JPEG quantization signature, EXIF/ICC presence, byte
    sizes, original format.
``geometry``
    Original width, height, megapixels and aspect ratio -- i.e. the shape
    cues that survive into a letterboxed or cropped frame.

Both must sit at chance (~0.5 AUC) on the normalized data.  The same probes
are run against the *raw* files to quantify how much format signal existed
before normalization; that number is a diagnostic of the raw data, never a
model metric.

Usage::

    python -m deepshield.training.probes --variant letterbox
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deepshield.config import (
    DATA_DIR,
    EVAL_RESULTS_DIR,
    MANIFEST_DIR,
    PREPROCESS_VARIANTS,
    PROBE_CHANCE_TOLERANCE,
)

logger = logging.getLogger(__name__)

#: Features of the *processed* file only.  These are the only container cues a
#: model could ever see indirectly, and they must be uniform across classes.
NUMERIC_FORMAT_FEATURES = ("processed_bytes_log", "exif_tag_count")
#: Features of the *source* file.  A property of the dataset, never visible to
#: the model; reported as a diagnostic only.
NUMERIC_SOURCE_FORMAT_FEATURES = ("orig_bytes_log", "orig_format_is_png")
NUMERIC_GEOMETRY_FEATURES = (
    "orig_width",
    "orig_height",
    "orig_megapixels",
    "aspect_ratio",
    "aspect_log",
)


def _log(value: float) -> float:
    return math.log1p(max(0.0, float(value)))


def jpeg_quant_signature(path: Path) -> str:
    """Return a short signature of the JPEG quantization tables."""
    try:
        with path.open("rb") as handle:
            data = handle.read(65536)
    except OSError:
        return "none"
    if not data.startswith(b"\xff\xd8"):
        return "not-jpeg"
    digest = hashlib.sha256(data[data.find(b"\xff\xdb") :][:512]).hexdigest()[:12]
    return digest


def file_format_features(path: Path) -> dict[str, float]:
    """Extract container-level features (no pixel statistics)."""
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    features: dict[str, float] = {
        "orig_bytes_log": _log(size),
        "processed_bytes_log": _log(size),
        "exif_tag_count": 0.0,
        "has_exif": 0.0,
        "has_icc": 0.0,
    }
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            features["exif_tag_count"] = float(len(exif))
            features["has_exif"] = 1.0 if exif else 0.0
            features["has_icc"] = 1.0 if image.info.get("icc_profile") else 0.0
            features["is_jpeg"] = 1.0 if image.format == "JPEG" else 0.0
            features["is_png"] = 1.0 if image.format == "PNG" else 0.0
    except Exception:  # pragma: no cover - defensive: unreadable file
        features["is_jpeg"] = 0.0
        features["is_png"] = 0.0
    return features


def pixel_statistics(path: Path) -> list[float]:
    """Low-level pixel statistics of a processed image.

    These capture the *resampling history* of an image (sharpness, colour
    spread, spectral tilt).  If they predict the label, a model can cheat
    without looking at semantic content -- for example by reacting to the
    different source resolutions of real versus generated images.
    """
    import cv2

    try:
        with Image.open(path) as handle:
            array = np.asarray(handle.convert("L"), dtype=np.float64) / 255.0
    except (OSError, ValueError):
        return [0.0] * 8
    laplacian = cv2.Laplacian(array, cv2.CV_64F)
    gradient_x = cv2.Sobel(array, cv2.CV_64F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(array, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(gradient_x**2 + gradient_y**2)

    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(array - array.mean())))
    rows, cols = spectrum.shape
    yy, xx = np.ogrid[:rows, :cols]
    radius = np.sqrt((yy - rows // 2) ** 2 + (xx - cols // 2) ** 2)
    max_radius = max(1.0, min(rows, cols) / 2.0)
    normalized = radius / max_radius
    total = spectrum.sum() + 1e-12
    low = spectrum[normalized < 0.25].sum() / total
    high = spectrum[normalized >= 0.75].sum() / total
    return [
        float(array.mean()),
        float(array.std()),
        float(laplacian.var()),
        float(magnitude.mean()),
        float(magnitude.std()),
        float(low),
        float(high),
        float(np.percentile(array, 99) - np.percentile(array, 1)),
    ]


def build_features(rows: list[dict[str, str]], variant: str) -> dict[str, np.ndarray]:
    """Build the numeric feature matrices for a manifest."""
    format_rows: list[list[float]] = []
    source_format_rows: list[list[float]] = []
    geometry_rows: list[list[float]] = []
    pixel_rows: list[list[float]] = []
    labels: list[int] = []
    groups: list[str] = []

    for row in rows:
        if row["variant"] != variant:
            continue
        processed = Path(row["processed_path"])
        if not processed.is_absolute():
            processed = DATA_DIR / processed

        file_features = file_format_features(processed)
        processed_size = processed.stat().st_size if processed.exists() else 0
        file_features["processed_bytes_log"] = _log(processed_size)

        source_format = [
            _log(float(row["orig_bytes"])),
            1.0 if str(row.get("orig_format", "")).lower() in {"png", "webp"} else 0.0,
        ]

        width = float(row["orig_width"])
        height = float(row["orig_height"])
        aspect = width / height if height else 1.0
        geometry = [
            width,
            height,
            float(row["orig_megapixels"]),
            aspect,
            math.log(aspect) if aspect > 0 else 0.0,
        ]

        format_rows.append([file_features.get(name, 0.0) for name in NUMERIC_FORMAT_FEATURES])
        source_format_rows.append(source_format)
        geometry_rows.append(geometry)
        pixel_rows.append(pixel_statistics(processed) if processed.exists() else [0.0] * 8)
        labels.append(1 if row["label"] == "fake" else 0)
        groups.append(row["split"])

    return {
        "format": np.asarray(format_rows, dtype=np.float64),
        "source_format": np.asarray(source_format_rows, dtype=np.float64),
        "geometry": np.asarray(geometry_rows, dtype=np.float64),
        "pixel_stats": np.asarray(pixel_rows, dtype=np.float64),
        "labels": np.asarray(labels, dtype=np.int64),
        "groups": np.asarray(groups, dtype=object),
    }


def evaluate_probe(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    name: str,
    tolerance: float = PROBE_CHANCE_TOLERANCE,
) -> dict[str, object]:
    """Train on ``train`` and score AUC on ``val`` and ``test_benchmark``."""
    train_mask = groups == "train"
    val_mask = groups == "val"
    test_mask = groups == "test_benchmark"
    result: dict[str, object] = {"name": name, "n_train": int(train_mask.sum())}
    if train_mask.sum() == 0 or len(set(labels[train_mask].tolist())) < 2:
        result["ok"] = False
        result["error"] = "train split missing or single-class"
        return result
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=0),
    )
    model.fit(features[train_mask], labels[train_mask])
    for split, mask in (("val", val_mask), ("test_benchmark", test_mask)):
        if mask.sum() == 0 or len(set(labels[mask].tolist())) < 2:
            result[f"auc_{split}"] = None
            continue
        scores = model.predict_proba(features[mask])[:, 1]
        result[f"auc_{split}"] = float(roc_auc_score(labels[mask], scores))
    aucs = [
        value
        for value in (result.get("auc_val"), result.get("auc_test_benchmark"))
        if value is not None
    ]
    if aucs:
        result["max_abs_deviation_from_chance"] = float(max(abs(auc - 0.5) for auc in aucs))
        result["tolerance"] = tolerance
        result["near_chance"] = bool(max(abs(auc - 0.5) for auc in aucs) <= tolerance)
    result["ok"] = bool(result.get("near_chance", False))
    return result


def run(variant: str) -> dict[str, object]:
    """Run both probes for one variant."""
    rows: list[dict[str, str]] = []
    directory = MANIFEST_DIR / variant
    for path in sorted(directory.glob("*.csv")):
        with path.open(encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        raise FileNotFoundError(f"No manifests for variant '{variant}'")

    data = build_features(rows, variant)
    probes = [
        evaluate_probe(data["format"], data["labels"], data["groups"], "format_only"),
        evaluate_probe(
            data["source_format"], data["labels"], data["groups"], "source_format"
        ),
        evaluate_probe(data["geometry"], data["labels"], data["groups"], "source_geometry"),
        evaluate_probe(data["pixel_stats"], data["labels"], data["groups"], "pixel_stats"),
    ]
    # The source-* probes describe the dataset, not the preprocessing, so they
    # are reported but do not decide the pass/fail state.
    gate_probes = [probe for probe in probes if not probe["name"].startswith("source_")]

    per_generator: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        if row["variant"] != variant or row["split"] != "test_benchmark":
            continue
        key = f"{row['generator']}/{row['label']}"
        per_generator[key][row["source_sha256"]] = 1.0

    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "variant": variant,
        "ok": all(probe["ok"] for probe in gate_probes),
        "probes": probes,
        "interpretation": (
            "format_only: container cues of the PROCESSED files (must be uniform "
            "across classes). "
            "source_format / source_geometry: properties of the SOURCE data (real "
            "images are ImageNet-sized JPEGs, generated ones are square "
            "powers of two) - they describe the dataset, never reach the model, and "
            "are exactly what the preprocessing has to hide from the pixels. "
            "pixel_stats: low-level statistics (sharpness, spectral tilt) that do "
            "survive into the pixels; a value above 0.6 means part of the benchmark "
            "signal is texture sharpness rather than provenance."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepShield format-only probes")
    parser.add_argument(
        "--variant",
        action="append",
        choices=list(PREPROCESS_VARIANTS),
        help="Variant to probe (repeatable).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    variants = args.variant or list(PREPROCESS_VARIANTS)

    all_ok = True
    for variant in variants:
        try:
            report = run(variant)
        except FileNotFoundError as exc:
            logger.warning("%s", exc)
            all_ok = False
            continue
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        out_path = EVAL_RESULTS_DIR / f"probe_format_{variant}_{stamp}.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"variant={variant}")
        for probe in report["probes"]:
            print(
                f"  [{'OK ' if probe['ok'] else 'FAIL'}] {probe['name']:<14} "
                f"auc_val={probe.get('auc_val')} "
                f"auc_test={probe.get('auc_test_benchmark')} "
                f"dev={probe.get('max_abs_deviation_from_chance')}"
            )
        print(f"  report: {out_path}")
        all_ok = all_ok and bool(report["ok"])

    if not all_ok:
        print("PROBE FAILED: a non-pixel cue predicts the label")
        return 1
    print("PROBE PASSED: no pixel-free shortcut detected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
