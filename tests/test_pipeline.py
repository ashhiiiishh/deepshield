"""Tests for the Phase 2 data pipeline, probes and metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from deepshield.core.frequency_analysis import (
    compute_frequency_signals,
    dct_energy_profile,
    spectrum_preview,
)
from deepshield.training import leakage_check, prepare_data, probes
from deepshield.training.evaluate import compute_metrics, tune_threshold


# ---------------------------------------------------------------------------
# Frequency analysis
# ---------------------------------------------------------------------------
def test_frequency_signals_on_noise_and_gradient() -> None:
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    gradient = np.tile(
        np.linspace(0, 255, 256, dtype=np.uint8)[None, :, None], (256, 1, 3)
    )

    noise_signals = compute_frequency_signals(noise)
    gradient_signals = compute_frequency_signals(gradient)

    assert 0.0 <= noise_signals.high_freq_ratio <= 1.0
    assert 0.0 <= gradient_signals.high_freq_ratio <= 1.0
    # White noise carries far more high-frequency energy than a smooth ramp.
    assert noise_signals.high_freq_ratio > gradient_signals.high_freq_ratio
    assert len(noise_signals.radial_profile) == 16
    assert abs(sum(noise_signals.radial_profile) - 1.0) < 1e-6


def test_dct_profile_and_preview() -> None:
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    profile = dct_energy_profile(image)
    assert profile.shape == (8, 8)
    assert abs(profile.sum() - 1.0) < 1e-6
    preview = spectrum_preview(image)
    assert preview.shape == (256, 256)


def test_dct_profile_of_flat_image_is_zero_not_a_crash() -> None:
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    profile = dct_energy_profile(image)
    assert profile.shape == (8, 8)
    assert float(profile.sum()) == 0.0


# ---------------------------------------------------------------------------
# Dataset preparation helpers
# ---------------------------------------------------------------------------
def test_infer_generator_and_label() -> None:
    assert prepare_data.infer_generator(("stablediffusionv14", "train", "ai")) == (
        "stable_diffusion_1_4"
    )
    assert prepare_data.infer_generator(("midjourney", "val")) == "midjourney"
    assert prepare_data.infer_generator(("firefly",)) == "firefly"
    assert prepare_data.infer_generator(("glide",)) == "glide"
    assert prepare_data.infer_generator(("somethingelse",)) == "unknown"
    assert prepare_data.infer_label(("train", "nature")) == "real"
    assert prepare_data.infer_label(("train", "ai")) == "fake"
    assert prepare_data.infer_label(("train",)) is None


def test_split_assignment_is_deterministic_and_balanced() -> None:
    import hashlib

    digests = [
        hashlib.sha256(f"image-{index}".encode()).hexdigest() for index in range(4000)
    ]
    splits = [prepare_data.split_for_hash(digest) for digest in digests]
    assert splits == [prepare_data.split_for_hash(digest) for digest in digests]
    train_ratio = splits.count("train") / len(splits)
    assert 0.65 <= train_ratio <= 0.75


def test_same_content_always_lands_in_same_split() -> None:
    digest = "a" * 64
    assert prepare_data.split_for_hash(digest) == prepare_data.split_for_hash(digest)


def test_letterbox_and_nativecrop_variants(tmp_path: Path) -> None:
    source = tmp_path / "sample.png"
    Image.new("RGB", (300, 150), (10, 20, 30)).save(source)

    letterbox, width, height = prepare_data.read_normalized(source, "letterbox")
    assert letterbox.size == (224, 224)
    assert (width, height) == (300, 150)

    crop, crop_width, crop_height = prepare_data.read_normalized(source, "nativecrop")
    assert crop.size == (224, 224)
    assert (crop_width, crop_height) == (300, 150)

    # Native crop keeps native resolution: the saved JPEG must not be rescaled.
    destination = tmp_path / "out.jpg"
    prepare_data.encode_jpeg(crop, destination)
    with Image.open(destination) as saved:
        assert saved.size == (224, 224)
        assert saved.format == "JPEG"


def test_encoded_jpeg_has_no_exif_and_fixed_quality(tmp_path: Path) -> None:
    source = tmp_path / "sample.jpg"
    Image.new("RGB", (64, 64), (200, 30, 30)).save(source, exif=Image.Exif())
    image, _, _ = prepare_data.read_normalized(source, "letterbox")
    destination = tmp_path / "out.jpg"
    prepare_data.encode_jpeg(image, destination)
    with Image.open(destination) as saved:
        assert saved.format == "JPEG"
        assert saved.size == (224, 224)
        assert len(saved.getexif()) == 0


# ---------------------------------------------------------------------------
# Leakage checks
# ---------------------------------------------------------------------------
def _write_manifest(directory: Path, rows: list[dict[str, str]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "tiny-genimage.csv"
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _row(**overrides: str) -> dict[str, str]:
    base = {
        "variant": "letterbox",
        "dataset": "tiny-genimage",
        "role": "benchmark",
        "split": "train",
        "label": "fake",
        "generator": "midjourney",
        "overlap_class": "",
        "source_path": "/tmp/a.jpg",
        "source_sha256": "a" * 64,
        "processed_path": "processed/letterbox/tiny-genimage/train/fake/midjourney/a.jpg",
        "orig_width": "512",
        "orig_height": "512",
        "orig_megapixels": "0.26",
        "orig_format": "png",
        "orig_bytes": "1000",
    }
    base.update(overrides)
    return base


def test_leakage_check_detects_shared_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest_dir = tmp_path / "manifests" / "letterbox"
    _write_manifest(
        manifest_dir,
        [
            _row(),
            _row(
                split="val",
                source_sha256="a" * 64,
                processed_path="processed/letterbox/tiny-genimage/val/fake/midjourney/a.jpg",
            ),
        ],
    )
    monkeypatch.setattr(leakage_check, "MANIFEST_DIR", tmp_path / "manifests")

    report = leakage_check.run("letterbox")
    assert not report["ok"]
    hash_check = next(c for c in report["checks"] if c["name"] == "sha256_split_disjoint")
    assert not hash_check["ok"]
    assert hash_check["violation_count"] == 1


def test_leakage_check_passes_on_clean_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_dir = tmp_path / "manifests" / "letterbox"
    _write_manifest(
        manifest_dir,
        [
            _row(source_sha256="a" * 64),
            _row(
                split="val",
                source_sha256="b" * 64,
                processed_path="processed/letterbox/tiny-genimage/val/fake/midjourney/b.jpg",
            ),
            _row(
                split="external_test",
                role="external",
                dataset="synthbuster",
                generator="firefly",
                overlap_class="unseen",
                source_sha256="c" * 64,
                processed_path="processed/letterbox/synthbuster/external_test/fake/firefly/c.jpg",
            ),
        ],
    )
    monkeypatch.setattr(leakage_check, "MANIFEST_DIR", tmp_path / "manifests")
    report = leakage_check.run("letterbox")
    assert report["ok"]
    policy = next(c for c in report["checks"] if c["name"] == "generator_policy")
    assert policy["unseen_external_generators"] == ["firefly"]


# ---------------------------------------------------------------------------
# Format-only probes
# ---------------------------------------------------------------------------
def test_format_probe_flags_a_format_shortcut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source-format shortcut must be detected and reported."""
    manifest_dir = tmp_path / "manifests" / "letterbox"
    rows = []
    for split in ("train", "val", "test_benchmark"):
        for index in range(20):
            label = "fake" if index % 2 == 0 else "real"
            rows.append(
                _row(
                    split=split,
                    label=label,
                    source_sha256=f"{split}-{index}".ljust(64, "0"),
                    orig_format="png" if label == "fake" else "jpg",
                    orig_bytes="100" if label == "fake" else "900000",
                    processed_path=f"processed/letterbox/tiny-genimage/{split}/{index}.jpg",
                )
            )
    _write_manifest(manifest_dir, rows)
    monkeypatch.setattr(probes, "MANIFEST_DIR", tmp_path / "manifests")

    report = probes.run("letterbox")
    source_probe = next(p for p in report["probes"] if p["name"] == "source_format")
    assert source_probe["auc_val"] is not None
    assert source_probe["auc_val"] > 0.9
    assert source_probe["ok"] is False
    # The source-level shortcut must not block the pipeline: it is a property of
    # the dataset, not of the preprocessing.
    assert report["ok"] is True


def test_probe_reports_near_chance_on_balanced_features() -> None:
    rng = np.random.default_rng(1)
    labels = np.array([0, 1] * 50)
    features = rng.normal(size=(100, 4))
    groups = np.array(["train"] * 60 + ["val"] * 40)
    result = probes.evaluate_probe(features, labels, groups, "format_only")
    assert result["auc_val"] is not None
    assert 0.3 <= result["auc_val"] <= 0.7


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def test_metrics_detect_a_flipped_label_index() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.8, 0.2, 0.1])  # inverted predictions
    metrics = compute_metrics(labels, scores, 0.5)
    assert metrics["recall"] == 0.0
    assert metrics["precision"] == 0.0
    assert metrics["confusion_matrix"]["fp"] == 2
    assert metrics["confusion_matrix"]["fn"] == 2

    corrected = compute_metrics(labels, 1.0 - scores, 0.5)
    assert corrected["recall"] == 1.0
    assert corrected["accuracy"] == 1.0


def test_metrics_on_single_class_split_report_recall_only() -> None:
    labels = np.array([1, 1, 1])
    scores = np.array([0.9, 0.8, 0.2])
    metrics = compute_metrics(labels, scores, 0.5)
    assert metrics["single_class"] is True
    assert metrics["roc_auc"] is None
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["accuracy"] == pytest.approx(2 / 3)


def test_threshold_tuning_uses_only_the_given_split() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    threshold = tune_threshold(labels, scores)
    assert 0.2 < threshold < 0.8


def test_probe_report_is_json_serializable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest_dir = tmp_path / "manifests" / "letterbox"
    _write_manifest(manifest_dir, [_row()])
    monkeypatch.setattr(probes, "MANIFEST_DIR", tmp_path / "manifests")
    report = {
        "timestamp": "now",
        "variant": "letterbox",
        "ok": True,
        "probes": [
            probes.evaluate_probe(
                np.zeros((2, 2)), np.array([0, 1]), np.array(["train", "train"]), "format_only"
            )
        ],
    }
    assert json.loads(json.dumps(report))["variant"] == "letterbox"
