"""Tests for the metadata forensics, frequency signals and the scan CLI JSON."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from deepshield.core.frequency_analysis import compute_frequency_signals
from deepshield.core.metadata_forensics import extract_metadata
from deepshield.scan import main as scan_main


def _write_jpeg(path: Path, exif: Image.Exif | None = None) -> Path:
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    if exif is None:
        image.save(path)
    else:
        image.save(path, exif=exif)
    return path


def test_software_tag_is_reported_as_an_ai_indicator(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[271] = "Stable Diffusion 1.5"  # Software
    path = _write_jpeg(tmp_path / "sd.jpg", exif)
    findings = extract_metadata(path)
    assert findings.ai_indicators, "a Stable Diffusion software tag must be reported"
    assert findings.evidence_level in {"moderate", "strong"}
    assert any("stable diffusion" in note.lower() for note in findings.ai_indicators)


def test_camera_metadata_is_a_weak_real_hint(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[271] = "Canon EOS 5D"  # Software / camera software
    path = _write_jpeg(tmp_path / "camera.jpg", exif)
    findings = extract_metadata(path)
    assert findings.evidence_level in {"none", "weak"}
    assert not findings.ai_indicators


def test_missing_exif_is_neutral_not_evidence_of_tampering(tmp_path: Path) -> None:
    path = _write_jpeg(tmp_path / "plain.jpg")
    findings = extract_metadata(path)
    assert findings.missing_exif is True
    assert findings.evidence_level == "none"
    assert not findings.ai_indicators
    assert any("not treated as evidence" in note for note in findings.notes)


def test_png_text_chunk_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "sd.png"
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "a photo of a cat, Steps: 20, Sampler: DPM++ 2M")
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(path, pnginfo=info)
    findings = extract_metadata(path)
    assert findings.png_text, "PNG text chunks must be extracted"
    assert any("parameters" in note for note in findings.ai_indicators)


def test_no_c2pa_manifest_is_reported_as_absent(tmp_path: Path) -> None:
    path = _write_jpeg(tmp_path / "noc2pa.jpg")
    findings = extract_metadata(path)
    assert findings.c2pa_present is False
    assert findings.c2pa == {}


def test_frequency_signals_differ_for_noise_and_flat_images() -> None:
    rng = np.random.default_rng(2)
    noise = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    flat = np.full((128, 128, 3), 128, dtype=np.uint8)
    noise_signals = compute_frequency_signals(noise)
    flat_signals = compute_frequency_signals(flat)
    assert noise_signals.high_freq_ratio > flat_signals.high_freq_ratio
    assert 0.0 <= flat_signals.spectral_flatness <= 1.0


def test_scan_json_reports_the_untrained_face_branch(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "sample.png"
    rng = np.random.default_rng(3)
    Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(path)

    exit_code = scan_main([str(path)])
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["verdict"] in {"REAL", "LIKELY AI-GENERATED", "DEEPFAKE", "UNCERTAIN"}
    assert "branches" in payload and "performance" in payload
    assert "metadata" in payload and "frequency" in payload

    from deepshield.config import FACE_BRANCH_READY

    if not FACE_BRANCH_READY:
        status = payload["branches"]["branch_a"]["status"]
        assert "not trained" in status
        assert payload["branches"]["branch_a"]["score"] is None


def test_scan_json_reports_no_face_and_metadata_blocks(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "flat.png"
    Image.new("RGB", (128, 128), (10, 10, 10)).save(path)
    exit_code = scan_main([str(path)])
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["faces"] == []
    assert payload["performance"]["faces_detected"] == 0
    assert payload["frequency"]["high_freq_ratio"] >= 0.0
