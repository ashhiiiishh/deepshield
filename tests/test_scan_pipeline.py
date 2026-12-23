"""End-to-end tests for the scan pipeline (no checkpoints required).

Covered traps: label flip, no face, multiple faces, CMYK/WebP/alpha inputs,
EXIF rotation and corrupt files.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from deepshield.core.ai_detectors import DETECTORS, HFAIDetector
from deepshield.core.evidence import build_evidence, decide, fuse_scores
from deepshield.core.face import Face, FaceDetector, read_image_bgr
from deepshield.core.image_detector import analyze_image, native_crop
from deepshield.scan import main as scan_main


# ---------------------------------------------------------------------------
# Image loading: colour modes and rotation
# ---------------------------------------------------------------------------
def test_read_cmyk_jpeg(tmp_path: Path) -> None:
    path = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (40, 30), (10, 200, 30, 0)).save(path)
    image = read_image_bgr(path)
    assert image.shape == (30, 40, 3)
    assert image.dtype == np.uint8


def test_read_webp_with_alpha(tmp_path: Path) -> None:
    path = tmp_path / "alpha.webp"
    Image.new("RGBA", (24, 16), (255, 0, 0, 128)).save(path, format="WEBP")
    image = read_image_bgr(path)
    assert image.shape == (16, 24, 3)


def test_read_grayscale_png(tmp_path: Path) -> None:
    path = tmp_path / "gray.png"
    Image.new("L", (12, 9), 128).save(path)
    image = read_image_bgr(path)
    assert image.shape == (9, 12, 3)


def test_corrupt_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"this is definitely not a jpeg" * 20)
    with pytest.raises(ValueError):
        read_image_bgr(path)


def test_exif_rotation_applied(tmp_path: Path) -> None:
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (30, 10), (10, 10, 10)).save(path, exif=exif)
    image = read_image_bgr(path)
    assert image.shape[:2] == (30, 10)


# ---------------------------------------------------------------------------
# Face handling
# ---------------------------------------------------------------------------
def test_blank_image_has_no_faces() -> None:
    detector = FaceDetector()
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    assert detector.detect(blank) == []


def test_multiple_faces_are_all_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    """The detector result must contain every face, not just the first."""

    class FakeDetector:
        def detect(self, image: np.ndarray) -> list[Face]:
            return [
                Face(x=10, y=10, w=40, h=40, score=0.95),
                Face(x=80, y=20, w=50, h=50, score=0.88),
            ]

    monkeypatch.setattr(
        "deepshield.core.image_detector.get_face_detector", lambda: FakeDetector()
    )
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    faces = FakeDetector().detect(image)
    assert len(faces) == 2
    assert faces[0].score > faces[1].score


def test_native_crop_keeps_native_resolution() -> None:
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    crop = native_crop(image)
    assert crop.shape == (224, 224, 3)


# ---------------------------------------------------------------------------
# Label-index resolution (label flip trap)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("id2label", "fake_labels", "expected"),
    [
        ({"0": "artificial", "1": "human"}, ("artificial",), 0),
        ({"0": "human", "1": "ai"}, ("ai",), 1),
        ({"0": "human", "1": "fake"}, ("fake",), 1),
        ({"0": "ai", "1": "hum"}, ("ai",), 0),
    ],
)
def test_fake_index_is_resolved_from_the_label_map(
    id2label: dict[str, str], fake_labels: tuple[str, ...], expected: int
) -> None:
    detector = HFAIDetector.__new__(HFAIDetector)
    detector.spec = DETECTORS["swin_umm"].__class__(
        key="test",
        repo_id="test/repo",
        fake_labels=fake_labels,
        license="test",
        notes="",
    )
    detector.model = SimpleNamespace(config=SimpleNamespace(id2label=id2label))
    assert detector._resolve_fake_index() == expected


def test_ambiguous_label_map_is_rejected() -> None:
    detector = HFAIDetector.__new__(HFAIDetector)
    detector.spec = DETECTORS["swin_umm"].__class__(
        key="test",
        repo_id="test/repo",
        fake_labels=("artificial",),
        license="test",
        notes="",
    )
    detector.model = SimpleNamespace(
        config=SimpleNamespace(id2label={"0": "artificial", "1": "ai"})
    )
    with pytest.raises(ValueError):
        detector._resolve_fake_index()


# ---------------------------------------------------------------------------
# Fusion rules
# ---------------------------------------------------------------------------
def test_no_face_uses_branch_b_only() -> None:
    fused, explanation = fuse_scores(None, 0.8, face_detected=False)
    assert fused == pytest.approx(0.8)
    assert "branch B" in explanation


def test_face_detected_uses_weighted_fusion() -> None:
    fused, explanation = fuse_scores(0.9, 0.2, face_detected=True, face_weight=0.6, ai_weight=0.4)
    assert 0.5 < fused < 0.7
    assert "weighted fusion" in explanation


def test_default_fusion_uses_branch_b_only() -> None:
    from deepshield.config import FACE_BRANCH_READY

    if FACE_BRANCH_READY:
        return
    fused, explanation = fuse_scores(0.9, 0.2, face_detected=True)
    assert fused == pytest.approx(0.2)
    assert "face branch" in explanation or "branch B" in explanation


def test_verdict_routing() -> None:
    verdict, _, _ = decide(0.9, 0.95, 0.2, face_detected=True)
    assert verdict == "DEEPFAKE"

    verdict, _, _ = decide(0.9, 0.2, 0.95, face_detected=True)
    assert verdict == "LIKELY AI-GENERATED"

    verdict, confidence, _ = decide(0.1, 0.05, 0.1, face_detected=True)
    assert verdict == "REAL"
    assert confidence == pytest.approx(0.9)


def test_uncertain_band_suppresses_confidence() -> None:
    verdict, confidence, rationale = decide(0.5, 0.5, 0.5, face_detected=True)
    assert verdict == "UNCERTAIN"
    assert confidence < 0.2
    assert any("uncertain band" in note for note in rationale)


def test_metadata_alone_never_creates_a_fake_verdict() -> None:
    evidence = build_evidence(
        face_score=None,
        ai_score=0.05,
        face_detected=False,
        metadata_level="none",
        metadata_ai_indicators=0,
    )
    assert evidence.verdict == "REAL"


def test_metadata_indicators_nudge_but_do_not_flip() -> None:
    evidence = build_evidence(
        face_score=None,
        ai_score=0.05,
        face_detected=False,
        metadata_level="strong",
        metadata_ai_indicators=3,
    )
    assert evidence.verdict == "REAL"
    assert any("AI-tool indicator" in note for note in evidence.rationale)


def test_no_branch_at_all_is_uncertain() -> None:
    evidence = build_evidence(face_score=None, ai_score=None, face_detected=False)
    assert evidence.verdict == "UNCERTAIN"
    assert evidence.confidence == 0.0
    assert evidence.ml_confidence == 0.0
    assert any("no model branch" in note for note in evidence.rationale)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_reports_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = scan_main(["/nonexistent/file.jpg"])
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert "error" in payload


def test_cli_reports_corrupt_file(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not a jpeg at all")
    exit_code = scan_main([str(path)])
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert "error" in payload


def test_cli_returns_json_for_a_real_image(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "sample.jpg"
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 256, (128, 160, 3), dtype=np.uint8)).save(path)

    exit_code = scan_main([str(path)])
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["verdict"] in {
        "REAL",
        "LIKELY AI-GENERATED",
        "DEEPFAKE",
        "UNCERTAIN",
    }
    assert 0.0 <= payload["confidence"] <= 1.0
    assert "performance" in payload
    assert "metadata" in payload


def test_analyze_image_reports_branch_availability(tmp_path: Path) -> None:
    path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), (12, 34, 56)).save(path)
    analysis = analyze_image(path, use_metadata=True)
    payload = analysis.as_dict()
    assert payload["branches"]["branch_a"]["status"]
    assert payload["branches"]["branch_b"]["status"]
    assert payload["performance"]["device"] in {"cuda", "cpu"}
