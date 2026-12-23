"""Face detector, crop, and image-loading tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from deepshield.config import YUNET_PATH, YUNET_SHA256
from deepshield.core.face import (
    Face,
    FaceDetector,
    crop_face,
    draw_faces,
    read_image_bgr,
    sha256_file,
)


def _model_available() -> bool:
    return YUNET_PATH.is_file()


@pytest.mark.skipif(not _model_available(), reason="run make fetch-models first")
def test_yunet_hash_matches_pin() -> None:
    assert sha256_file(YUNET_PATH) == YUNET_SHA256


@pytest.mark.skipif(not _model_available(), reason="run make fetch-models first")
def test_blank_image_has_no_faces() -> None:
    detector = FaceDetector(download=False)
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    assert detector.detect(blank) == []


def test_crop_face_returns_square_rgb() -> None:
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    face = Face(x=30, y=20, w=40, h=50, score=0.9)
    crop = crop_face(image, face, margin=0.2, size=64)
    assert crop.shape == (64, 64, 3)
    assert crop.dtype == np.uint8


def test_crop_face_clamps_at_border() -> None:
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    face = Face(x=0, y=0, w=10, h=10, score=0.8)
    crop = crop_face(image, face, margin=0.5, size=32)
    assert crop.shape == (32, 32, 3)


def test_draw_faces_does_not_mutate_input() -> None:
    image = np.zeros((60, 60, 3), dtype=np.uint8)
    before = image.copy()
    drawn = draw_faces(image, [Face(x=10, y=10, w=20, h=20, score=0.99)])
    assert np.array_equal(image, before)
    assert drawn.shape == image.shape


def test_read_rgba_composites_on_white(tmp_path: Path) -> None:
    path = tmp_path / "alpha.png"
    Image.new("RGBA", (10, 10), (255, 0, 0, 128)).save(path)
    bgr = read_image_bgr(path)
    assert bgr.shape == (10, 10, 3)
    blue, green, red = (int(channel) for channel in bgr[0, 0])
    assert red > 200 and blue > 100 and green > 100


def test_read_exif_orientation_is_applied(tmp_path: Path) -> None:
    path = tmp_path / "rotated.jpg"
    image = Image.new("RGB", (20, 10), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 CW on display
    image.save(path, exif=exif)
    bgr = read_image_bgr(path)
    assert bgr.shape[:2] == (20, 10)


def test_grayscale_input_is_accepted() -> None:
    gray = np.zeros((40, 40), dtype=np.uint8)
    from deepshield.core.face import _as_bgr_uint8

    assert _as_bgr_uint8(gray).shape == (40, 40, 3)
