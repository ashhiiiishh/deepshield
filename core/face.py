"""Face detection (OpenCV YuNet) and face-crop utilities.

YuNet is a hard requirement: the model file is downloaded from the official
OpenCV Zoo URL and verified against a pinned SHA256.  There is deliberately
no silent Haar fallback -- a missing or corrupted model raises a typed error.

The module is importable without Streamlit.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from deepshield.config import (
    FACE_CROP_MARGIN,
    IMAGE_SIZE,
    YUNET_MIN_FACE_PX,
    YUNET_NMS_THRESHOLD,
    YUNET_PATH,
    YUNET_SCORE_THRESHOLD,
    YUNET_SHA256,
    YUNET_TOP_K,
    YUNET_URL,
)
from deepshield.core.errors import ModelIntegrityError, ModelNotAvailableError

logger = logging.getLogger(__name__)

# Optional HEIC support; Pillow alone cannot decode HEIC.
try:  # pragma: no cover - depends on optional wheel
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover
    pass


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Return the hex SHA256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_yunet_model(
    path: Path | str | None = None,
    *,
    download: bool = True,
    force: bool = False,
) -> Path:
    """Return a verified YuNet model path.

    Args:
        path: Destination path; defaults to ``config.YUNET_PATH``.
        download: Download from ``config.YUNET_URL`` when missing.
        force: Re-download even when a valid file exists.

    Raises:
        ModelIntegrityError: Existing file hash does not match the pin.
        ModelNotAvailableError: File missing and download disabled/failed.
    """
    target = Path(path) if path else YUNET_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not force:
        actual = sha256_file(target)
        if actual != YUNET_SHA256:
            raise ModelIntegrityError(
                f"YuNet hash mismatch at {target}: expected {YUNET_SHA256}, got {actual}. "
                "Delete the file or run `python -m deepshield.scripts.fetch_models --force`."
            )
        return target

    if not download:
        raise ModelNotAvailableError(
            f"YuNet model missing at {target}. Run `make fetch-models`."
        )

    logger.info("Downloading YuNet model from %s", YUNET_URL)
    temp_fd, temp_name = tempfile.mkstemp(prefix="yunet-", suffix=".onnx", dir=target.parent)
    os.close(temp_fd)
    temp_path = Path(temp_name)
    try:
        request = urllib.request.Request(YUNET_URL, headers={"User-Agent": "DeepShield/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response, temp_path.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        actual = sha256_file(temp_path)
        if actual != YUNET_SHA256:
            raise ModelIntegrityError(
                f"Downloaded YuNet hash mismatch: expected {YUNET_SHA256}, got {actual}. "
                "Refusing to install an unverified model."
            )
        temp_path.replace(target)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ModelNotAvailableError(
            f"Could not download YuNet from {YUNET_URL}: {exc}. "
            f"Place a verified copy at {target} manually."
        ) from exc
    finally:
        temp_path.unlink(missing_ok=True)

    logger.info("YuNet verified at %s", target)
    return target


@dataclass(frozen=True)
class Face:
    """One detected face in image pixel coordinates."""

    x: int
    y: int
    w: int
    h: int
    score: float
    landmarks: np.ndarray | None = None

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


class FaceDetector:
    """Thin wrapper around ``cv2.FaceDetectorYN``.

    The detector resizes its input size per image, so it works for arbitrary
    resolutions.  No Haar cascade is used anywhere.
    """

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        score_threshold: float = YUNET_SCORE_THRESHOLD,
        nms_threshold: float = YUNET_NMS_THRESHOLD,
        top_k: int = YUNET_TOP_K,
        min_face_px: int = YUNET_MIN_FACE_PX,
        download: bool = True,
    ) -> None:
        self.model_path = ensure_yunet_model(model_path, download=download)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self.min_face_px = int(min_face_px)
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),
            self.score_threshold,
            self.nms_threshold,
            self.top_k,
        )
        logger.info("YuNet loaded from %s", self.model_path)

    def detect(self, image_bgr: np.ndarray) -> list[Face]:
        """Detect faces in a BGR uint8 image.

        Args:
            image_bgr: HxWx3 BGR image.

        Returns:
            Faces sorted by descending confidence.
        """
        prepared = _as_bgr_uint8(image_bgr)
        height, width = prepared.shape[:2]
        if height < self.min_face_px or width < self.min_face_px:
            return []
        self._detector.setInputSize((int(width), int(height)))
        _, raw = self._detector.detect(prepared)
        if raw is None or len(raw) == 0:
            return []

        faces: list[Face] = []
        for row in raw:
            x, y, w, h = (round(float(v)) for v in row[:4])
            score = float(row[-1])
            if w < self.min_face_px or h < self.min_face_px:
                continue
            x = max(0, x)
            y = max(0, y)
            w = min(w, width - x)
            h = min(h, height - y)
            if w <= 0 or h <= 0:
                continue
            landmarks = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
            faces.append(Face(x=x, y=y, w=w, h=h, score=score, landmarks=landmarks))
        faces.sort(key=lambda face: face.score, reverse=True)
        return faces


def _as_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize grayscale/BGRA/float input to contiguous BGR uint8."""
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("image must be a numpy array")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def crop_face(
    image_bgr: np.ndarray,
    face: Face,
    *,
    margin: float = FACE_CROP_MARGIN,
    size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Crop one face with a relative margin and return an RGB square.

    Args:
        image_bgr: Full BGR image.
        face: Detection result.
        margin: Fraction of face width/height added on each side.
        size: Output square edge length in pixels.
    """
    prepared = _as_bgr_uint8(image_bgr)
    height, width = prepared.shape[:2]
    pad_x = round(face.w * margin)
    pad_y = round(face.h * margin)
    x1 = max(0, face.x - pad_x)
    y1 = max(0, face.y - pad_y)
    x2 = min(width, face.x + face.w + pad_x)
    y2 = min(height, face.y + face.h + pad_y)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Face crop is empty after clamping to image bounds.")

    crop = prepared[y1:y2, x1:x2]
    interpolation = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (size, size), interpolation=interpolation)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def detect_and_crop(
    image_bgr: np.ndarray,
    detector: FaceDetector | None = None,
    *,
    margin: float = FACE_CROP_MARGIN,
    size: int = IMAGE_SIZE,
) -> list[tuple[Face, np.ndarray]]:
    """Detect faces and return ``(face, RGB crop)`` pairs."""
    active = detector or FaceDetector()
    return [
        (face, crop_face(image_bgr, face, margin=margin, size=size))
        for face in active.detect(image_bgr)
    ]


def read_image_bgr(path: Path | str) -> np.ndarray:
    """Read an image with EXIF orientation applied and robust color modes.

    Supports JPEG/PNG/WebP/BMP/TIFF and HEIC when ``pillow-heif`` is present.
    CMYK is converted to RGB, alpha is composited on white, grayscale is
    expanded to three channels.  Returns a BGR uint8 array.
    """
    source = Path(path)
    try:
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image)
            if image.mode in {"RGBA", "LA"}:
                background = Image.new("RGBA", image.size, (255, 255, 255, 255))
                image = Image.alpha_composite(background, image.convert("RGBA"))
            image = image.convert("RGB")
            array = np.asarray(image)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not decode image {source}: {exc}") from exc
    return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)


def draw_faces(image_bgr: np.ndarray, faces: list[Face]) -> np.ndarray:
    """Return a copy with face boxes and scores drawn (debug/UI helper)."""
    canvas = image_bgr.copy()
    for face in faces:
        color = (0, 200, 0)
        cv2.rectangle(canvas, (face.x, face.y), (face.x + face.w, face.y + face.h), color, 2)
        label = f"{face.score:.2f}"
        cv2.putText(
            canvas,
            label,
            (face.x, max(12, face.y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas
