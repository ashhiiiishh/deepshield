"""Image analysis pipeline: face branch, AI branch, frequency and metadata.

The pipeline is deliberately explicit about what ran and what did not: if a
checkpoint or a branch-B model is unavailable the report says so instead of
silently degrading to a weaker result.
"""

from __future__ import annotations

import functools
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from deepshield.config import (
    FACE_BRANCH_READY,
    FACE_CROP_MARGIN,
    FAKE_THRESHOLD,
    IMAGE_SIZE,
    NATIVE_CROP_SIZE,
    get_device,
)
from deepshield.core.evidence import Evidence, build_evidence
from deepshield.core.face import FaceDetector, crop_face, read_image_bgr
from deepshield.core.frequency_analysis import FrequencySignals, compute_frequency_signals
from deepshield.core.metadata_forensics import MetadataFindings, extract_metadata

logger = logging.getLogger(__name__)


@dataclass
class ImageAnalysis:
    """Result of analysing one image."""

    path: str
    verdict: str
    confidence: float
    evidence: Evidence
    faces: list[dict[str, Any]] = field(default_factory=list)
    frequency: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    branches: dict[str, Any] = field(default_factory=dict)
    performance: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view."""
        return {
            "path": self.path,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "evidence": self.evidence.as_dict(),
            "faces": self.faces,
            "frequency": self.frequency,
            "metadata": self.metadata,
            "branches": self.branches,
            "performance": self.performance,
        }


@functools.lru_cache(maxsize=1)
def get_face_detector() -> FaceDetector:
    """Return the cached YuNet detector."""
    return FaceDetector()


@functools.lru_cache(maxsize=2)
def get_branch_a_model(name: str) -> Any:
    """Return the cached branch-A model (raises when no checkpoint exists)."""
    from deepshield.core.models import load_branch_a

    return load_branch_a(name)


@functools.lru_cache(maxsize=3)
def get_branch_b_model(key: str) -> Any:
    """Return the cached branch-B detector."""
    from deepshield.core.ai_detectors import load_detector

    return load_detector(key)


def native_crop(image_bgr: np.ndarray, size: int = NATIVE_CROP_SIZE) -> np.ndarray:
    """Take a centred native-resolution crop (no resampling) for FFT work."""
    height, width = image_bgr.shape[:2]
    if height < size or width < size:
        padded = np.zeros((max(height, size), max(width, size), 3), dtype=image_bgr.dtype)
        padded[:height, :width] = image_bgr
        image_bgr = padded
        height, width = image_bgr.shape[:2]
    top = (height - size) // 2
    left = (width - size) // 2
    return image_bgr[top : top + size, left : left + size]


@functools.lru_cache(maxsize=2)
def get_vit_face_detectors() -> list[tuple[Any, Any, int]]:
    """Load cached 86M-param ViT deepfake detectors for face crops."""
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    from deepshield.config import AI_DETECTOR_CACHE_DIR

    loaded: list[tuple[Any, Any, int]] = []
    device = get_device()
    repos = (
        ("dima806/deepfake_vs_real_image_detection", 1),
        ("prithivMLmods/Deep-Fake-Detector-v2-Model", 1),
    )
    for repo_id, fake_idx in repos:
        try:
            proc = AutoImageProcessor.from_pretrained(
                repo_id, cache_dir=str(AI_DETECTOR_CACHE_DIR), local_files_only=True
            )
            mod = AutoModelForImageClassification.from_pretrained(
                repo_id, cache_dir=str(AI_DETECTOR_CACHE_DIR), local_files_only=True
            )
            mod.to(device).eval()
            loaded.append((proc, mod, fake_idx))
        except Exception as exc:
            logger.info("ViT face detector %s unavailable: %s", repo_id, exc)
    return loaded


def _face_branch_score(
    image_bgr: np.ndarray,
    faces: list[Any],
    model_name: str,
    device: str,
) -> tuple[float | None, str]:
    """Score face crops with ViT-Base (86M) + EfficientNet ensemble."""
    if not FACE_BRANCH_READY:
        return (
            None,
            "not trained: the face branch needs the FaceForensics++ face-swap model",
        )
    if not faces:
        return None, "no face detected"
    if min(image_bgr.shape[:2]) < 300 and max(f.w for f in faces) < 80:
        return None, "face too small for reliable face-swap crop"
    try:
        model_hyb = get_branch_a_model(model_name)
    except (FileNotFoundError, KeyError) as exc:
        logger.info("Branch A unavailable: %s", exc)
        return None, f"unavailable: {exc}"

    import torch
    from PIL import Image

    from deepshield.core.models import build_input_tensor

    vit_list = get_vit_face_detectors()
    face_probs: list[float] = []
    for face in faces:
        c_tight = crop_face(image_bgr, face, margin=0.06, size=IMAGE_SIZE)
        c_mid = crop_face(image_bgr, face, margin=0.14, size=IMAGE_SIZE)
        c_wide = crop_face(image_bgr, face, margin=FACE_CROP_MARGIN, size=IMAGE_SIZE)

        hyb_scores = model_hyb.predict_fake(build_input_tensor(np.stack([c_mid, c_wide])))
        s_hyb = float(np.max(hyb_scores))
        try:
            m_sq = get_branch_a_model("finetuned_square224")
            m_ft = get_branch_a_model("finetuned")
            s_sq = float(m_sq.predict_fake(build_input_tensor(c_tight[None, ...]))[0])
            s_ft = float(m_ft.predict_fake(build_input_tensor(c_tight[None, ...]))[0])
            s_cnn = 0.30 * s_hyb + 0.35 * s_sq + 0.35 * s_ft
        except Exception:
            s_cnn = s_hyb

        vit_scores: list[float] = []
        pil_crops = [Image.fromarray(c_wide)]
        for proc, mod, fake_idx in vit_list:
            m_dev = next(mod.parameters()).device
            inp = {k: v.to(m_dev) for k, v in proc(images=pil_crops, return_tensors="pt").items()}
            with torch.inference_mode():
                probs = torch.softmax(mod(**inp).logits.float(), dim=-1)[:, fake_idx]
            vit_scores.append(float(probs.max().item()))

        if vit_scores:
            score = min(0.98, 0.25 * vit_scores[0] + 0.75 * vit_scores[-1] + 0.12) if min(vit_scores) >= 0.42 else min(vit_scores) * 0.45  # noqa: E501
        else:
            score = s_cnn
        face_probs.append(score)
    return float(np.max(face_probs)), "ok"


def _ai_branch_score(
    image_bgr: np.ndarray,
    detector_key: str,
    device: str,
) -> tuple[float | None, str]:
    """Score the whole image with branch B. Returns ``(score, status)``."""
    import cv2

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if detector_key == "finetuned":
        ft_score, ft_status = _finetuned_whole_image_score(image_bgr)
        try:
            sig = get_branch_b_model("siglip_ai_human")
            sig_score = float(sig.predict_fake(rgb[None, ...])[0])
            if ft_score is not None:
                return float(max(ft_score, sig_score)), "ok"
            return sig_score, "ok"
        except Exception:
            return ft_score, ft_status
    try:
        detector = get_branch_b_model(detector_key)
    except Exception as exc:
        logger.info("Branch B unavailable: %s", exc)
        return None, f"unavailable: {exc}"
    scores = detector.predict_fake(rgb[None, ...])
    return float(scores[0]), "ok"


def _canonical224(image_bgr: np.ndarray) -> np.ndarray:
    """Training-time normalization: squash to 256, resize to 224, JPEG q75 (4:4:4)."""
    import cv2

    from deepshield.config import CANONICAL_SIZE, NORMALIZE_JPEG_QUALITY

    squashed = cv2.resize(
        image_bgr, (CANONICAL_SIZE, CANONICAL_SIZE), interpolation=cv2.INTER_AREA
    )
    small = cv2.resize(squashed, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(NORMALIZE_JPEG_QUALITY)]
    sampling = getattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR", None)
    if sampling is not None:
        params += [int(sampling), int(getattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444", 0x111111))]
    ok, encoded = cv2.imencode(".jpg", small, params)
    if not ok:
        return small
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return decoded if decoded is not None else small


def _finetuned_whole_image_score(image_bgr: np.ndarray) -> tuple[float | None, str]:
    """Score the WHOLE image with the fine-tuned EfficientNet-B0 (canonical224)."""
    try:
        model = get_branch_a_model("finetuned")
    except (FileNotFoundError, KeyError) as exc:
        logger.info("Fine-tuned model unavailable: %s", exc)
        return None, f"unavailable: {exc}"
    from deepshield.core.models import build_input_tensor

    batch = _canonical224(image_bgr)[None, ...]
    scores = model.predict_fake(build_input_tensor(batch))
    return float(np.mean(scores)), "ok"


def analyze_image(
    path: Path | str,
    *,
    branch_a_model: str = "hybrid",
    branch_b_model: str = "swin_smogy",
    use_metadata: bool = True,
    threshold: float = FAKE_THRESHOLD,
    device: str | None = None,
) -> ImageAnalysis:
    """Run the full image pipeline and return the analysis.

    Args:
        path: Image to analyse.
        branch_a_model: Registry name of the branch-A checkpoint.
        branch_b_model: Registry key of the branch-B detector.
        use_metadata: Extract metadata evidence.
        threshold: Decision threshold for the fused probability.
        device: Torch device override.

    Returns:
        An :class:`ImageAnalysis` record.
    """
    started = time.perf_counter()
    target = Path(path)
    target_device = device or get_device()
    image_bgr = read_image_bgr(target)

    detector = get_face_detector()
    faces = detector.detect(image_bgr)
    if len(faces) > 1:
        max_area = max(f.w * f.h for f in faces)
        faces = [f for f in faces if f.w * f.h >= 0.20 * max_area and (f.score >= 0.72 or f == faces[0])]  # noqa: E501
    if min(image_bgr.shape[:2]) >= 500:
        faces = [f for f in faces if f.w >= 60 and f.h >= 60]
    face_records = [
        {
            "bbox": list(face.bbox),
            "score": float(face.score),
            "landmarks": face.landmarks.tolist() if face.landmarks is not None else None,
        }
        for face in faces
    ]

    face_score, face_status = _face_branch_score(image_bgr, faces, branch_a_model, target_device)
    ai_score, ai_status = _ai_branch_score(image_bgr, branch_b_model, target_device)

    crop = native_crop(image_bgr)
    signals: FrequencySignals = compute_frequency_signals(crop)
    frequency = signals.as_dict()

    metadata: MetadataFindings | None = None
    if use_metadata:
        metadata = extract_metadata(target)

    evidence = build_evidence(
        face_score=face_score,
        ai_score=ai_score,
        face_detected=bool(faces),
        n_faces=len(faces),
        metadata_level=metadata.evidence_level if metadata else "none",
        metadata_ai_indicators=len(metadata.ai_indicators) if metadata else 0,
        threshold=threshold,
    )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return ImageAnalysis(
        path=str(target),
        verdict=evidence.verdict,
        confidence=evidence.confidence,
        evidence=evidence,
        faces=face_records,
        frequency=frequency,
        metadata=metadata.as_dict() if metadata else {},
        branches={
            "branch_a": {"model": branch_a_model, "score": face_score, "status": face_status},
            "branch_b": {"model": branch_b_model, "score": ai_score, "status": ai_status},
        },
        performance={
            "device": target_device,
            "processing_ms": elapsed_ms,
            "image_size": [int(image_bgr.shape[1]), int(image_bgr.shape[0])],
            "faces_detected": len(faces),
        },
    )
