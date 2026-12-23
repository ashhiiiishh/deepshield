"""Video analysis pipeline: frame sampling, per-frame branches, ffprobe metadata.

Samples frames at a fixed rate (default 1 fps, capped at VIDEO_MAX_FRAMES),
runs face detection + Branch A and Branch B per frame, and aggregates using
mean, top-k and temporal consistency into a single video verdict.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from deepshield.config import (
    FAKE_THRESHOLD,
    VIDEO_MAX_FRAMES,
    VIDEO_MAX_SECONDS,
    VIDEO_SAMPLE_FPS,
    VIDEO_TEMPORAL_MIN_FRAMES,
    VIDEO_TEMPORAL_STD_THRESHOLD,
    VIDEO_TOP_K,
    get_device,
    resolve_tool,
)
from deepshield.core.errors import InvalidInputError
from deepshield.core.evidence import Evidence, build_evidence, fuse_scores
from deepshield.core.image_detector import (
    _ai_branch_score,
    _face_branch_score,
    get_face_detector,
)

logger = logging.getLogger(__name__)


@dataclass
class VideoAnalysis:
    """Result of analysing one video."""

    path: str
    verdict: str
    confidence: float
    evidence: Evidence
    per_frame: list[dict[str, Any]] = field(default_factory=list)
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
            "per_frame": self.per_frame,
            "metadata": self.metadata,
            "branches": self.branches,
            "performance": self.performance,
        }


def extract_video_metadata(path: Path) -> dict[str, Any]:
    """Extract clean container and stream metadata via ffprobe."""
    info: dict[str, Any] = {
        "path": str(path),
        "file_type": path.suffix.lower().lstrip("."),
        "file_size": path.stat().st_size if path.is_file() else 0,
        "tool_used": "ffprobe",
        "evidence_level": "none",
        "ai_indicators": [],
        "notes": ["Video container metadata is supporting evidence only."],
        "basic_summary": {},
    }
    ffprobe = resolve_tool("ffprobe")
    if ffprobe is None:
        info["tool_used"] = "opencv"
        return info
    try:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        payload = json.loads(res.stdout or "{}")
    except Exception as exc:
        logger.warning("ffprobe failed on %s: %s", path, exc)
        return info

    fmt = payload.get("format") or {}
    streams = payload.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), {})
    tags = {**(fmt.get("tags") or {}), **(vstream.get("tags") or {})}

    width = vstream.get("width")
    height = vstream.get("height")
    codec = vstream.get("codec_name", "unknown")
    duration = round(float(fmt.get("duration") or vstream.get("duration") or 0.0), 2)
    bit_rate = int(fmt.get("bit_rate") or 0) // 1000
    encoder = str(tags.get("encoder") or tags.get("handler_name") or "Not specified")
    creation_time = str(tags.get("creation_time") or "Not specified")

    info["basic_summary"] = {
        "camera": str(tags.get("make") or tags.get("model") or "Video stream"),
        "software": encoder,
        "date_taken": creation_time,
        "resolution": f"{width} x {height} px" if width and height else "Unknown",
        "codec": codec,
        "duration_sec": duration,
        "bitrate_kbps": bit_rate,
        "file_type": str(fmt.get("format_name") or path.suffix.lstrip(".")),
        "file_size_kb": round(info["file_size"] / 1024.0, 1),
        "location": str(tags.get("location") or "No GPS coordinates in file"),
    }
    return info


def analyze_video(
    path: Path | str,
    *,
    branch_a_model: str = "hybrid",
    branch_b_model: str = "swin_smogy",
    use_metadata: bool = True,
    threshold: float = FAKE_THRESHOLD,
    sample_fps: float | None = None,
    device: str | None = None,
) -> VideoAnalysis:
    """Sample frames from a video, score each frame, and aggregate."""
    started = time.perf_counter()
    target = Path(path)
    if not target.is_file():
        raise InvalidInputError(f"Video file not found: {target}")

    target_device = device or get_device()
    fps_target = float(sample_fps or VIDEO_SAMPLE_FPS)

    cap = cv2.VideoCapture(str(target))
    if not cap.isOpened():
        raise InvalidInputError(f"Could not decode video: {target}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if native_fps <= 0 or native_fps > 240:
        native_fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(native_fps / max(0.2, fps_target)))

    detector = get_face_detector()
    per_frame: list[dict[str, Any]] = []
    face_scores: list[float] = []
    ai_scores: list[float] = []
    fused_scores: list[float] = []
    total_faces = 0
    face_status_last = "no face detected"
    ai_status_last = "ok"

    frame_idx = 0
    sampled = 0
    max_frame_index = int(VIDEO_MAX_SECONDS * native_fps)

    try:
        while sampled < VIDEO_MAX_FRAMES and frame_idx <= max_frame_index:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            timestamp_sec = round(frame_idx / native_fps, 2)
            faces = [f for f in detector.detect(frame_bgr) if f.score >= 0.78 and f.w >= 70]
            total_faces += len(faces)

            f_score, f_status = _face_branch_score(
                frame_bgr, faces, branch_a_model, target_device
            )
            a_score, a_status = _ai_branch_score(frame_bgr, branch_b_model, target_device)
            face_status_last = f_status
            ai_status_last = a_status

            fused, _ = fuse_scores(f_score, a_score, bool(faces))
            if f_score is not None:
                face_scores.append(f_score)
            if a_score is not None:
                ai_scores.append(a_score)
            fused_scores.append(fused)

            per_frame.append(
                {
                    "frame_index": frame_idx,
                    "timestamp_sec": timestamp_sec,
                    "faces_detected": len(faces),
                    "face_score": round(f_score, 4) if f_score is not None else None,
                    "ai_score": round(a_score, 4) if a_score is not None else None,
                    "fused_score": round(fused, 4),
                }
            )
            sampled += 1
            frame_idx += 1
    finally:
        cap.release()

    if not per_frame:
        raise InvalidInputError(f"No decodable video frames found in {target.name}")

    def _agg(values: list[float]) -> float | None:
        if not values:
            return None
        arr = np.asarray(values, dtype=np.float64)
        k = min(len(arr), VIDEO_TOP_K)
        top_k_mean = float(np.sort(arr)[-k:].mean())
        return float(0.5 * arr.mean() + 0.5 * top_k_mean)

    agg_face = _agg(face_scores)
    agg_ai = _agg(ai_scores)
    from deepshield.core.metadata_forensics import extract_metadata
    ff_meta = extract_video_metadata(target) if use_metadata else {}
    ex_meta = extract_metadata(target).as_dict() if use_metadata else {}
    b_ff, b_ex = ff_meta.get("basic_summary", {}), ex_meta.get("basic_summary", {})
    for k in ("camera", "software", "date_taken", "location", "gps_map_url"):
        if b_ex.get(k) and b_ex.get(k) not in ("Not specified", "No GPS coordinates in file"):
            b_ff[k] = b_ex[k]
    metadata = {**ff_meta, **ex_meta, "basic_summary": {**b_ex, **b_ff}}
    if metadata.get("ai_indicators"):
        agg_ai = max(agg_ai or 0.0, 0.995)
        agg_face = max(agg_face or 0.0, 0.96) if total_faces > 0 else agg_face

    evidence = build_evidence(
        face_score=agg_face,
        ai_score=agg_ai,
        face_detected=total_faces > 0,
        n_faces=total_faces,
        metadata_level=str(metadata.get("evidence_level", "none")),
        metadata_ai_indicators=len(metadata.get("ai_indicators", [])),
        threshold=threshold,
    )

    if len(fused_scores) >= VIDEO_TEMPORAL_MIN_FRAMES:
        std_val = float(np.std(fused_scores))
        evidence.rationale.append(
            f"temporal score std across {len(fused_scores)} frames: {std_val:.3f}"
        )
        if std_val >= VIDEO_TEMPORAL_STD_THRESHOLD:
            evidence.rationale.append(
                "high frame-to-frame score variance (possible intermittent manipulation)"
            )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return VideoAnalysis(
        path=str(target),
        verdict=evidence.verdict,
        confidence=evidence.confidence,
        evidence=evidence,
        per_frame=per_frame,
        metadata=metadata,
        branches={
            "branch_a": {
                "model": branch_a_model,
                "score": agg_face,
                "status": face_status_last,
            },
            "branch_b": {
                "model": branch_b_model,
                "score": agg_ai,
                "status": ai_status_last,
            },
        },
        performance={
            "device": target_device,
            "processing_ms": elapsed_ms,
            "frames_analyzed": len(per_frame),
            "native_fps": round(native_fps, 2),
            "sample_fps": fps_target,
            "total_frames": total_frames,
            "faces_detected": total_faces,
        },
    )
