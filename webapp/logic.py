"""Streamlit-free logic for the DeepShield web UI (importable and testable).

Nothing in here imports Streamlit.  Heavy modules (image pipeline, torch) are
imported lazily inside functions so this file loads instantly.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from deepshield.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    EVAL_RESULTS_DIR,
    MAX_IMAGE_BYTES,
    MODEL_REGISTRY,
    UPLOAD_DIR,
    VERDICTS,
)
from deepshield.core import db

logger = logging.getLogger(__name__)

#: Variant whose numbers are the headline ones (no aspect-ratio shortcut).
HEADLINE_VARIANT = "canonical224"

#: Branch-B detector key -> (label shown in the UI, eval-JSON ``model`` value).
MODEL_LABELS: dict[str, tuple[str, str]] = {
    "finetuned": ("EfficientNet-B0 fine-tuned (ours, canonical224)", "finetuned"),
    "swin_smogy": ("Swin SMOGY (pretrained, Hugging Face)", "swin_smogy"),
    "swin_umm": ("Swin UMM (pretrained, Hugging Face)", "swin_umm"),
    "siglip_ai_human": ("SigLIP AI-vs-human (pretrained, Hugging Face)", "siglip_ai_human"),
}

#: Below this the UI warns that a model is near chance on the benchmark.
WEAK_MODEL_AUC = 0.65


class UploadError(ValueError):
    """The uploaded file is not acceptable (type, size, empty)."""


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
#: Shown by default (best measured). Baselines are comparison-only.
PRIMARY_MODELS = ("finetuned", "siglip_ai_human")
BASELINE_MODELS = ("swin_smogy", "swin_umm")


def available_models(include_baselines: bool = False) -> dict[str, str]:
    """Return ``{detector_key: label}`` for models that can actually run now.

    Args:
        include_baselines: Also list the weak pretrained baselines (swin_smogy,
            swin_umm), which score near chance on the benchmark.
    """
    finetuned_ready = False
    try:
        from deepshield.core import image_detector

        finetuned_ready = hasattr(image_detector, "_finetuned_whole_image_score") and bool(
            MODEL_REGISTRY["finetuned"].is_file()
        )
    except Exception as exc:  # pragma: no cover - import problems are shown in UI
        logger.warning("Could not probe the image pipeline: %s", exc)
    keys = [k for k in PRIMARY_MODELS if k != "finetuned" or finetuned_ready]
    if include_baselines:
        keys.extend(BASELINE_MODELS)
    return {key: MODEL_LABELS[key][0] for key in keys}


# ---------------------------------------------------------------------------
# Evaluation results (always read from eval/results/*.json, never hardcoded)
# ---------------------------------------------------------------------------
def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def list_eval_files(results_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return every evaluation JSON that has per-split metrics, newest first."""
    directory = results_dir or EVAL_RESULTS_DIR
    found: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        payload = _read_json(path)
        if not payload or not isinstance(payload.get("splits"), dict):
            continue
        payload["_file"] = path.name
        found.append(payload)
    found.sort(key=lambda item: str(item.get("timestamp", "")), reverse=True)
    return found


def latest_eval_for(
    detector_key: str,
    variant: str = HEADLINE_VARIANT,
    results_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Newest evaluation JSON for a detector (``model`` field) and variant."""
    wanted = MODEL_LABELS.get(detector_key, (detector_key, detector_key))[1]
    for payload in list_eval_files(results_dir):
        if payload.get("model") == wanted and payload.get("variant") == variant:
            return payload
    return None


def split_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten ``payload['splits']`` into display rows."""
    rows: list[dict[str, Any]] = []
    for name, metrics in payload.get("splits", {}).items():
        if not isinstance(metrics, dict):
            continue
        rows.append(
            {
                "split": name,
                "n": metrics.get("n_samples"),
                "accuracy": metrics.get("accuracy"),
                "roc_auc": metrics.get("roc_auc"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "fpr": metrics.get("fpr"),
                "threshold": metrics.get("threshold"),
                "single_class": metrics.get("single_class"),
            }
        )
    return rows


def generator_rows(payload: dict[str, Any], split: str) -> list[dict[str, Any]]:
    """Per-generator table for one split (flags overlapping generators)."""
    metrics = payload.get("splits", {}).get(split, {})
    rows: list[dict[str, Any]] = []
    for name, item in (metrics.get("per_generator") or {}).items():
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "generator": name,
                "n": item.get("n_samples"),
                "fake_recall": item.get("fake_recall"),
                "accuracy": item.get("accuracy"),
                "mean_fake_score": item.get("mean_fake_score"),
                "overlap": item.get("overlap_class") or "",
                "slice": item.get("slice") or "",
            }
        )
    return rows


def reliability_summary(detector_key: str) -> dict[str, Any]:
    """Measured performance for the model behind a verdict.

    Returns ``{"available": bool, "rows": [...], "warning": str | None, ...}``.
    """
    payload = latest_eval_for(detector_key)
    if payload is None:
        return {
            "available": False,
            "rows": [],
            "warning": "No measured evaluation was found for this model and the headline "
            f"variant ({HEADLINE_VARIANT}); treat its verdicts as unvalidated.",
        }
    rows = split_rows(payload)
    aucs = [row["roc_auc"] for row in rows if isinstance(row.get("roc_auc"), (int, float))]
    warning = None
    if aucs and min(aucs) < WEAK_MODEL_AUC:
        warning = (
            f"On at least one measured split this model's ROC-AUC is {min(aucs):.2f} "
            "(0.50 = coin flip). Treat its verdict as a weak signal, not a finding."
        )
    return {
        "available": True,
        "rows": rows,
        "warning": warning,
        "run_id": payload.get("run_id"),
        "tuned_on": payload.get("tuned_on"),
        "source_file": payload.get("_file"),
        "variant": payload.get("variant"),
    }


def list_robustness() -> list[dict[str, Any]]:
    """All robustness JSON payloads (structure shown as-is by the UI)."""
    out: list[dict[str, Any]] = []
    for path in sorted(EVAL_RESULTS_DIR.glob("robustness_*.json")):
        payload = _read_json(path)
        if payload is not None:
            out.append({"file": path.name, "payload": payload})
    return out


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------
def input_warnings(width: int, height: int, file_size: int, suffix: str) -> list[str]:
    """Human-readable reliability warnings derived from the input itself."""
    warnings: list[str] = []
    short_side = min(width, height)
    if short_side < 512:
        warnings.append(
            f"Small image ({width}x{height}px). Detection quality drops on low-resolution "
            "images; robustness tests show strong degradation after downscaling."
        )
    pixels = max(1, width * height)
    if suffix.lower() in {".jpg", ".jpeg"} and file_size / pixels < 0.3:
        warnings.append("Heavily compressed JPEG: compression erases generator artifacts.")
    if suffix.lower() in {".webp", ".heic", ".heif"}:
        warnings.append(
            "Re-encoded format (WebP/HEIC): artifacts and metadata may have been altered."
        )
    return warnings


def validate_upload(name: str, data: bytes) -> str:
    """Return the lowercase suffix or raise :class:`UploadError`."""
    suffix = Path(name or "").suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_IMAGE_EXTENSIONS))
        raise UploadError(f"Unsupported file type '{suffix or 'none'}'. Allowed: {allowed}.")
    if not data:
        raise UploadError("The uploaded file is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        limit_mb = MAX_IMAGE_BYTES // (1024 * 1024)
        raise UploadError(f"File too large ({len(data) / 1e6:.1f} MB). Limit is {limit_mb} MB.")
    return suffix


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------
def run_image_scan(
    *,
    user: dict[str, Any] | None,
    filename: str,
    data: bytes,
    detector_key: str,
    analyze: Callable[..., Any] | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate, scan, log and delete an uploaded image.

    The upload is written under a random name and always removed afterwards.

    Returns:
        The analysis dict plus ``scan_id`` and ``file_sha256``.
    """
    suffix = validate_upload(filename, data)
    if analyze is None:
        from deepshield.core.image_detector import analyze_image as analyze

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    target = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    sha256 = hashlib.sha256(data).hexdigest()
    started = time.perf_counter()
    try:
        target.write_bytes(data)
        analysis = analyze(target, branch_b_model=detector_key)
        payload = analysis.as_dict()
    finally:
        try:
            target.unlink(missing_ok=True)
        except OSError:  # pragma: no cover
            logger.warning("Could not delete upload %s", target)
    payload["path"] = filename  # never expose the internal temp path
    payload["wall_ms"] = (time.perf_counter() - started) * 1000.0

    verdict = str(payload.get("verdict", "UNCERTAIN"))
    if verdict not in VERDICTS:
        verdict = "UNCERTAIN"
    performance = payload.get("performance", {})
    scan_id = db.record_scan(
        user_id=int(user["id"]) if user else None,
        filename=Path(filename).name,
        media_type="image",
        verdict=verdict,
        confidence=min(1.0, max(0.0, float(payload.get("confidence", 0.0)))),
        model_used=detector_key,
        device=str(performance.get("device", "cpu")),
        processing_ms=float(performance.get("processing_ms", payload["wall_ms"])),
        file_sha256=sha256,
        file_size=len(data),
        metadata=payload.get("metadata"),
        evidence=payload.get("evidence"),
        db_path=db_path,
    )
    payload["scan_id"] = scan_id
    payload["file_sha256"] = sha256
    return payload


# ---------------------------------------------------------------------------
# History / export
# ---------------------------------------------------------------------------
HISTORY_COLUMNS = (
    "id",
    "created_at",
    "filename",
    "media_type",
    "verdict",
    "confidence",
    "model_used",
    "device",
    "processing_ms",
    "file_sha256",
)


def history_rows(
    user_id: int | None,
    verdict: str | None = None,
    limit: int = 200,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Scan history (optionally one user's, optionally one verdict)."""
    rows = db.list_scans(user_id=user_id, limit=limit, db_path=db_path)
    if verdict and verdict != "All":
        rows = [row for row in rows if row["verdict"] == verdict]
    return [{column: row.get(column) for column in HISTORY_COLUMNS} for row in rows]


def _csv_safe(value: Any) -> Any:
    """Neutralize spreadsheet formula injection in exported text cells."""
    if isinstance(value, str) and value[:1] in {"=", "+", "-", "@"}:
        return "'" + value
    return value


def to_csv(rows: list[dict[str, Any]], columns: tuple[str, ...] | None = None) -> str:
    """Serialize rows as CSV text (formula-injection safe)."""
    if not rows:
        return ""
    cols = list(columns or rows[0].keys())
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({col: _csv_safe(row.get(col)) for col in cols})
    return buffer.getvalue()


def eval_export_rows() -> list[dict[str, Any]]:
    """Every split of every evaluation file, flattened, for CSV export."""
    rows: list[dict[str, Any]] = []
    for payload in list_eval_files():
        for row in split_rows(payload):
            rows.append(
                {
                    "file": payload.get("_file"),
                    "run_id": payload.get("run_id"),
                    "model": payload.get("model"),
                    "variant": payload.get("variant"),
                    "tuned_on": payload.get("tuned_on"),
                    **row,
                }
            )
    return rows
