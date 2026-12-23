"""Tune the fusion weights, decision threshold and uncertain band.

**The validation split is the only input.**  The external split is never
loaded here; that is enforced by the loader in this module, which filters on
``split == "val"`` before anything is scored.

The result is written to ``models/fusion_config.json`` and records
``tuned_on: "val"`` together with the sample count, so the provenance of the
shipped thresholds is auditable.

Usage::

    python -m deepshield.training.tune_fusion --variant letterbox
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from typing import Any

import numpy as np

from deepshield.config import (
    FACE_BRANCH_READY,
    FUSION_CONFIG_PATH,
    INFERENCE_BATCH_SIZE,
    get_device,
    load_fusion_config,
)
from deepshield.training.dataset import filter_rows, load_manifest
from deepshield.training.evaluate import compute_metrics, score_rows

logger = logging.getLogger(__name__)

WEIGHT_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
THRESHOLD_GRID = tuple(round(0.05 * step, 2) for step in range(1, 20))
BAND_GRID = (0.05, 0.10, 0.15, 0.20)


def _fuse(
    face_scores: np.ndarray,
    ai_scores: np.ndarray,
    has_face: np.ndarray,
    face_weight: float,
    ai_weight: float,
) -> np.ndarray:
    """Fuse the two branches with the given weights."""
    face_part = np.where(has_face, face_weight * face_scores, 0.0)
    ai_part = np.where(has_face, ai_weight * ai_scores, ai_scores)
    return face_part + ai_part


def tune(
    variant: str,
    branch_a_model: str,
    branch_b_model: str,
    batch_size: int = INFERENCE_BATCH_SIZE,
) -> dict[str, Any]:
    """Grid-search the fusion settings on the validation split.

    Refuses to run while the face branch is untrained: tuning fusion weights
    without a face model would only fit noise, and no fusion weights may be
    saved or claimed in that state.
    """
    if not FACE_BRANCH_READY:
        raise SystemExit(
            "face branch untrained; skipping fusion tuning. Fusion weights are not "
            "tuned and not claimed until the FaceForensics++ face model exists "
            "(set DEEPSHIELD_FACE_BRANCH_READY=1 once it does)."
        )

    from deepshield.core.image_detector import get_face_detector
    from deepshield.core.models import load_branch_a
    from deepshield.training.evaluate import build_predictor

    rows = load_manifest(variant)
    val_rows = filter_rows(rows, split="val")
    if not val_rows:
        raise SystemExit(f"No validation rows for variant '{variant}'.")
    external_rows = filter_rows(rows, split="external_test")
    if external_rows:
        logger.info("External rows exist (%d) and are ignored by this tuner.", len(external_rows))

    ai_predictor = build_predictor(branch_b_model, get_device())
    ai_scores, labels, _ = score_rows(val_rows, ai_predictor, batch_size)

    face_scores = np.zeros(len(val_rows), dtype=np.float64)
    has_face = np.zeros(len(val_rows), dtype=bool)
    branch_a = None
    try:
        branch_a = load_branch_a(branch_a_model)
    except (FileNotFoundError, KeyError) as exc:
        logger.warning("Branch A unavailable (%s): tuning the AI branch only.", exc)

    if branch_a is not None:
        import cv2

        from deepshield.config import FACE_CROP_MARGIN, IMAGE_SIZE
        from deepshield.core.face import crop_face
        from deepshield.training.dataset import read_rgb

        detector = get_face_detector()
        for index, row in enumerate(val_rows):
            image_bgr = cv2.cvtColor(read_rgb(row.path), cv2.COLOR_RGB2BGR)
            faces = detector.detect(image_bgr)
            if not faces:
                continue
            crops = np.stack(
                [
                    crop_face(image_bgr, face, margin=FACE_CROP_MARGIN, size=IMAGE_SIZE)
                    for face in faces
                ]
            )
            face_scores[index] = float(np.mean(branch_a.predict_fake(crops)))
            has_face[index] = True
        logger.info(
            "Face branch: %d/%d validation images contain a face",
            int(has_face.sum()),
            len(val_rows),
        )

    best: dict[str, Any] | None = None
    face_weight_grid = WEIGHT_GRID
    for face_weight in face_weight_grid:
        ai_weight = round(1.0 - face_weight, 2)
        fused = _fuse(face_scores, ai_scores, has_face, face_weight, ai_weight)
        for threshold in THRESHOLD_GRID:
            metrics = compute_metrics(labels, fused, threshold)
            # Youden's J: with a weak detector, F1 degenerates to "everything
            # is fake" (FPR = 1.0), which hides the lack of signal.
            score = (metrics.get("recall") or 0.0) - (metrics.get("fpr") or 0.0)
            for band in BAND_GRID:
                low = max(0.0, threshold - band)
                high = min(1.0, threshold + band)
                candidate = {
                    "face_weight": face_weight,
                    "ai_weight": ai_weight,
                    "threshold": threshold,
                    "uncertain_low": low,
                    "uncertain_high": high,
                    "val_youden_j": float(score),
                    "val_f1": float(metrics.get("f1") or 0.0),
                    "val_accuracy": float(metrics.get("accuracy", 0.0)),
                    "val_auc": metrics.get("roc_auc"),
                }
                if best is None or candidate["val_youden_j"] > best["val_youden_j"]:
                    best = candidate

    assert best is not None
    best.update(
        {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "tuned_on": "val",
            "variant": variant,
            "branch_a_model": branch_a_model,
            "branch_b_model": branch_b_model,
            "n_val_samples": len(val_rows),
            "branch_a_available": branch_a is not None,
            "val_images_with_face": int(has_face.sum()),
            "note": (
                "Weights, threshold and uncertain band were selected on the "
                "validation split only. The external split was never read."
            ),
        }
    )
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tune DeepShield fusion settings on val")
    parser.add_argument("--variant", default="letterbox")
    parser.add_argument("--branch-a", default="finetuned")
    parser.add_argument("--branch-b", default="swin_smogy")
    parser.add_argument("--batch-size", type=int, default=INFERENCE_BATCH_SIZE)
    parser.add_argument("--dry-run", action="store_true", help="Print, do not write")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = tune(args.variant, args.branch_a, args.branch_b, args.batch_size)
    print(json.dumps(result, indent=2))
    if not args.dry_run:
        FUSION_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        FUSION_CONFIG_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"written: {FUSION_CONFIG_PATH}")
        print(f"active settings: {load_fusion_config()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
