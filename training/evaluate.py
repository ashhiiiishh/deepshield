"""Evaluation harness: metrics per split and per generator.

Rules enforced here:

- The decision threshold is tuned on the **validation** split only and the
  result records ``tuned_on: "val"``.  The external split is never used for
  tuning, only for reporting.
- Benchmark (``test_benchmark``) and ``external_test`` are reported
  separately, never merged.
- External splits that contain only one class (Synthbuster fake images while
  the matched real set is missing) report per-generator **FAKE recall** and
  no accuracy/AUC, instead of a misleading number.
- Every run writes ``eval/results/<run_id>_<model>_<variant>.json``.

Usage::

    python -m deepshield.training.evaluate --model swin_smogy --variant letterbox
    python -m deepshield.training.evaluate --model baseline_b0 --split test_benchmark
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch

from deepshield.config import (
    EVAL_RESULTS_DIR,
    INFERENCE_BATCH_SIZE,
    MANIFEST_DIR,
    SLICE_BONUS,
    SLICE_OFFICIAL,
    SLICE_REAL,
    get_device,
)
from deepshield.core.ai_detectors import DETECTORS
from deepshield.training.dataset import ManifestRow, filter_rows, load_manifest

logger = logging.getLogger(__name__)


def compute_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute the metric bundle for one labelled set of predictions."""
    if labels.size == 0:
        return {"n_samples": 0, "single_class": True}
    predictions = (scores >= threshold).astype(int)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)

    true_positive = int(((predictions == 1) & (labels == 1)).sum())
    false_positive = int(((predictions == 1) & (labels == 0)).sum())
    false_negative = int(((predictions == 0) & (labels == 1)).sum())
    true_negative = int(((predictions == 0) & (labels == 0)).sum())

    accuracy = (true_positive + true_negative) / labels.size if labels.size else 0.0
    predicted_positive = true_positive + false_positive
    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / positives if positives else float("nan")
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = false_positive / negatives if negatives else float("nan")

    result: dict[str, Any] = {
        "n_samples": int(labels.size),
        "n_fake": positives,
        "n_real": negatives,
        "single_class": positives == 0 or negatives == 0,
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall) if positives else None,
        "f1": float(f1) if positives else None,
        "fpr": float(fpr) if negatives else None,
        "confusion_matrix": {
            "tn": true_negative,
            "fp": false_positive,
            "fn": false_negative,
            "tp": true_positive,
        },
        "mean_fake_score": float(scores.mean()),
    }
    if positives and negatives:
        try:
            from sklearn.metrics import roc_auc_score

            result["roc_auc"] = float(roc_auc_score(labels, scores))
        except ValueError:
            result["roc_auc"] = None
    else:
        result["roc_auc"] = None
    return result


def tune_threshold(labels: np.ndarray, scores: np.ndarray, target: str = "youden") -> float:
    """Pick a threshold on the validation split only.

    The default objective is Youden's J (TPR - FPR).  Maximising F1 instead
    degenerates for weak detectors: with recall weighted so heavily, the
    trivial "call everything fake" threshold wins (FPR = 1.0), which hides the
    fact that the model has almost no signal.
    """
    if labels.size == 0 or len(set(labels.tolist())) < 2:
        return 0.5
    candidates = np.unique(np.round(np.concatenate([scores, np.linspace(0.01, 0.99, 99)]), 4))
    best_threshold = 0.5
    best_score = -1.0
    for threshold in candidates:
        metrics = compute_metrics(labels, scores, float(threshold))
        if target == "youden":
            if metrics.get("roc_auc") is None:
                continue
            score = (metrics.get("recall") or 0.0) - (metrics.get("fpr") or 0.0)
        else:
            score = metrics.get("f1") or 0.0
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    logger.info(
        "Tuned threshold %.4f on val (objective=%s, score=%.4f)", best_threshold, target, best_score
    )
    return best_threshold


@torch.inference_mode()
def score_rows(
    rows: list[ManifestRow],
    predictor: Any,
    batch_size: int = INFERENCE_BATCH_SIZE,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Score rows with a predictor returning ``P(fake)`` per image."""
    from deepshield.training.dataset import read_rgb

    scores: list[float] = []
    labels: list[int] = []
    started = time.perf_counter()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        images = np.stack([read_rgb(row.path) for row in chunk])
        batch_scores = predictor.predict_fake(images)
        scores.extend(float(value) for value in batch_scores)
        labels.extend(row.label for row in chunk)
    elapsed = (time.perf_counter() - started) * 1000.0
    return np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64), elapsed


def per_generator_report(
    rows: list[ManifestRow],
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Report metrics per generator (and per overlap class for external data)."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row.generator].append(index)
    report: dict[str, Any] = {}
    for generator, indices in sorted(grouped.items()):
        index_array = np.asarray(indices)
        generator_labels = labels[index_array]
        generator_scores = scores[index_array]
        sample = rows[indices[0]]
        overlap = sample.overlap_class
        metrics = compute_metrics(generator_labels, generator_scores, threshold)
        entry: dict[str, Any] = {
            "n_samples": int(generator_labels.size),
            "overlap_class": overlap,
            "slice": sample.slice_name,
            "fake_recall": metrics.get("recall"),
            "mean_fake_score": metrics.get("mean_fake_score"),
            "accuracy": metrics.get("accuracy"),
            "single_class": metrics.get("single_class", False),
        }
        if metrics.get("roc_auc") is not None:
            entry["roc_auc"] = metrics["roc_auc"]
        report[generator] = entry
    return report


def slice_metrics(
    rows: list[ManifestRow],
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    slice_name: str,
) -> dict[str, Any]:
    """Metrics restricted to one slice (e.g. the headline external set)."""
    mask = np.asarray([row.slice_name == slice_name for row in rows])
    if not mask.any():
        return {"n_samples": 0}
    return compute_metrics(labels[mask], scores[mask], threshold)


def build_predictor(model_name: str, device: str) -> Any:
    """Instantiate a predictor for a model key."""
    if model_name in DETECTORS:
        from deepshield.core.ai_detectors import load_detector

        return load_detector(model_name, device=device)
    from deepshield.core.models import load_branch_a

    return load_branch_a(model_name, device=device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepShield evaluation")
    parser.add_argument("--model", required=True, help="Branch-A name or branch-B registry key.")
    parser.add_argument(
        "--variant",
        action="append",
        help="Preprocessing variant (repeatable). Defaults to all available.",
    )
    parser.add_argument(
        "--split",
        action="append",
        help="Split to evaluate (repeatable). Default: val, test_benchmark, external_test.",
    )
    parser.add_argument("--batch-size", type=int, default=INFERENCE_BATCH_SIZE)
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Tune the threshold on the validation split (never on external).",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    device = get_device()
    available = sorted({path.parent.name for path in (MANIFEST_DIR).glob("*") if path.is_dir()})
    variants = args.variant or available or ["letterbox"]
    splits = args.split or ["val", "test_benchmark", "external_test"]

    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for variant in variants:
        rows = load_manifest(variant)
        if not rows:
            logger.warning("No manifest rows for variant %s", variant)
            continue
        predictor = build_predictor(args.model, device)

        threshold = args.threshold
        tuned_on = "fixed" if threshold is not None else None
        if threshold is None and args.tune:
            val_rows = filter_rows(rows, split="val")
            if val_rows:
                val_scores, val_labels, _ = score_rows(val_rows, predictor, args.batch_size, device)
                threshold = tune_threshold(val_labels, val_scores)
                tuned_on = "val"
                logger.info("Tuned threshold on val: %.4f", threshold)
        if threshold is None:
            threshold = 0.5
            tuned_on = tuned_on or "default"

        payload: dict[str, Any] = {
            "run_id": run_id,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": args.model,
            "variant": variant,
            "device": device,
            "threshold": float(threshold),
            "tuned_on": tuned_on,
            "splits": {},
        }

        for split in splits:
            split_rows = filter_rows(rows, split=split)
            if args.limit:
                split_rows = split_rows[: args.limit]
            if not split_rows:
                continue
            scores, labels, elapsed = score_rows(split_rows, predictor, args.batch_size, device)
            metrics = compute_metrics(labels, scores, threshold)
            metrics["processing_ms"] = elapsed
            metrics["images_per_second"] = len(split_rows) / max(elapsed / 1000.0, 1e-6)
            metrics["per_generator"] = per_generator_report(split_rows, scores, labels, threshold)
            metrics["datasets"] = sorted({row.dataset for row in split_rows})
            metrics["roles"] = sorted({row.role for row in split_rows})
            metrics["label_counts"] = {
                "fake": int(sum(1 for row in split_rows if row.label == 1)),
                "real": int(sum(1 for row in split_rows if row.label == 0)),
            }
            # Headline external numbers exclude the bonus generators.
            for slice_name in (SLICE_OFFICIAL, SLICE_BONUS, SLICE_REAL):
                slice_stats = slice_metrics(split_rows, scores, labels, threshold, slice_name)
                if slice_stats.get("n_samples"):
                    metrics[f"slice_{slice_name}"] = slice_stats
            payload["splits"][split] = metrics
            print(
                f"{variant}/{split}: n={metrics['n_samples']} "
                f"acc={metrics.get('accuracy')} rec={metrics.get('recall')} "
                f"auc={metrics.get('roc_auc')} fpr={metrics.get('fpr')}"
            )
            for generator, entry in metrics["per_generator"].items():
                print(
                    f"    {generator:<26} n={entry['n_samples']:<5} "
                    f"fake_recall={entry['fake_recall']} "
                    f"overlap={entry['overlap_class']}"
                )

        out_path = EVAL_RESULTS_DIR / f"{run_id}_{args.model}_{variant}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"result: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
