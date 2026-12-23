"""Evaluate a model on the robustness slices (external set only).

Reads ``data/manifests/robustness.csv`` (produced by
:mod:`deepshield.training.robustness`) and scores every slice, reporting the
degradation of the model under JPEG recompression, downscaling and
social-media re-saves.

The threshold comes from the evaluation run on the clean split, so the slices
are scored exactly like the clean data would be.

Usage::

    python -m deepshield.training.eval_robustness --model finetuned
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deepshield.config import EVAL_RESULTS_DIR, MANIFEST_DIR
from deepshield.training.dataset import ManifestRow
from deepshield.training.evaluate import compute_metrics, score_rows

logger = logging.getLogger(__name__)


def load_rows(path: Path) -> list[ManifestRow]:
    """Load the robustness manifest as manifest rows."""
    rows: list[ManifestRow] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            rows.append(
                ManifestRow(
                    path=Path(record["path"]),
                    label=1 if record["label"] == "fake" else 0,
                    generator=record["generator"],
                    split=record["split"],
                    dataset=record.get("slice", "robustness"),
                    role="external",
                    overlap_class=record.get("overlap_class", ""),
                    source_sha256=record.get("source_sha256", ""),
                    orig_width=0,
                    orig_height=0,
                    slice_name=record.get("slice", ""),
                )
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate robustness slices")
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", default="canonical224")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest = Path(args.manifest) if args.manifest else MANIFEST_DIR / "robustness.csv"
    rows = load_rows(manifest)
    if not rows:
        print(f"No robustness manifest at {manifest}; run make robustness first.")
        return 1

    from deepshield.config import get_device
    from deepshield.training.evaluate import build_predictor

    device = get_device()
    predictor = build_predictor(args.model, device)

    threshold = args.threshold
    if threshold is None:
        print("No threshold given: pass --threshold from the clean-split run.")
        return 2

    by_slice: dict[str, list[ManifestRow]] = defaultdict(list)
    for row in rows:
        by_slice[row.slice_name].append(row)

    payload: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": args.model,
        "variant": args.variant,
        "threshold": threshold,
        "split": "external_test",
        "slices": {},
    }
    for slice_name in sorted(by_slice):
        slice_rows = by_slice[slice_name]
        scores, labels, elapsed = score_rows(slice_rows, predictor, args.batch_size, device)
        metrics = compute_metrics(labels, scores, threshold)
        payload["slices"][slice_name] = {
            "n_samples": metrics.get("n_samples"),
            "accuracy": metrics.get("accuracy"),
            "roc_auc": metrics.get("roc_auc"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1": metrics.get("f1"),
            "fpr": metrics.get("fpr"),
            "confusion_matrix": metrics.get("confusion_matrix"),
            "mean_fake_score": metrics.get("mean_fake_score"),
            "processing_ms": elapsed,
        }
        print(
            f"{slice_name:<18} n={metrics.get('n_samples'):<5} acc={metrics.get('accuracy'):.3f} "
            f"auc={metrics.get('roc_auc')} rec={metrics.get('recall')} fpr={metrics.get('fpr')}"
        )

    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = EVAL_RESULTS_DIR / f"robustness_{args.model}_{args.variant}_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"result: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
