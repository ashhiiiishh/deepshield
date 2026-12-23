"""Detector sanity checks for the branch-B models.

For every detector this script

1. prints the model's own ``id2label`` map,
2. verifies *empirically* which logit index means FAKE using 20 known-real and
   20 known-fake benchmark images (the declared index must separate them),
3. compares the two preprocessing variants on a fixed external subset to
   decide whether a near-chance AUC is a **label flip** or simply **no
   signal** (a flip would give AUC near 0.0, not near 0.5),
4. writes the result to ``eval/results/detector_sanity_<timestamp>.json``.

Usage::

    python -m deepshield.scripts.detector_sanity
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import UTC, datetime

import numpy as np

from deepshield.config import DATA_DIR, EVAL_RESULTS_DIR, MANIFEST_DIR
from deepshield.core.ai_detectors import DETECTORS

logger = logging.getLogger(__name__)


def load_rows(variant: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted((MANIFEST_DIR / variant).glob("*.csv")):
        with path.open(encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def pick_balanced(
    rows: list[dict[str, str]], count: int, split: str = "train"
) -> tuple[list, list]:
    """Return ``count`` real and ``count`` fake rows from one split."""
    reals = [row for row in rows if row["split"] == split and row["label"] == "real"]
    fakes = [row for row in rows if row["split"] == split and row["label"] == "fake"]
    step = max(1, len(reals) // count)
    step_fake = max(1, len(fakes) // count)
    return reals[::step][:count], fakes[::step_fake][:count]


def score(detector, rows: list[dict[str, str]], batch_size: int = 8) -> np.ndarray:
    """Score rows with one detector (P(fake) per image), in small batches."""
    from deepshield.training.dataset import read_rgb

    scores: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        images = np.stack([read_rgb(DATA_DIR / row["processed_path"]) for row in chunk])
        scores.append(detector.predict_fake(images))
    return np.concatenate(scores) if scores else np.zeros(0)


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC that tolerates a single-class input."""
    if len(set(labels.tolist())) < 2:
        return float("nan")
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores))


def empirical_fake_index(declared: int, auc_value: float) -> int:
    """Return the fake index implied by the AUC of the declared-index scores.

    The scores are computed with the declared fake index.  An AUC >= 0.5 means
    that index already separates fake from real in the right direction, so the
    empirical index equals the declared one.  An AUC < 0.5 means the model is
    anti-correlated with the labels (a genuine flip).  AUC == 0.5 carries no
    information, so the declared index is kept.
    """
    if auc_value != auc_value:  # NaN guard
        return declared
    return declared if auc_value >= 0.5 else 1 - declared


def sanity_for(detector, variant: str) -> dict:
    """Verify one detector's fake index on known real/fake images."""
    rows = load_rows(variant)
    reals, fakes = pick_balanced(rows, 20)
    selected = reals + fakes
    scores = score(detector, selected)
    labels = np.asarray([0] * len(reals) + [1] * len(fakes))
    declared = detector.fake_index

    mean_real = float(scores[: len(reals)].mean())
    mean_fake = float(scores[len(reals) :].mean())
    empirical_auc = auc(labels, scores)
    # The scores use the *declared* fake index.  AUC >= 0.5 on those scores
    # means the declared index separates fake from real in the right direction.
    empirical_fake = empirical_fake_index(declared, empirical_auc)

    return {
        "repo_id": detector.spec.repo_id,
        "id2label": {int(k): str(v) for k, v in detector.model.config.id2label.items()},
        "declared_fake_index": declared,
        "mean_score_known_real": mean_real,
        "mean_score_known_fake": mean_fake,
        "empirical_auc_40_images": empirical_auc,
        "empirical_fake_index": empirical_fake,
        "separation_ok": bool(mean_fake > mean_real),
        "index_agrees_with_empirics": bool(empirical_fake == declared),
    }


def variant_comparison(detector, variants: list[str], sample: int = 400) -> dict:
    """Compare the variants on one fixed external subset."""
    rows = load_rows(variants[0])
    external = [row for row in rows if row["split"] == "external_test"]
    fake_rows = [row for row in external if row["label"] == "fake"][:sample]
    real_rows = [row for row in external if row["label"] == "real"][:sample]
    subset = fake_rows + real_rows
    labels = np.asarray([1] * len(fake_rows) + [0] * len(real_rows))

    scores_by_variant: dict[str, np.ndarray] = {}
    for variant in variants:
        variant_rows = [
            {
                **row,
                "processed_path": row["processed_path"].replace(
                    f"/{variants[0]}/", f"/{variant}/"
                ),
            }
            for row in subset
        ]
        scores_by_variant[variant] = score(detector, variant_rows)

    report: dict[str, object] = {}
    for variant, values in scores_by_variant.items():
        inverted = auc(labels, 1.0 - values)
        report[variant] = {
            "auc": auc(labels, values),
            "auc_inverted": inverted,
            "mean_score_real": float(values[len(real_rows) :].mean()),
            "mean_score_fake": float(values[: len(fake_rows)].mean()),
        }
    base = variants[0]
    if base in scores_by_variant and len(variants) > 1:
        other = variants[1]
        correlation = float(
            np.corrcoef(scores_by_variant[base], scores_by_variant[other])[0, 1]
        )
        report["score_correlation_between_variants"] = correlation
        report["conclusion"] = _conclusion(report, base, other)
    return report


def _conclusion(report: dict, base: str, other: str) -> str:
    """Turn the numbers into a flip-vs-chance verdict."""
    auc_other = float(report[other]["auc"])
    inverted_other = float(report[other]["auc_inverted"])
    correlation = float(report.get("score_correlation_between_variants", 0.0))
    if auc_other < 0.2 or inverted_other < 0.2:
        return (
            "LABEL FLIP: the inverted scores reach a high AUC, so the declared fake "
            "index is wrong for this model."
        )
    if 0.4 <= auc_other <= 0.6:
        return (
            "NO SIGNAL (not a label flip): the inverted AUC equals 1-AUC, which is the "
            "signature of an uninformative model. A real flip would push the inverted "
            "AUC towards 1.0."
        )
    if correlation < 0.5:
        return (
            f"WEAK SIGNAL, ordering changed between variants (correlation {correlation:.2f}): "
            "the variant changes what the model reacts to, not the label mapping."
        )
    return "SIGNAL PRESENT in both variants."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepShield detector sanity checks")
    parser.add_argument("--variant", default="square224")
    parser.add_argument("--compare-variants", default="letterbox,nativecrop")
    parser.add_argument("--key", action="append", help="Restrict to detector keys")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from deepshield.core.ai_detectors import load_detector

    keys = args.key or list(DETECTORS)
    variants = [item for item in args.compare_variants.split(",") if item]

    payload: dict[str, object] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "variant": args.variant,
        "detectors": {},
    }
    failures = 0
    for key in keys:
        detector = load_detector(key)
        entry = sanity_for(detector, args.variant)
        if variants:
            entry["variant_comparison"] = variant_comparison(detector, variants)
        payload["detectors"][key] = entry

        status = "OK " if entry["separation_ok"] and entry["index_agrees_with_empirics"] else "FAIL"
        print(
            f"[{status}] {key:<18} id2label={entry['id2label']} "
            f"declared_fake={entry['declared_fake_index']} "
            f"empirical_fake={entry['empirical_fake_index']} "
            f"mean_real={entry['mean_score_known_real']:.4f} "
            f"mean_fake={entry['mean_score_known_fake']:.4f} "
            f"auc40={entry['empirical_auc_40_images']:.3f}"
        )
        if "variant_comparison" in entry:
            for variant, stats in entry["variant_comparison"].items():
                if isinstance(stats, dict):
                    print(
                        f"      {variant:<12} auc={stats['auc']:.3f} "
                        f"auc_inverted={stats['auc_inverted']:.3f} "
                        f"mean_real={stats['mean_score_real']:.4f} "
                        f"mean_fake={stats['mean_score_fake']:.4f}"
                    )
            print(f"      conclusion: {entry['variant_comparison'].get('conclusion')}")
        if not (entry["separation_ok"] and entry["index_agrees_with_empirics"]):
            failures += 1

    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = EVAL_RESULTS_DIR / f"detector_sanity_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"report: {out_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
