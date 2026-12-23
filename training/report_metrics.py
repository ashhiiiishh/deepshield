"""Render the evaluation results as a report table.

Reads every ``eval/results/*.json`` produced by
:mod:`deepshield.training.evaluate` and prints a Markdown summary with the
benchmark split and the external split kept separate, plus the per-generator
external breakdown.

Usage::

    python -m deepshield.training.report_metrics
    python -m deepshield.training.report_metrics --markdown > REPORT.md
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from deepshield.config import EVAL_RESULTS_DIR, SLICE_BONUS, SLICE_OFFICIAL, SLICE_REAL

BENCHMARK_SPLITS = ("val", "test_benchmark")
EXTERNAL_SPLITS = ("external_test",)


def load_results(directory: Path) -> list[dict]:
    """Load evaluation payloads (files that contain a ``splits`` key)."""
    payloads: list[dict] = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and "splits" in payload:
            payload["_file"] = path.name
            payloads.append(payload)
    return payloads


def format_metric(value: object, digits: int = 4) -> str:
    """Format a metric value for a table cell."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render(payloads: list[dict]) -> str:
    """Render the Markdown report."""
    lines: list[str] = []
    lines.append("# DeepShield evaluation results")
    lines.append("")
    lines.append(f"Generated: {datetime.now(UTC).isoformat(timespec='seconds')}")
    lines.append("")

    lines.append("## Benchmark (in-distribution)")
    lines.append("")
    lines.append(
        "| Model | Variant | Split | n | Acc | Prec | Recall | F1 | AUC | FPR | Thr | Tuned on |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for payload in payloads:
        for split, metrics in payload.get("splits", {}).items():
            if split not in BENCHMARK_SPLITS:
                continue
            lines.append(
                (
                    "| {model} | {variant} | {split} | {n} | {acc} | {prec} | {rec} | {f1} "
                    "| {auc} | {fpr} | {thr} | {tuned} |"
                ).format(
                    model=payload.get("model", "?"),
                    variant=payload.get("variant", "?"),
                    split=split,
                    n=metrics.get("n_samples", "-"),
                    acc=format_metric(metrics.get("accuracy")),
                    prec=format_metric(metrics.get("precision")),
                    rec=format_metric(metrics.get("recall")),
                    f1=format_metric(metrics.get("f1")),
                    auc=format_metric(metrics.get("roc_auc")),
                    fpr=format_metric(metrics.get("fpr")),
                    thr=format_metric(metrics.get("threshold"), 3),
                    tuned=payload.get("tuned_on", "?"),
                )
            )
    lines.append("")

    lines.append("## External (official Synthbuster generators + RAISE-1k reals)")
    lines.append("")
    lines.append(
        "Headline external numbers exclude the bonus generators "
        "(flux.1-dev, flux.1-schnell, imagen3, sd3-medium)."
    )
    lines.append("")
    lines.append(
        "| Model | Variant | Slice | n | Acc | Recall | F1 | AUC | FPR | Thr | Tuned on |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for payload in payloads:
        for split, metrics in payload.get("splits", {}).items():
            if split not in EXTERNAL_SPLITS:
                continue
            for slice_name in (SLICE_OFFICIAL, SLICE_REAL):
                block = metrics.get(f"slice_{slice_name}")
                if not block or not block.get("n_samples"):
                    continue
                lines.append(
                    (
                        "| {model} | {variant} | {slice} | {n} | {acc} | {rec} | {f1} | {auc} "
                        "| {fpr} | {thr} | {tuned} |"
                    ).format(
                        model=payload.get("model", "?"),
                        variant=payload.get("variant", "?"),
                        slice=slice_name,
                        n=block.get("n_samples", "-"),
                        acc=format_metric(block.get("accuracy")),
                        rec=format_metric(block.get("recall")),
                        f1=format_metric(block.get("f1")),
                        auc=format_metric(block.get("roc_auc")),
                        fpr=format_metric(block.get("fpr")),
                        thr=format_metric(block.get("threshold"), 3),
                        tuned=payload.get("tuned_on", "?"),
                    )
                )
    lines.append("")

    lines.append("## External bonus slice (not part of Synthbuster)")
    lines.append("")
    lines.append("| Model | Variant | n | Acc | Recall | AUC |")
    lines.append("|---|---|---|---|---|---|")
    for payload in payloads:
        for split, metrics in payload.get("splits", {}).items():
            if split not in EXTERNAL_SPLITS:
                continue
            block = metrics.get(f"slice_{SLICE_BONUS}")
            if not block or not block.get("n_samples"):
                continue
            lines.append(
                "| {model} | {variant} | {n} | {acc} | {rec} | {auc} |".format(
                    model=payload.get("model", "?"),
                    variant=payload.get("variant", "?"),
                    n=block.get("n_samples", "-"),
                    acc=format_metric(block.get("accuracy")),
                    rec=format_metric(block.get("recall")),
                    auc=format_metric(block.get("roc_auc")),
                )
            )
    lines.append("")

    lines.append("### External per generator (FAKE recall)")
    lines.append("")
    lines.append(
        "| Model | Variant | Generator | Slice | Overlap class | n | FAKE recall | Mean score |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for payload in payloads:
        for split, metrics in payload.get("splits", {}).items():
            if split not in EXTERNAL_SPLITS:
                continue
            for generator, entry in metrics.get("per_generator", {}).items():
                lines.append(
                    (
                        "| {model} | {variant} | {generator} | {slice} | {overlap} | {n} | {rec} "
                        "| {score} |"
                    ).format(
                        model=payload.get("model", "?"),
                        variant=payload.get("variant", "?"),
                        generator=generator,
                        slice=entry.get("slice") or "-",
                        overlap=entry.get("overlap_class") or "-",
                        n=entry.get("n_samples", "-"),
                        rec=format_metric(entry.get("fake_recall")),
                        score=format_metric(entry.get("mean_fake_score")),
                    )
                )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render DeepShield evaluation results")
    parser.add_argument("--results-dir", default=str(EVAL_RESULTS_DIR))
    parser.add_argument("--markdown", action="store_true", help="Print Markdown only")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    directory = Path(args.results_dir)
    if not directory.is_dir():
        print(f"No results directory at {directory}")
        return 1
    payloads = load_results(directory)
    if not payloads:
        print(f"No evaluation results in {directory}")
        return 1
    print(render(payloads))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
