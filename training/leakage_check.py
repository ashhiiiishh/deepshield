"""Leakage checker for the prepared datasets.

Verifies, for every preprocessing variant:

1. **SHA256 uniqueness** - no source image appears in more than one split
   (train / val / test_benchmark / external_test).
2. **Processed-file uniqueness** - no processed file is shared across splits.
3. **Generator policy** - benchmark and external splits do not share images,
   and any generator that exists in both is reported with its overlap class.
4. **External isolation** - external rows exist only in ``external_test`` and
   no tuning artefact references the external split.
5. **Class balance** per split is reported.

The script exits non-zero when a violation is detected and always writes
``eval/results/leakage_<timestamp>.json``.

Usage::

    python -m deepshield.training.leakage_check --variant letterbox
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter, defaultdict
from datetime import UTC, datetime

from deepshield.config import EVAL_RESULTS_DIR, MANIFEST_DIR, PREPROCESS_VARIANTS

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test_benchmark", "external_test")
TUNING_ALLOWED_SPLITS = {"val"}


def load_manifests(variant: str) -> list[dict[str, str]]:
    """Load every manifest CSV for one variant."""
    directory = MANIFEST_DIR / variant
    if not directory.exists():
        raise FileNotFoundError(f"No manifests for variant '{variant}' at {directory}")
    rows: list[dict[str, str]] = []
    for path in sorted(directory.glob("*.csv")):
        with path.open(encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def check_sha256_uniqueness(rows: list[dict[str, str]]) -> dict[str, object]:
    """Ensure no source hash appears in two different splits."""
    hash_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        hash_splits[row["source_sha256"]].add(row["split"])
    violations = {
        digest: sorted(splits) for digest, splits in hash_splits.items() if len(splits) > 1
    }
    return {
        "name": "sha256_split_disjoint",
        "ok": not violations,
        "unique_hashes": len(hash_splits),
        "violations": dict(list(violations.items())[:50]),
        "violation_count": len(violations),
    }


def check_processed_uniqueness(rows: list[dict[str, str]]) -> dict[str, object]:
    """Ensure a processed file path never appears in two splits."""
    path_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        path_splits[row["processed_path"]].add(row["split"])
    violations = {path: sorted(splits) for path, splits in path_splits.items() if len(splits) > 1}
    return {
        "name": "processed_path_split_disjoint",
        "ok": not violations,
        "violations": dict(list(violations.items())[:50]),
        "violation_count": len(violations),
    }


def check_generator_policy(rows: list[dict[str, str]]) -> dict[str, object]:
    """Report generators shared between benchmark and external splits."""
    benchmark: dict[str, set[str]] = defaultdict(set)
    external: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["role"] == "external":
            external[row["generator"]].add(row["overlap_class"])
        else:
            benchmark[row["generator"]].add(row["split"])
    shared = sorted(set(benchmark) & set(external))
    classes = {generator: sorted(external[generator]) for generator in shared}
    unseen = sorted(gen for gen in external if gen not in benchmark)
    return {
        "name": "generator_policy",
        "ok": True,
        "benchmark_generators": {
            gen: sorted(splits) for gen, splits in sorted(benchmark.items())
        },
        "external_generators": {
            gen: sorted(classes_) for gen, classes_ in sorted(external.items())
        },
        "shared_generators": classes,
        "unseen_external_generators": unseen,
        "note": (
            "Shared generators are not leakage (no shared images) but must be reported "
            "as overlapping and excluded from unseen-generator headline numbers."
        ),
    }


def check_external_isolation(rows: list[dict[str, str]]) -> dict[str, object]:
    """External rows must live only in the external split."""
    offenders = [
        row["processed_path"]
        for row in rows
        if row["role"] == "external" and row["split"] != "external_test"
    ]
    tuning_offenders: list[dict[str, object]] = []
    split_like = {"train", "test_benchmark", "external_test", "external", "benchmark"}
    if EVAL_RESULTS_DIR.exists():
        for path in sorted(EVAL_RESULTS_DIR.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            tuned_on = payload.get("tuned_on")
            # Only a split name counts as tuning; "default"/"fixed"/"val" are fine.
            if tuned_on is not None and str(tuned_on) in split_like:
                tuning_offenders.append({"file": path.name, "tuned_on": tuned_on})
    return {
        "name": "external_isolation",
        "ok": not offenders and not tuning_offenders,
        "external_rows_outside_external_split": offenders[:50],
        "tuning_on_non_validation": tuning_offenders,
    }


def check_balance(rows: list[dict[str, str]]) -> dict[str, object]:
    """Report per-split class balance."""
    counter: Counter[tuple[str, str]] = Counter((row["split"], row["label"]) for row in rows)
    per_split: dict[str, dict[str, int]] = defaultdict(dict)
    for (split, label), count in sorted(counter.items()):
        per_split[split][label] = count
    generators: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        generators[row["split"]].add(row["generator"])
    return {
        "name": "class_balance",
        "ok": True,
        "per_split": {split: dict(counts) for split, counts in sorted(per_split.items())},
        "generators_per_split": {split: sorted(gens) for split, gens in sorted(generators.items())},
    }


def run(variant: str) -> dict[str, object]:
    """Run every leakage check for one variant."""
    rows = load_manifests(variant)
    checks = [
        check_sha256_uniqueness(rows),
        check_processed_uniqueness(rows),
        check_generator_policy(rows),
        check_external_isolation(rows),
        check_balance(rows),
    ]
    ok = all(bool(check["ok"]) for check in checks)
    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "variant": variant,
        "ok": ok,
        "total_rows": len(rows),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepShield leakage check")
    parser.add_argument(
        "--variant",
        action="append",
        choices=list(PREPROCESS_VARIANTS),
        help="Variant to check (repeatable).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    variants = args.variant or list(PREPROCESS_VARIANTS)

    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for variant in variants:
        try:
            report = run(variant)
        except FileNotFoundError as exc:
            logger.warning("%s", exc)
            all_ok = False
            continue
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        out_path = EVAL_RESULTS_DIR / f"leakage_{variant}_{stamp}.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print(f"variant={variant} ok={report['ok']} rows={report['total_rows']}")
        for check in report["checks"]:
            print(f"  [{'OK ' if check['ok'] else 'FAIL'}] {check['name']}")
        balance = next(c for c in report["checks"] if c["name"] == "class_balance")
        for split, counts in balance["per_split"].items():
            print(f"      {split:<16} {counts}")
        policy = next(c for c in report["checks"] if c["name"] == "generator_policy")
        if policy["shared_generators"]:
            print("      shared generators (report as overlapping):")
            for generator, classes in policy["shared_generators"].items():
                print(f"        {generator}: {classes}")
        print(f"  report: {out_path}")
        all_ok = all_ok and bool(report["ok"])

    if not all_ok:
        print("LEAKAGE CHECK FAILED")
        return 1
    print("LEAKAGE CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
