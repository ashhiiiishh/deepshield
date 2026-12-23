"""Dataset status report: provenance, checksum and per-generator counts.

Usage::

    python -m deepshield.training.dataset_report --dataset synthbuster
    python -m deepshield.training.dataset_report --dataset all --verify-checksum

The report is what the phase gate quotes: published checksum status, image
counts per generator, and free disk space.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from deepshield.config import RAW_DATA_DIR
from deepshield.training.download_data import DATASETS, file_digest

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def free_bytes(path: Path) -> int:
    """Free bytes on the filesystem holding ``path``."""
    import shutil

    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def count_images(root: Path) -> tuple[Counter, int, int]:
    """Count images per top-level folder, plus totals."""
    per_folder: Counter = Counter()
    files = 0
    total_bytes = 0
    if not root.exists():
        return per_folder, files, total_bytes
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            per_folder[path.relative_to(root).parts[0]] += 1
            files += 1
            total_bytes += path.stat().st_size
    return per_folder, files, total_bytes


def report(dataset: str, verify_checksum: bool = False) -> dict:
    """Build the status report for one dataset."""
    spec = DATASETS[dataset]
    target = RAW_DATA_DIR / dataset
    source_file = target / "SOURCE.json"
    provenance: dict = {}
    if source_file.is_file():
        provenance = json.loads(source_file.read_text(encoding="utf-8"))

    archive = target / spec.archive_name
    archive_present = archive.is_file()
    checksum_status = "not downloaded"
    digest = ""
    if archive_present:
        digest = file_digest(archive, "sha256")
        if verify_checksum:
            if spec.published_checksum:
                algorithm, _, expected = spec.published_checksum.partition(":")
                actual = file_digest(archive, algorithm.strip())
                checksum_status = (
                    f"{algorithm}: {'MATCH' if actual == expected else 'MISMATCH'} ({actual})"
                )
            else:
                checksum_status = f"no published checksum; local sha256={digest}"

    extracted = target / "extracted"
    per_generator, total_images, total_bytes = count_images(extracted)

    return {
        "dataset": dataset,
        "role": spec.role,
        "license": spec.license,
        "access": spec.kaggle_ref or spec.url,
        "provenance": provenance,
        "archive_present": archive_present,
        "archive_bytes": archive.stat().st_size if archive_present else 0,
        "archive_sha256": digest,
        "checksum_status": checksum_status,
        "extracted_images": total_images,
        "extracted_bytes": total_bytes,
        "images_per_generator": dict(sorted(per_generator.items())),
        "free_disk_bytes": free_bytes(RAW_DATA_DIR),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepShield dataset status report")
    parser.add_argument(
        "--dataset",
        action="append",
        choices=["tiny-genimage", "synthbuster", "raise-1k", "all"],
    )
    parser.add_argument("--verify-checksum", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    keys = (
        ["tiny-genimage", "synthbuster", "raise-1k"]
        if args.dataset and "all" in args.dataset
        else (args.dataset or ["tiny-genimage", "synthbuster"])
    )

    reports = []
    for key in keys:
        if key not in DATASETS:
            continue
        data = report(key, verify_checksum=args.verify_checksum)
        reports.append(data)
        if args.json:
            continue
        print(f"=== {data['dataset']} ({data['role']}) ===")
        print(f"  license      : {data['license']}")
        print(f"  access       : {data['access']}")
        print(f"  archive      : {'present' if data['archive_present'] else 'missing'} "
              f"({data['archive_bytes'] / 2**30:.2f} GiB)")
        print(f"  checksum     : {data['checksum_status']}")
        print(f"  extracted    : {data['extracted_images']} images "
              f"({data['extracted_bytes'] / 2**30:.2f} GiB)")
        for generator, count in data["images_per_generator"].items():
            print(f"      {generator:<28} {count}")
        print(f"  free disk    : {data['free_disk_bytes'] / 2**30:.1f} GiB")
    if args.json:
        print(json.dumps(reports, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
