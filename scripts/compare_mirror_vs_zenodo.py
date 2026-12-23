"""Compare the unofficial HF mirror with the official Zenodo archive.

For every image in the mirror, the script looks for the same file name in the
official extraction and compares their SHA256 digests.  The result states how
many files are byte-identical, how many differ, and which are missing on
either side.  This is the cross-check that justifies switching the external
set of record to the official archive.

Usage::

    python -m deepshield.scripts.compare_mirror_vs_zenodo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from deepshield.config import RAW_DATA_DIR

logger = logging.getLogger(__name__)

MIRROR_DIR = RAW_DATA_DIR / "synthbuster-hf" / "extracted"
ZENODO_DIR = RAW_DATA_DIR / "synthbuster" / "extracted" / "synthbuster"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def digest(path: Path) -> str:
    """SHA256 of one file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def index(root: Path) -> dict[str, Path]:
    """Map "<canonical generator>/<file>" -> path for every image under ``root``.

    The mirror and the official archive use different folder names
    (``dalle2`` vs ``dalle_2``, ``stable-diffusion-1-4`` vs
    ``stable_diffusion_1_4``), so the generator is canonicalised first.
    """
    from deepshield.training.prepare_data import infer_generator

    index_map: dict[str, Path] = {}
    if not root.exists():
        return index_map
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            relative = path.relative_to(root)
            folder = relative.parts[0] if len(relative.parts) > 1 else "root"
            generator = infer_generator((folder.lower(),))
            key = f"{generator}/{relative.name}"
            index_map.setdefault(key, path)
    return index_map


def compare() -> dict:
    """Compare the two trees file by file."""
    mirror = index(MIRROR_DIR)
    zenodo = index(ZENODO_DIR)
    shared = sorted(set(mirror) & set(zenodo))
    identical = 0
    differing: list[str] = []
    for key in shared:
        if digest(mirror[key]) == digest(zenodo[key]):
            identical += 1
        else:
            differing.append(key)
    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "mirror_files": len(mirror),
        "zenodo_files": len(zenodo),
        "shared_names": len(shared),
        "identical": identical,
        "differing": len(differing),
        "differing_examples": differing[:20],
        "only_in_mirror": sorted(set(mirror) - set(zenodo))[:20],
        "only_in_zenodo_count": len(set(zenodo) - set(mirror)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the mirror with the Zenodo archive")
    parser.add_argument("--out", default=None, help="Write the report as JSON")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not ZENODO_DIR.exists():
        print(f"Official Zenodo extraction not found at {ZENODO_DIR}")
        print("Nothing to compare yet; the official archive is still downloading.")
        return 1

    report = compare()
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
