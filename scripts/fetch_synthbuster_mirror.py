"""Fetch the Synthbuster mirror on the Hugging Face Hub (provisional source).

Zenodo throttles this link hard (~0.4 MiB/s measured), while the Hugging Face
copy of the same images downloads at ~4 MiB/s.  This script pulls the parquet
shards of ``marco-willi/synthbuster-plus``, extracts the images into the
normal DeepShield layout, and records the provenance.

The mirror is used to *start* the external evaluation; the authoritative copy
(the Zenodo archive with the published md5) is downloaded separately and its
numbers are the ones reported at the phase gate.

Usage::

    python -m deepshield.scripts.fetch_synthbuster_mirror --split test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

from deepshield.config import RAW_DATA_DIR

logger = logging.getLogger(__name__)

REPO_ID = "marco-willi/synthbuster-plus"
MIRROR_KEY = "synthbuster-hf"
LICENSE = "CC BY-NC-SA 4.0 (original Synthbuster by Bammey; mirror re-packaged)"

#: Generators that belong to the original Synthbuster release (9 models).
ORIGINAL_GENERATORS = (
    "dalle2",
    "dalle3",
    "firefly",
    "glide",
    "midjourney-v5",
    "stable-diffusion-1-3",
    "stable-diffusion-1-4",
    "stable-diffusion-2",
    "stable-diffusion-xl",
)

#: Generators that are NOT part of Synthbuster ("bonus" slice).
BONUS_GENERATORS = ("flux.1-dev", "flux.1-schnell", "imagen3", "sd3-medium")

#: Matched real images (RAISE-1k).
REAL_GENERATORS = ("raise1k",)


def _shard_files(split: str) -> list[str]:
    """Return the parquet shard paths for one split of the mirror."""
    from huggingface_hub import list_repo_files

    files = [
        name
        for name in list_repo_files(REPO_ID, repo_type="dataset")
        if name.endswith(".parquet")
    ]
    prefix = f"data/{split}-"
    selected = sorted(name for name in files if name.startswith(prefix))
    if not selected:
        raise SystemExit(f"No shards for split '{split}' in {REPO_ID}")
    return selected


def _extract_shard(path: Path, destination: Path) -> dict[str, int]:
    """Extract images from one parquet shard into ``destination/<source>/``."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["image", "label", "image_id", "source"])
    payload = table.to_pydict()
    counts: dict[str, int] = {}
    for image, label, image_id, source in zip(
        payload["image"], payload["label"], payload["image_id"], payload["source"], strict=True
    ):
        source_name = str(source or "unknown").strip().lower().replace(" ", "_")
        target_dir = destination / source_name
        target_dir.mkdir(parents=True, exist_ok=True)
        raw = image["bytes"] if isinstance(image, dict) else image
        if not raw:
            continue
        suffix = Path(str(image.get("path") or "")).suffix or ".png"
        target = target_dir / f"{image_id}{suffix}"
        if not target.exists():
            target.write_bytes(raw)
        counts[source_name] = counts.get(source_name, 0) + 1
        if label == 0:
            counts["_real"] = counts.get("_real", 0) + 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the Synthbuster HF mirror")
    parser.add_argument("--split", default="test", help="Mirror split to pull")
    parser.add_argument("--limit", type=int, default=0, help="Only fetch N shards")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from huggingface_hub import hf_hub_download

    root = RAW_DATA_DIR / MIRROR_KEY
    extracted = root / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)

    shards = _shard_files(args.split)
    if args.limit:
        shards = shards[: args.limit]
    logger.info("Fetching %d shards from %s (%s)", len(shards), REPO_ID, args.split)

    manifest: list[dict[str, str]] = []
    totals: dict[str, int] = {}
    for shard in shards:
        local = Path(
            hf_hub_download(REPO_ID, shard, repo_type="dataset", cache_dir=str(root / "cache"))
        )
        digest = hashlib.sha256(local.read_bytes()).hexdigest()
        counts = _extract_shard(local, extracted)
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value
        manifest.append({"shard": shard, "sha256": digest, "counts": counts})
        logger.info("%s -> %s", shard, counts)

    provenance = {
        "key": MIRROR_KEY,
        "role": "external",
        "license": LICENSE,
        "source": "huggingface",
        "official": False,
        "unofficial_note": (
            "UNOFFICIAL mirror of the Synthbuster images. It holds 200 images per "
            "generator instead of the official 1000, the 9 original Synthbuster "
            "generators, the matched RAISE-1k real images, and 4 bonus generators "
            "(flux.1-dev, flux.1-schnell, imagen3, sd3-medium) that are NOT part of "
            "Synthbuster. The bonus generators form a separate slice and are "
            "excluded from the headline external numbers."
        ),
        "original_generators": list(ORIGINAL_GENERATORS),
        "bonus_generators": list(BONUS_GENERATORS),
        "real_generators": list(REAL_GENERATORS),
        "repo_id": REPO_ID,
        "split": args.split,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": (
            "Provisional mirror of the Synthbuster images. The authoritative copy is "
            "the Zenodo archive (published md5 0695bd328e16ea21c5c9cc2ae1d994ff), "
            "which is downloaded separately and compared file-by-file."
        ),
        "shards": manifest,
        "totals": totals,
    }
    (root / "SOURCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps({"totals": totals, "shards": len(manifest)}, indent=2))
    shutil.rmtree(root / "cache", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
