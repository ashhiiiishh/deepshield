"""Fetch the Tiny GenImage benchmark set from its Hugging Face mirror.

The Kaggle copy of Tiny GenImage (option B1) needs an API token.  The same
dataset (identical size, CC BY-NC-SA 4.0) is mirrored on the Hugging Face Hub
as ``TheKernel01/Tiny-GenImage`` with an explicit per-generator label column,
which this script uses to build the normal DeepShield layout::

    data/raw/tiny-genimage-hf/extracted/<generator>/<split>/<ai|nature>/*.png

The Kaggle copy can still be fetched later; both are the same dataset.

Usage::

    python -m deepshield.scripts.fetch_tiny_genimage_hf --split train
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

REPO_ID = "TheKernel01/Tiny-GenImage"
DATASET_KEY = "tiny-genimage-hf"
LICENSE = "CC BY-NC-SA 4.0"

#: Generator class-label index -> folder name used by the DeepShield layout.
GENERATOR_NAMES = {
    0: "Real",
    1: "ADM",
    2: "BigGAN",
    3: "GLIDE",
    4: "Midjourney",
    5: "SD14",
    6: "SD15",
    7: "VQDM",
    8: "Wukong",
}


def _shard_files(split: str) -> list[str]:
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


def _extract_shard(path: Path, destination: Path, split: str) -> dict[str, int]:
    """Extract images into ``<generator>/<split>/<ai|nature>/``."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["image", "label", "generator"])
    payload = table.to_pydict()
    counts: dict[str, int] = {}
    for image, label, generator in zip(
        payload["image"], payload["label"], payload["generator"], strict=True
    ):
        generator_name = GENERATOR_NAMES.get(int(generator), f"gen{int(generator)}")
        label_name = "ai" if int(label) == 1 else "nature"
        target_dir = destination / generator_name / split / label_name
        target_dir.mkdir(parents=True, exist_ok=True)
        raw = image["bytes"] if isinstance(image, dict) else image
        if not raw:
            continue
        index = sum(1 for _ in target_dir.iterdir())
        suffix = Path(str(image.get("path") or "")).suffix or ".png"
        (target_dir / f"{index:06d}{suffix}").write_bytes(raw)
        key = f"{generator_name}/{label_name}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch Tiny GenImage from the HF mirror")
    parser.add_argument("--split", action="append", help="Split to pull (repeatable)")
    parser.add_argument("--limit", type=int, default=0, help="Only fetch N shards per split")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from huggingface_hub import hf_hub_download

    splits = args.split or ["train", "validation"]
    root = RAW_DATA_DIR / DATASET_KEY
    extracted = root / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, object]] = []
    totals: dict[str, int] = {}
    for split in splits:
        shards = _shard_files(split)
        if args.limit:
            shards = shards[: args.limit]
        logger.info("Fetching %d shards for split '%s'", len(shards), split)
        for shard in shards:
            local = Path(
                hf_hub_download(REPO_ID, shard, repo_type="dataset", cache_dir=str(root / "cache"))
            )
            digest = hashlib.sha256(local.read_bytes()).hexdigest()
            counts = _extract_shard(local, extracted, split)
            for key, value in counts.items():
                totals[key] = totals.get(key, 0) + value
            manifest.append({"shard": shard, "sha256": digest, "counts": counts})
            logger.info("%s -> %s", shard, counts)

    provenance = {
        "key": DATASET_KEY,
        "role": "benchmark",
        "license": LICENSE,
        "source": "huggingface",
        "official": False,
        "unofficial_note": (
            "UNOFFICIAL Hugging Face mirror of Tiny GenImage (the same dataset as the "
            "Kaggle copy of option B1: same size, same CC BY-NC-SA 4.0 license, "
            "same generators). Used because no Kaggle API token was available."
        ),
        "repo_id": REPO_ID,
        "note": (
            "Hugging Face mirror of Tiny GenImage (the same dataset as the Kaggle "
            "copy of option B1, same size and license)."
        ),
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "shards": manifest,
        "totals": totals,
    }
    (root / "SOURCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps({"totals": totals, "shards": len(manifest)}, indent=2))
    shutil.rmtree(root / "cache", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
