"""Manifest-backed datasets for training and evaluation.

The manifest CSV written by :mod:`deepshield.training.prepare_data` is the
single source of truth for splits, labels, generators and source hashes, so
training and evaluation can never disagree about which image belongs where.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from deepshield.config import DATA_DIR, IMAGE_SIZE, MANIFEST_DIR

logger = logging.getLogger(__name__)

LABEL_REAL = 0
LABEL_FAKE = 1


@dataclass(frozen=True)
class ManifestRow:
    """One prepared image."""

    path: Path
    label: int
    generator: str
    split: str
    dataset: str
    role: str
    overlap_class: str
    source_sha256: str
    orig_width: int
    orig_height: int
    slice_name: str = ""

    @property
    def label_name(self) -> str:
        return "fake" if self.label == LABEL_FAKE else "real"


def manifest_path(variant: str, dataset: str | None = None) -> Path:
    """Path of a manifest CSV."""
    if dataset:
        return MANIFEST_DIR / variant / f"{dataset}.csv"
    return MANIFEST_DIR / variant


def load_manifest(variant: str, dataset: str | None = None) -> list[ManifestRow]:
    """Load every manifest row for a variant (optionally one dataset)."""
    if dataset:
        paths = [MANIFEST_DIR / variant / f"{dataset}.csv"]
    else:
        directory = MANIFEST_DIR / variant
        paths = sorted(directory.glob("*.csv"))
    rows: list[ManifestRow] = []
    for path in paths:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for record in csv.DictReader(handle):
                if record.get("variant") and record["variant"] != variant:
                    continue
                processed = Path(record["processed_path"])
                if not processed.is_absolute():
                    processed = DATA_DIR / processed
                rows.append(
                    ManifestRow(
                        path=processed,
                        label=LABEL_FAKE if record["label"] == "fake" else LABEL_REAL,
                        generator=record["generator"],
                        split=record["split"],
                        dataset=record["dataset"],
                        role=record["role"],
                        overlap_class=record.get("overlap_class", ""),
                        source_sha256=record["source_sha256"],
                        orig_width=int(float(record.get("orig_width") or 0)),
                        orig_height=int(float(record.get("orig_height") or 0)),
                        slice_name=record.get("slice", ""),
                    )
                )
    return rows


def filter_rows(
    rows: list[ManifestRow],
    split: str | None = None,
    dataset: str | None = None,
    role: str | None = None,
) -> list[ManifestRow]:
    """Filter manifest rows by split, dataset or role."""
    selected = rows
    if split:
        selected = [row for row in selected if row.split == split]
    if dataset:
        selected = [row for row in selected if row.dataset == dataset]
    if role:
        selected = [row for row in selected if row.role == role]
    return selected


def read_rgb(path: Path, size: int = IMAGE_SIZE) -> np.ndarray:
    """Read an image as an RGB uint8 array of the given size."""
    with Image.open(path) as handle:
        image = handle.convert("RGB")
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.uint8)


class ManifestDataset(Dataset):
    """Dataset view over manifest rows with optional light augmentation."""

    def __init__(
        self,
        rows: list[ManifestRow],
        *,
        augment: bool = False,
        size: int = IMAGE_SIZE,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.rows = rows
        self.augment = augment
        self.size = size
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        image = read_rgb(row.path, self.size)
        tensor = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255.0
        if self.augment and torch.rand(1).item() < 0.5:
            tensor = torch.flip(tensor, dims=[2])
        tensor = (tensor - self.mean) / self.std
        return tensor, row.label
