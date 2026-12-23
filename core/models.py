"""Model loading for branch A (face manipulation) and the AI-image branch.

Branch A is an EfficientNet-B0 whose classifier head is replaced for the
real/fake task.  The ImageNet-pretrained backbone is the *baseline*; the
fine-tuned checkpoint is produced by ``training/train.py``.

Conventions
-----------
- Two-logit outputs use ``FAKE_INDEX`` (1) for the fake class.
- A single-logit output is interpreted directly as ``P(fake)`` after sigmoid.
- Images are RGB tensors normalized with ImageNet statistics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models as tv_models

from deepshield.config import (
    BASELINE_CHECKPOINT,
    FAKE_INDEX,
    IMAGE_SIZE,
    MODEL_REGISTRY,
    get_device,
)

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EFFICIENTNET_B0_FEATURES = 1280


def strip_module_prefix(state_dict: dict) -> dict:
    """Remove a leading ``module.`` prefix from DataParallel checkpoints."""
    return {
        (key[len("module.") :] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }


def extract_state_dict(checkpoint: object) -> dict:
    """Pull the weights out of a raw or nested checkpoint."""
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a mapping of tensors")
    for key in ("state_dict", "model", "model_state_dict"):
        nested = checkpoint.get(key)
        if isinstance(nested, dict):
            return strip_module_prefix(nested)
    return strip_module_prefix(checkpoint)


def build_efficientnet_b0(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Build EfficientNet-B0 with a replaceable classifier head."""
    weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = tv_models.efficientnet_b0(weights=weights)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(EFFICIENTNET_B0_FEATURES, num_classes),
    )
    return model


@dataclass
class BranchAModel:
    """A loaded branch-A classifier plus its provenance."""

    name: str
    model: nn.Module
    device: str
    checkpoint: Path | None
    num_classes: int
    fake_index: int

    @torch.inference_mode()
    def predict_fake(self, images: torch.Tensor | np.ndarray) -> np.ndarray:
        """Return ``P(fake)`` for a batch of normalized RGB tensors.

        Accepts either a prepared tensor or a uint8 RGB numpy batch, which is
        converted with the ImageNet normalization used at training time.
        """
        if isinstance(images, np.ndarray):
            images = build_input_tensor(images)
        was_training = self.model.training
        self.model.eval()
        device = next(self.model.parameters()).device
        batch = images.to(device, non_blocking=True)
        if device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = self.model(batch)
        else:
            logits = self.model(batch)
        if was_training:
            self.model.train()
        logits = logits.float()
        if logits.shape[-1] == 1:
            return torch.sigmoid(logits).flatten().cpu().numpy()
        probabilities = torch.softmax(logits, dim=-1)
        return probabilities[:, self.fake_index].cpu().numpy()


def load_branch_a(
    name: str = "baseline_b0",
    device: str | None = None,
    num_classes: int = 2,
) -> BranchAModel:
    """Load a branch-A checkpoint (or the ImageNet baseline head) by name.

    Raises:
        FileNotFoundError: The checkpoint does not exist yet.
    """
    checkpoint_path = MODEL_REGISTRY.get(name)
    if checkpoint_path is None:
        raise KeyError(f"Unknown model '{name}'. Known: {sorted(MODEL_REGISTRY)}")
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(
            f"Checkpoint for '{name}' not found at {checkpoint_path}. "
            "Train it first (python -m deepshield.training.train)."
        )
    target_device = device or get_device()
    model = build_efficientnet_b0(num_classes=num_classes, pretrained=True)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = extract_state_dict(payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.warning(
            "Checkpoint mismatch for %s: missing=%s unexpected=%s", name, missing, unexpected
        )
    model.to(target_device).eval()
    logger.info("Loaded %s from %s on %s", name, checkpoint_path, target_device)
    return BranchAModel(
        name=name,
        model=model,
        device=target_device,
        checkpoint=Path(checkpoint_path),
        num_classes=num_classes,
        fake_index=FAKE_INDEX,
    )


def save_checkpoint(model: nn.Module, path: Path, metadata: dict | None = None) -> Path:
    """Save a state dict plus metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata or {}}, path)
    logger.info("Checkpoint saved: %s", path)
    return path


def baseline_checkpoint_path() -> Path:
    """Path of the baseline (frozen) checkpoint."""
    return Path(BASELINE_CHECKPOINT)


def build_input_tensor(images: np.ndarray, size: int = IMAGE_SIZE) -> torch.Tensor:
    """Convert a uint8 RGB batch (N,H,W,3) to a normalized NCHW float tensor."""
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"Expected (N,H,W,3) uint8 RGB, got {images.shape}")
    tensor = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (tensor - mean) / std
