"""Transfer learning for branch A (face manipulation), frozen backbone first.

Strategy
--------
1. Train the classifier head only (backbone frozen) for a few epochs.
2. If validation accuracy plateaus, unfreeze the last two backbone stages and
   continue at a lower learning rate.
3. The external split is never read: the loader only ever sees ``train`` and
   ``val``.

Runs are logged to ``data/logs/train_runs.jsonl`` and the best checkpoint is
written to ``models/``.

Usage::

    python -m deepshield.training.train --variant letterbox --epochs 5
    python -m deepshield.training.train --unfreeze-last 2
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from deepshield.config import (
    DATA_DIR,
    LEARNING_RATE,
    MODELS_DIR,
    TRAIN_BATCH_SIZE,
    get_device,
)
from deepshield.core.models import build_efficientnet_b0, save_checkpoint
from deepshield.training.dataset import ManifestDataset, filter_rows, load_manifest

logger = logging.getLogger(__name__)

RUN_LOG = DATA_DIR / "logs" / "train_runs.jsonl"


@dataclass
class TrainConfig:
    """Hyper-parameters for one training run."""

    variant: str = "letterbox"
    epochs: int = 5
    batch_size: int = TRAIN_BATCH_SIZE
    learning_rate: float = LEARNING_RATE
    unfreeze_last: int = 0
    workers: int = 4
    seed: int = 42
    patience: int = 2
    checkpoint_name: str = "efficientnet_b0_finetuned.pt"
    max_gpu_temp_c: float = 90.0
    max_gpu_temp_seconds: float = 300.0


def gpu_temperature_c() -> float | None:
    """Current GPU temperature in Celsius, or ``None`` when unavailable."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        return float(result.stdout.splitlines()[0].strip())
    except (TypeError, ValueError):
        return None


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config: TrainConfig) -> nn.Module:
    """Build EfficientNet-B0 with the backbone frozen (or partially unfrozen)."""
    model = build_efficientnet_b0(num_classes=2, pretrained=True)
    if config.unfreeze_last <= 0:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        logger.info("Backbone frozen (head-only training)")
    else:
        blocks = list(model.features.children())
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        for block in blocks[-config.unfreeze_last :]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        logger.info("Unfroze the last %d backbone stages", config.unfreeze_last)
    return model


def make_loaders(config: TrainConfig) -> tuple[DataLoader, DataLoader, int, int]:
    """Build train/val loaders from the manifest (external is never touched)."""
    rows = load_manifest(config.variant)
    train_rows = filter_rows(rows, split="train")
    val_rows = filter_rows(rows, split="val")
    if not train_rows:
        raise SystemExit(
            f"No training rows for variant '{config.variant}'. Run make prepare-data first."
        )
    train_dataset = ManifestDataset(train_rows, augment=True)
    val_dataset = ManifestDataset(val_rows, augment=False)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.workers,
        pin_memory=True,
    )
    return train_loader, val_loader, len(train_rows), len(val_rows)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float]:
    """Run one epoch; trains when ``optimizer`` is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad(set_to_none=True)
                if device == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        logits = model(images)
                        loss = criterion(logits, labels)
                else:
                    logits = model(images)
                    loss = criterion(logits, labels)
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                with torch.no_grad():
                    logits = model(images)
                    loss = criterion(logits, labels)
        total_loss += float(loss.item()) * labels.size(0)
        correct += int((logits.argmax(dim=-1) == labels).sum())
        total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def train(config: TrainConfig) -> dict[str, object]:
    """Run the fine-tuning loop and save the best checkpoint."""
    set_seed(config.seed)
    device = get_device()
    model = build_model(config).to(device)
    train_loader, val_loader, train_size, val_size = make_loaders(config)

    criterion = nn.CrossEntropyLoss()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))
    # fp16 needs loss scaling, otherwise gradients underflow and training stalls.
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best_accuracy = -1.0
    stale_epochs = 0
    hot_since: float | None = None
    history: list[dict[str, float]] = []
    started = time.perf_counter()
    checkpoint_path = Path(MODELS_DIR) / config.checkpoint_name

    for epoch in range(config.epochs):
        try:
            train_loss, train_accuracy = run_epoch(
                model, train_loader, criterion, device, optimizer, scaler
            )
            val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
        except torch.OutOfMemoryError as exc:
            logger.error("CUDA OOM at epoch %d: %s", epoch + 1, exc)
            torch.cuda.empty_cache()
            raise SystemExit("Training aborted: CUDA out of memory.") from exc

        if val_loss != val_loss or train_loss != train_loss:
            logger.error("Non-finite loss at epoch %d - aborting", epoch + 1)
            raise SystemExit("Training aborted: non-finite (NaN) loss.")

        temperature = gpu_temperature_c()
        if temperature is not None and temperature >= config.max_gpu_temp_c:
            hot_since = hot_since or time.monotonic()
            hot_for = time.monotonic() - hot_since
            logger.warning(
                "GPU at %.0fC for %.0fs (limit %.0fs)",
                temperature,
                hot_for,
                config.max_gpu_temp_seconds,
            )
            if hot_for >= config.max_gpu_temp_seconds:
                logger.error("GPU too hot for too long - aborting training")
                raise SystemExit("Training aborted: GPU temperature above the limit.")
        else:
            hot_since = None

        scheduler.step()
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "gpu_temp_c": temperature if temperature is not None else -1.0,
            }
        )
        logger.info(
            "epoch %d/%d train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f gpu=%.0fC",
            epoch + 1,
            config.epochs,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy,
            temperature if temperature is not None else -1.0,
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            stale_epochs = 0
            save_checkpoint(
                model,
                checkpoint_path,
                {
                    "epoch": epoch + 1,
                    "val_accuracy": val_accuracy,
                    "variant": config.variant,
                    "unfreeze_last": config.unfreeze_last,
                },
            )
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                logger.info("Early stop: no val improvement for %d epochs", stale_epochs)
                break

    elapsed = time.perf_counter() - started
    report = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": vars(config),
        "device": device,
        "train_samples": train_size,
        "val_samples": val_size,
        "best_val_accuracy": best_accuracy,
        "epochs_run": len(history),
        "history": history,
        "seconds": elapsed,
        "checkpoint": str(checkpoint_path),
    }
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with RUN_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(report) + "\n")
    logger.info("Best val accuracy: %.4f (%.1f s)", best_accuracy, elapsed)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune DeepShield branch A")
    parser.add_argument("--variant", default="letterbox")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=TRAIN_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument(
        "--unfreeze-last",
        type=int,
        default=0,
        help="Unfreeze the last N backbone stages (0 = frozen backbone).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=2, help="Early-stopping patience")
    parser.add_argument(
        "--checkpoint-name",
        default="efficientnet_b0_finetuned.pt",
        help="Checkpoint file name inside models/.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = TrainConfig(
        variant=args.variant,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        unfreeze_last=args.unfreeze_last,
        workers=args.workers,
        seed=args.seed,
        patience=args.patience,
        checkpoint_name=args.checkpoint_name,
    )
    report = train(config)
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
