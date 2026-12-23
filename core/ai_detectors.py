"""Branch B: pretrained AI-image detectors from the Hugging Face Hub.

Each candidate declares the label strings that mean "AI generated" so the fake
class index is resolved from the model's own ``id2label`` map instead of being
assumed.  A model whose label map does not contain exactly one fake label is
rejected loudly -- a flipped label index silently destroys the benchmark.

Usage::

    python -m deepshield.core.ai_detectors --list
    python -m deepshield.core.ai_detectors --verify
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field

import numpy as np
import torch

from deepshield.config import AI_DETECTOR_CACHE_DIR, IMAGE_SIZE, get_device

logger = logging.getLogger(__name__)

#: Label strings that mean "this image is AI generated".
FAKE_LABEL_TOKENS = ("artificial", "ai", "fake", "generated", "synthetic", "machine")


@dataclass(frozen=True)
class DetectorSpec:
    """A Hugging Face image-classification model used as branch B."""

    key: str
    repo_id: str
    fake_labels: tuple[str, ...]
    license: str
    notes: str
    extra_labels: tuple[str, ...] = field(default=())


DETECTORS: dict[str, DetectorSpec] = {
    "swin_umm": DetectorSpec(
        key="swin_umm",
        repo_id="umm-maybe/AI-image-detector",
        fake_labels=("artificial",),
        license="CC BY 4.0",
        notes="Swin fine-tuned on AI vs human images; most downloaded public detector.",
    ),
    "swin_smogy": DetectorSpec(
        key="swin_smogy",
        repo_id="Smogy/SMOGY-Ai-images-detector",
        fake_labels=("artificial",),
        license="CC BY-NC 4.0",
        notes="Swin derived from an SDXL detector; strong on diffusion models.",
    ),
    "siglip_ai_human": DetectorSpec(
        key="siglip_ai_human",
        repo_id="Ateeqq/ai-vs-human-image-detector",
        fake_labels=("ai",),
        license="Apache 2.0",
        notes="SigLIP image-text classifier tuned for AI vs human photos.",
    ),
}


class HFAIDetector:
    """Wrapper around a Hugging Face image classifier that returns P(fake)."""

    def __init__(self, spec: DetectorSpec, device: str | None = None) -> None:
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.spec = spec
        self.device = device or get_device()
        AI_DETECTOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.processor = AutoImageProcessor.from_pretrained(
            spec.repo_id, cache_dir=str(AI_DETECTOR_CACHE_DIR)
        )
        self.model = AutoModelForImageClassification.from_pretrained(
            spec.repo_id, cache_dir=str(AI_DETECTOR_CACHE_DIR)
        )
        self.model.to(self.device).eval()
        self.fake_index = self._resolve_fake_index()
        logger.info(
            "Loaded %s (%s) on %s | id2label=%s | fake_index=%d",
            spec.key,
            spec.repo_id,
            self.device,
            self.model.config.id2label,
            self.fake_index,
        )

    def _resolve_fake_index(self) -> int:
        """Find the index of the fake class from the model's own label map.

        The declared fake labels *and* any generic fake wording in the other
        labels are considered: a map such as ``{0: artificial, 1: ai}`` is
        ambiguous and is rejected instead of silently picking one.
        """
        id2label = {
            int(index): str(label).lower() for index, label in self.model.config.id2label.items()
        }
        wanted = {label.lower() for label in self.spec.fake_labels}
        matches = [index for index, label in id2label.items() if label in wanted]
        if len(matches) == 1:
            ambiguous = [
                index
                for index, label in id2label.items()
                if index not in matches and label in FAKE_LABEL_TOKENS
            ]
            if ambiguous:
                raise ValueError(
                    f"{self.spec.repo_id}: label map is ambiguous. id2label={id2label} "
                    f"but index {ambiguous[0]} also reads as AI-generated."
                )
        if len(matches) != 1:
            raise ValueError(
                f"{self.spec.repo_id}: cannot resolve a unique fake label. "
                f"id2label={id2label} expected one of {sorted(wanted)}."
            )
        index = matches[0]
        if index == 0 and len(id2label) > 1:
            logger.info("%s: fake class is index 0 (%s)", self.spec.key, id2label[0])
        return index

    @torch.inference_mode()
    def predict_fake(self, images: np.ndarray) -> np.ndarray:
        """Return ``P(fake)`` for a uint8 RGB batch.

        The forward pass runs in fp32 on purpose: under fp16 autocast the
        logits of these detectors saturate, which collapses the score
        distribution onto {0.0, 1.0} and destroys the ranking that the
        threshold search depends on.
        """
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError(f"Expected (N,H,W,3) uint8 RGB, got {images.shape}")
        from PIL import Image

        pil_images = [Image.fromarray(image) for image in images]
        inputs = self.processor(images=pil_images, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        logits = self.model(**inputs).logits
        probabilities = torch.softmax(logits.float(), dim=-1)
        return probabilities[:, self.fake_index].cpu().numpy()


def load_detector(key: str, device: str | None = None) -> HFAIDetector:
    """Load one detector by registry key."""
    if key not in DETECTORS:
        raise KeyError(f"Unknown detector '{key}'. Known: {sorted(DETECTORS)}")
    return HFAIDetector(DETECTORS[key], device=device)


def verify_detector(spec: DetectorSpec, device: str | None = None) -> dict[str, object]:
    """Load a detector and check that it produces sane probabilities.

    Two synthetic images (a photo-like gradient and a high-frequency
    checkerboard) must produce finite scores in ``[0, 1]``.  The check does
    *not* assert which class is which -- that is resolved from ``id2label``.
    """
    detector = HFAIDetector(spec, device=device)
    gradient = np.tile(
        np.linspace(0, 255, IMAGE_SIZE, dtype=np.uint8)[None, :, None], (IMAGE_SIZE, 1, 3)
    )
    checker = (np.indices((IMAGE_SIZE, IMAGE_SIZE)).sum(axis=0) % 2 * 255).astype(np.uint8)
    checker = np.stack([checker] * 3, axis=-1)
    batch = np.stack([gradient, checker])
    scores = detector.predict_fake(batch)
    finite = bool(np.all(np.isfinite(scores)))
    in_range = bool(np.all((scores >= 0.0) & (scores <= 1.0)))
    return {
        "key": spec.key,
        "repo_id": spec.repo_id,
        "license": spec.license,
        "id2label": {int(k): str(v) for k, v in detector.model.config.id2label.items()},
        "fake_index": detector.fake_index,
        "scores": [float(value) for value in scores],
        "finite": finite,
        "in_range": in_range,
        "ok": finite and in_range,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepShield branch-B detectors")
    parser.add_argument("--list", action="store_true", help="List registered detectors.")
    parser.add_argument(
        "--verify", action="store_true", help="Load and sanity-check each detector."
    )
    parser.add_argument("--key", action="append", help="Restrict to specific detector keys.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.list:
        for spec in DETECTORS.values():
            print(f"{spec.key:<18} {spec.repo_id:<42} {spec.license:<14} {spec.notes}")
        return 0

    if args.verify:
        keys = args.key or list(DETECTORS)
        failures = 0
        for key in keys:
            spec = DETECTORS[key]
            try:
                report = verify_detector(spec)
            except Exception as exc:
                print(f"[FAIL] {key}: {type(exc).__name__}: {exc}")
                failures += 1
                continue
            status = "OK " if report["ok"] else "FAIL"
            print(
                f"[{status}] {key:<18} id2label={report['id2label']} "
                f"fake_index={report['fake_index']} scores={report['scores']}"
            )
            if not report["ok"]:
                failures += 1
        return 1 if failures else 0

    parser.error("choose --list or --verify")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
