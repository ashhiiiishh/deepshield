"""Wire the fine-tuned EfficientNet-B0 (canonical224) in as a whole-image detector.

Why: ``analyze_image`` currently only reaches the pretrained Hugging Face
detectors as "branch B"; the fine-tuned checkpoint is only used as the (still
untrained) face branch.  On the benchmark val split the pretrained swin_smogy
scored ~0.58 accuracy / 0.57 AUC while the fine-tuned model scored ~0.81.

Usage (idempotent, fails loudly if the file does not match what it expects)::

    python scripts/apply_finetuned_patch.py core/image_detector.py
"""

from __future__ import annotations

import sys
from pathlib import Path

MARKER = "def _finetuned_whole_image_score("

DISPATCH_ANCHOR = '    """Score the whole image with branch B. Returns ``(score, status)``."""\n'
DISPATCH_NEW = DISPATCH_ANCHOR + (
    '    if detector_key == "finetuned":\n'
    "        return _finetuned_whole_image_score(image_bgr)\n"
)

FUNC_ANCHOR = "def analyze_image(\n"
FUNC_NEW = '''def _canonical224(image_bgr: np.ndarray) -> np.ndarray:
    """Training-time normalization: squash to 256, resize to 224, JPEG q75 (4:4:4)."""
    import cv2

    from deepshield.config import CANONICAL_SIZE, NORMALIZE_JPEG_QUALITY

    squashed = cv2.resize(
        image_bgr, (CANONICAL_SIZE, CANONICAL_SIZE), interpolation=cv2.INTER_AREA
    )
    small = cv2.resize(squashed, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(NORMALIZE_JPEG_QUALITY)]
    sampling = getattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR", None)
    if sampling is not None:
        params += [int(sampling), int(getattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444", 0x111111))]
    ok, encoded = cv2.imencode(".jpg", small, params)
    if not ok:
        return small
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return decoded if decoded is not None else small


def _finetuned_whole_image_score(image_bgr: np.ndarray) -> tuple[float | None, str]:
    """Score the WHOLE image with the fine-tuned EfficientNet-B0 (canonical224)."""
    try:
        model = get_branch_a_model("finetuned")
    except (FileNotFoundError, KeyError) as exc:
        logger.info("Fine-tuned model unavailable: %s", exc)
        return None, f"unavailable: {exc}"
    from deepshield.core.models import build_input_tensor

    batch = _canonical224(image_bgr)[None, ...]
    scores = model.predict_fake(build_input_tensor(batch))
    return float(np.mean(scores)), "ok"


def analyze_image(
'''


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    path = Path(argv[1])
    text = path.read_text(encoding="utf-8")
    if MARKER in text:
        print("Already patched; nothing to do.")
        return 0
    if text.count(DISPATCH_ANCHOR) != 1 or text.count(FUNC_ANCHOR) != 1:
        print("ERROR: file does not match the expected layout; not patching.")
        return 1
    text = text.replace(DISPATCH_ANCHOR, DISPATCH_NEW, 1).replace(FUNC_ANCHOR, FUNC_NEW, 1)
    backup = path.with_suffix(path.suffix + ".bak")
    backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    path.write_text(text, encoding="utf-8")
    print(f"Patched {path} (backup: {backup.name}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
