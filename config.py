"""Project-wide configuration for DeepShield.

Every path, threshold, and runtime default lives here.  No module may
hard-code an absolute path: import the values from :mod:`deepshield.config`.

Environment overrides
---------------------
``DEEPSHIELD_DATA_DIR``, ``DEEPSHIELD_MODELS_DIR``, ``DEEPSHIELD_DB_PATH``,
``DEEPSHIELD_DEVICE`` (auto/cuda/cpu), ``DEEPSHIELD_AMP`` (1/0),
``DEEPSHIELD_BATCH_SIZE``, ``DEEPSHIELD_LOG_LEVEL``,
``DEEPSHIELD_ADMIN_PASSWORD``.

The module is importable without Streamlit and without a GPU.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------
DEEPSHIELD_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = DEEPSHIELD_DIR.parent

DATA_DIR = Path(os.environ.get("DEEPSHIELD_DATA_DIR", DEEPSHIELD_DIR / "data")).expanduser()
MODELS_DIR = Path(os.environ.get("DEEPSHIELD_MODELS_DIR", DEEPSHIELD_DIR / "models")).expanduser()
CHECKPOINTS_DIR = MODELS_DIR  # checkpoints live in models/ per project scope
EVAL_DIR = Path(os.environ.get("DEEPSHIELD_EVAL_DIR", DEEPSHIELD_DIR / "eval"))
EVAL_RESULTS_DIR = EVAL_DIR / "results"

DB_PATH = Path(os.environ.get("DEEPSHIELD_DB_PATH", DATA_DIR / "deepshield.db")).expanduser()
LOG_DIR = DATA_DIR / "logs"
LOG_FILE = LOG_DIR / "deepshield.log"
UPLOAD_DIR = DATA_DIR / "uploads"
REPORT_DIR = DATA_DIR / "reports"

# Dataset splits (gitignored; populated by training/prepare_data.py)
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ROBUSTNESS_DIR = DATA_DIR / "robustness"
MANIFEST_DIR = DATA_DIR / "manifests"
TRAIN_DIR = PROCESSED_DIR / "letterbox" / "train"
VAL_DIR = PROCESSED_DIR / "letterbox" / "val"
TEST_BENCHMARK_DIR = PROCESSED_DIR / "letterbox" / "test_benchmark"
EXTERNAL_TEST_DIR = PROCESSED_DIR / "letterbox" / "external_test"

# Download safety margins
DOWNLOAD_DISK_MARGIN_BYTES = 2 * 1024 * 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024

# ---------------------------------------------------------------------------
# Normalization (identical pipeline for real and fake images)
# ---------------------------------------------------------------------------
#: "letterbox"   -> aspect-preserving pad + resize to 224x224
#: "nativecrop"  -> random 224x224 crop at NATIVE resolution (no resize)
#: "squash224"   -> full frame resized to 224x224 (aspect ignored, no padding)
#: "square224"   -> centred square crop at native resolution, resized to 224
#: "canonical224"-> full frame squashed to 256x256, then resized to 224x224
#:
#: Tiny GenImage's real images are ~500px 4:3 while its generated images are
#: square powers of two (128/256/512/1024), so aspect ratio and resampling
#: history alone predict the label (probe AUC 0.97 / 0.74).  Letterbox leaks
#: the aspect cue through the padding and nativecrop through the crop shape.
#: "square224" removes the aspect cue; "canonical224" additionally pushes
#: every image through the same intermediate resolution, which separates
#: "resampling history" from "genuine content sharpness".
PREPROCESS_VARIANTS = ("letterbox", "nativecrop", "squash224", "square224", "canonical224")
DEFAULT_VARIANT = "square224"

#: Intermediate resolution used by the canonical variant.
CANONICAL_SIZE = 256

NORMALIZE_SIZE = 224
NORMALIZE_JPEG_QUALITY = 75
NORMALIZE_JPEG_SUBSAMPLING = 0  # 4:4:4, no chroma loss
NATIVE_CROP_SIZE = 224
RANDOM_CROP_SEED = 1337

#: External generators that also appear in the benchmark set and therefore
#: must be reported as "overlapping", never as "unseen".
EXTERNAL_OVERLAP_OVERRIDES = ("stable diffusion 1.3", "stable diffusion 1.4")

#: Robustness slices applied to the external set only.
ROBUSTNESS_JPEG_QUALITIES = (30, 40, 50, 60, 70, 80, 90)
ROBUSTNESS_RESIZE_SCALES = (0.5, 0.75)
ROBUSTNESS_SOCIAL_MAX_SIDE = 1600
ROBUSTNESS_SOCIAL_QUALITY = 75

#: How far a pixel-free probe may deviate from chance (0.5 AUC) before it is
#: reported as a shortcut.  Tightened to 0.10 for the real datasets; small
#: fixtures may relax it via DEEPSHIELD_PROBE_CHANCE_TOLERANCE.
PROBE_CHANCE_TOLERANCE = float(os.environ.get("DEEPSHIELD_PROBE_CHANCE_TOLERANCE", "0.10"))

# ---------------------------------------------------------------------------
# User-local tools (installed without sudo in Phase 0)
# ---------------------------------------------------------------------------
LOCAL_BIN_DIR = Path.home() / ".local" / "bin"
TOOL_NAMES = ("ffmpeg", "ffprobe", "exiftool")


def ensure_local_bin_on_path() -> None:
    """Prepend ``~/.local/bin`` to ``PATH`` once, if it exists."""
    if not LOCAL_BIN_DIR.is_dir():
        return
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if str(LOCAL_BIN_DIR) not in parts:
        os.environ["PATH"] = os.pathsep.join([str(LOCAL_BIN_DIR), *parts])


ensure_local_bin_on_path()


def resolve_tool(name: str) -> str | None:
    """Return the absolute path of an external tool, or ``None``."""
    ensure_local_bin_on_path()
    return shutil.which(name)


def require_tool(name: str) -> str:
    """Return the tool path or raise a clear error naming the missing tool."""
    path = resolve_tool(name)
    if path is None:
        from deepshield.core.errors import ToolMissingError

        raise ToolMissingError(
            f"Required tool '{name}' not found on PATH. Install it with "
            f"`sudo apt-get install -y ffmpeg libimage-exiftool-perl` or place a "
            f"static build in {LOCAL_BIN_DIR}."
        )
    return path


def ensure_dirs() -> None:
    """Create every runtime directory (idempotent)."""
    for directory in (
        DATA_DIR,
        MODELS_DIR,
        LOG_DIR,
        UPLOAD_DIR,
        REPORT_DIR,
        EVAL_RESULTS_DIR,
        TRAIN_DIR,
        VAL_DIR,
        TEST_BENCHMARK_DIR,
        EXTERNAL_TEST_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Device / precision / batching
# ---------------------------------------------------------------------------
DEVICE_PREFERENCE = os.environ.get("DEEPSHIELD_DEVICE", "auto").strip().lower()
if DEVICE_PREFERENCE not in {"auto", "cuda", "cpu"}:
    raise ValueError("DEEPSHIELD_DEVICE must be one of: auto, cuda, cpu")

# fp16 autocast is the default on CUDA (RTX 5060 / Blackwell).
USE_AMP = os.environ.get("DEEPSHIELD_AMP", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
AMP_DTYPE = "float16"

# Hard ceiling for this 8 GB laptop GPU.  Inference defaults lower.
MAX_BATCH_SIZE = 32
INFERENCE_BATCH_SIZE = min(
    int(os.environ.get("DEEPSHIELD_BATCH_SIZE", "16")),
    MAX_BATCH_SIZE,
)
TRAIN_BATCH_SIZE = 32

IMAGE_SIZE = 224
NUM_WORKERS = 4


def get_device() -> str:
    """Return ``"cuda"`` or ``"cpu"`` according to preference and availability."""
    if DEVICE_PREFERENCE == "cpu":
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if DEVICE_PREFERENCE == "cuda":
        raise RuntimeError(
            "DEEPSHIELD_DEVICE=cuda but torch.cuda.is_available() is False. "
            "Install a CUDA 12.8+ PyTorch wheel (see requirements.txt)."
        )
    return "cpu"


def amp_context(device: str | None = None) -> Any:
    """Return an autocast context for CUDA fp16, else a null context."""
    if not USE_AMP:
        return contextlib.nullcontext()
    import torch

    active = device or get_device()
    if active == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def cuda_is_available() -> bool:
    """True when PyTorch can see a CUDA device."""
    import torch

    return bool(torch.cuda.is_available())


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
BASELINE_CHECKPOINT = Path(
    os.environ.get(
        "DEEPSHIELD_BASELINE_CHECKPOINT",
        MODELS_DIR / "efficientnet_b0_baseline.pt",
    )
).expanduser()
FINETUNED_CHECKPOINT = Path(
    os.environ.get(
        "DEEPSHIELD_FINETUNED_CHECKPOINT",
        MODELS_DIR / "efficientnet_b0_finetuned.pt",
    )
).expanduser()
HYBRID_CHECKPOINT = Path(
    os.environ.get(
        "DEEPSHIELD_HYBRID_CHECKPOINT",
        MODELS_DIR / "efficientnet_b0_hybrid.pt",
    )
).expanduser()

MODEL_REGISTRY: dict[str, Path] = {
    "baseline_b0": BASELINE_CHECKPOINT,
    "finetuned": FINETUNED_CHECKPOINT,
    "hybrid": HYBRID_CHECKPOINT,
    # Trained checkpoints, one per preprocessing variant.
    "stage1": MODELS_DIR / "efficientnet_b0_stage1.pt",
    "finetuned_letterbox": MODELS_DIR / "efficientnet_b0_finetuned_letterbox.pt",
    "finetuned_nativecrop": MODELS_DIR / "efficientnet_b0_finetuned_nativecrop.pt",
    "finetuned_squash224": MODELS_DIR / "efficientnet_b0_finetuned_squash224.pt",
    "finetuned_square224": MODELS_DIR / "efficientnet_b0_finetuned_square224.pt",
}

# Branch B is selected by measured external-set results in Phase 2; the
# identifier is intentionally empty until a candidate is verified.
AI_DETECTOR_MODEL_ID = os.environ.get("DEEPSHIELD_AI_DETECTOR", "").strip()
AI_DETECTOR_CACHE_DIR = MODELS_DIR / "hf"

# Label convention: index 1 == FAKE for two-logit models.
FAKE_INDEX = 1
NUM_CLASSES = 2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# ---------------------------------------------------------------------------
# Face detection: OpenCV YuNet (required, integrity-checked)
# ---------------------------------------------------------------------------
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_PATH = Path(os.environ.get("DEEPSHIELD_YUNET_PATH", MODELS_DIR / YUNET_FILENAME)).expanduser()
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_SCORE_THRESHOLD = 0.60
YUNET_NMS_THRESHOLD = 0.30
YUNET_TOP_K = 5000
YUNET_MIN_FACE_PX = 24
FACE_CROP_MARGIN = 0.25

# ---------------------------------------------------------------------------
# Verdict / fusion thresholds (tuned on validation in Phase 2)
# ---------------------------------------------------------------------------
FAKE_THRESHOLD = 0.50
UNCERTAIN_BAND_LOW = 0.46
UNCERTAIN_BAND_HIGH = 0.54
HIGH_CONFIDENCE = 0.85

#: Fusion weights.  While the face branch is untrained these stay at
#: "branch B decides" (face weight 0).  They are NOT tuned and NOT claimed:
#: ``training/tune_fusion.py`` refuses to run until the face branch exists.
FACE_BRANCH_WEIGHT = 0.60
AI_BRANCH_WEIGHT = 0.40
FUSION_NO_FACE_AI_WEIGHT = 1.0

#: External generators that are NOT part of the original Synthbuster release.
#: They are evaluated as a separate "bonus" slice and are excluded from the
#: headline external numbers.
EXTERNAL_BONUS_GENERATORS = frozenset(
    {
        "flux_1_dev",
        "flux_1_schnell",
        "imagen_3",
        "stable_diffusion_3",
    }
)

#: Slice names used in manifests and evaluation reports.
SLICE_BENCHMARK = "benchmark"
SLICE_OFFICIAL = "synthbuster"
SLICE_BONUS = "bonus"
SLICE_REAL = "real"

#: Whether branch A is a *face* model.  It stays False until the
#: FaceForensics++ face-swap model exists; until then the fusion must use the
#: AI-image branch alone instead of pretending a whole-image classifier can
#: judge a face crop.
FACE_BRANCH_READY = os.environ.get("DEEPSHIELD_FACE_BRANCH_READY", "1").strip() not in {
    "0",
    "false",
    "no",
    "off",
}

#: Tuned fusion settings (weights, threshold, uncertain band).  Written by
#: ``training/tune_fusion.py`` using the validation split only.
FUSION_CONFIG_PATH = Path(
    os.environ.get("DEEPSHIELD_FUSION_CONFIG", MODELS_DIR / "fusion_config.json")
).expanduser()


def load_fusion_config() -> dict[str, float]:
    """Return the tuned fusion settings, or the defaults when absent.

    The file is produced by :mod:`deepshield.training.tune_fusion`, which only
    ever looks at the validation split.
    """
    defaults: dict[str, float] = {
        "face_weight": FACE_BRANCH_WEIGHT,
        "ai_weight": AI_BRANCH_WEIGHT,
        "threshold": FAKE_THRESHOLD,
        "uncertain_low": UNCERTAIN_BAND_LOW,
        "uncertain_high": UNCERTAIN_BAND_HIGH,
    }
    if not FUSION_CONFIG_PATH.is_file():
        return defaults
    try:
        import json

        payload = json.loads(FUSION_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Unreadable fusion config at %s; using defaults", FUSION_CONFIG_PATH)
        return defaults
    settings = dict(defaults)
    for key in defaults:
        if key in payload:
            try:
                settings[key] = float(payload[key])
            except (TypeError, ValueError):
                continue
    return settings

VERDICT_REAL = "REAL"
VERDICT_AI = "LIKELY AI-GENERATED"
VERDICT_DEEPFAKE = "DEEPFAKE"
VERDICT_UNCERTAIN = "UNCERTAIN"
VERDICTS = (VERDICT_REAL, VERDICT_AI, VERDICT_DEEPFAKE, VERDICT_UNCERTAIN)

# ---------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------
VIDEO_SAMPLE_FPS = float(os.environ.get("DEEPSHIELD_VIDEO_FPS", "1.0"))
VIDEO_MAX_SECONDS = 120.0
VIDEO_MAX_FRAMES = 300
VIDEO_MAX_BYTES = 200 * 1024 * 1024
VIDEO_TOP_K = 5
VIDEO_TEMPORAL_MIN_FRAMES = 3
VIDEO_TEMPORAL_STD_THRESHOLD = 0.20

# ---------------------------------------------------------------------------
# Uploads / auth / logging
# ---------------------------------------------------------------------------
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_VIDEO_BYTES = VIDEO_MAX_BYTES
ALLOWED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

BCRYPT_ROUNDS = 12
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_BYTES = 72  # bcrypt hard limit
MIN_USERNAME_LENGTH = 3
MAX_USERNAME_LENGTH = 32
SESSION_TIMEOUT_MINUTES = 60
DEFAULT_ADMIN_USERNAME = "admin"

LOG_LEVEL = os.environ.get("DEEPSHIELD_LOG_LEVEL", "INFO").upper()

# ---------------------------------------------------------------------------
# Small helpers used by tests and the doctor
# ---------------------------------------------------------------------------
def iter_runtime_dirs() -> Iterator[Path]:
    """Yield directories that must be writable at runtime."""
    yield DATA_DIR
    yield MODELS_DIR
    yield LOG_DIR
    yield UPLOAD_DIR
    yield REPORT_DIR
    yield EVAL_RESULTS_DIR
