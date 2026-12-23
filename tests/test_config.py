"""Configuration contract tests."""

from __future__ import annotations

from pathlib import Path

from deepshield import config


def test_batch_ceiling_for_8gb_gpu() -> None:
    assert config.MAX_BATCH_SIZE == 32
    assert config.INFERENCE_BATCH_SIZE <= config.MAX_BATCH_SIZE
    assert config.TRAIN_BATCH_SIZE <= config.MAX_BATCH_SIZE


def test_fp16_autocast_is_default() -> None:
    assert config.USE_AMP is True
    assert config.AMP_DTYPE == "float16"


def test_yunet_pin_is_sha256() -> None:
    assert len(config.YUNET_SHA256) == 64
    assert all(character in "0123456789abcdef" for character in config.YUNET_SHA256)


def test_paths_stay_inside_project() -> None:
    assert config.DATA_DIR == config.DEEPSHIELD_DIR / "data"
    assert config.MODELS_DIR == config.DEEPSHIELD_DIR / "models"
    assert config.EVAL_RESULTS_DIR == config.DEEPSHIELD_DIR / "eval" / "results"


def test_verdict_vocabulary() -> None:
    assert set(config.VERDICTS) == {
        "REAL",
        "LIKELY AI-GENERATED",
        "DEEPFAKE",
        "UNCERTAIN",
    }


def test_video_limits_are_laptop_safe() -> None:
    assert 0 < config.VIDEO_SAMPLE_FPS <= 10
    assert config.VIDEO_MAX_FRAMES <= 1000
    assert config.VIDEO_MAX_BYTES <= 1024 * 1024 * 1024


def test_tool_resolution_uses_path() -> None:
    path = config.resolve_tool("ffmpeg")
    if path is not None:
        assert Path(path).is_file()
