"""End-to-end integration test of the Phase 2 pipeline.

Runs the real command-line tools against a small synthetic dataset in a
temporary data directory:

prepare_data -> leakage_check -> probes -> train -> evaluate

This proves the whole chain works (and that the CLI flags line up) before the
real datasets are downloaded.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "deepshield"


def _run(args: list[str], data_dir: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["DEEPSHIELD_DATA_DIR"] = str(data_dir)
    env["DEEPSHIELD_MODELS_DIR"] = str(data_dir / "models")
    env["DEEPSHIELD_DB_PATH"] = str(data_dir / "deepshield.db")
    # Keep synthetic-run artefacts out of the committed eval/results folder:
    # only real evaluation runs may live there.
    env["DEEPSHIELD_EVAL_DIR"] = str(data_dir / "eval")
    # The synthetic fixture is tiny, so the AUC estimate is noisy: the probe
    # tolerance is relaxed here only.  Real runs keep the 0.10 default.
    env["DEEPSHIELD_PROBE_CHANCE_TOLERANCE"] = "0.20"
    env["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=900,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"command failed: {' '.join(args)}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def _build_synthetic_dataset(data_dir: Path, per_class: int = 12) -> None:
    """Create a tiny GenImage-shaped dataset with two generators.

    Both classes are generated with the same entropy and the same encoder, so
    the *format* probe stays near chance: the fixture must not smuggle in a
    container shortcut that the real pipeline is designed to catch.
    """
    rng = np.random.default_rng(7)
    for generator in ("midjourney", "stable_diffusion_1_4"):
        for split in ("train", "val"):
            for label in ("ai", "nature"):
                folder = (
                    data_dir
                    / "raw"
                    / "tiny-genimage"
                    / "extracted"
                    / generator
                    / split
                    / label
                )
                folder.mkdir(parents=True, exist_ok=True)
                for index in range(per_class):
                    size = 96
                    image = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
                    if label == "ai":
                        # Pixel content differs (a rolled copy), but the byte
                        # distribution is identical, so the encoded file size
                        # stays statistically the same for both classes.
                        image = np.roll(image, 5, axis=1)
                    Image.fromarray(image).save(folder / f"{index:04d}.png")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    data_dir = tmp_path_factory.mktemp("deepshield_data")
    _build_synthetic_dataset(data_dir)
    _run(["-m", "deepshield.training.prepare_data", "--dataset", "tiny-genimage"], data_dir)
    return data_dir, data_dir / "manifests" / "letterbox"


def test_prepare_data_writes_manifest_and_images(prepared: tuple[Path, Path]) -> None:
    data_dir, manifest_dir = prepared
    manifests = sorted(manifest_dir.glob("*.csv"))
    assert manifests, "no manifest written"

    rows = manifests[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) > 1
    header = rows[0].split(",")
    for column in ("source_sha256", "split", "label", "generator", "orig_megapixels"):
        assert column in header

    processed = list((data_dir / "processed" / "letterbox").rglob("*.jpg"))
    assert processed, "no normalized images written"
    with Image.open(processed[0]) as image:
        assert image.size == (224, 224)
        assert image.format == "JPEG"


def test_leakage_check_passes_on_the_synthetic_data(prepared: tuple[Path, Path]) -> None:
    data_dir, _ = prepared
    result = _run(["-m", "deepshield.training.leakage_check", "--variant", "letterbox"], data_dir)
    assert "LEAKAGE CHECK PASSED" in result.stdout


def test_format_probe_is_near_chance(prepared: tuple[Path, Path]) -> None:
    data_dir, _ = prepared
    result = _run(["-m", "deepshield.training.probes", "--variant", "letterbox"], data_dir)
    assert "PROBE PASSED" in result.stdout
    reports = sorted((data_dir / "eval" / "results").glob("probe_format_*.json"))
    assert reports
    payload = json.loads(reports[-1].read_text(encoding="utf-8"))
    for probe in payload["probes"]:
        deviation = probe.get("max_abs_deviation_from_chance")
        if deviation is not None:
            assert deviation <= 0.20, probe


def test_train_and_evaluate_produce_metrics(prepared: tuple[Path, Path]) -> None:
    data_dir, _ = prepared
    _run(
        [
            "-m",
            "deepshield.training.train",
            "--variant",
            "letterbox",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--workers",
            "0",
        ],
        data_dir,
    )
    checkpoint = data_dir / "models" / "efficientnet_b0_finetuned.pt"
    assert checkpoint.is_file()

    result = _run(
        [
            "-m",
            "deepshield.training.evaluate",
            "--model",
            "finetuned",
            "--variant",
            "letterbox",
            "--split",
            "val",
            "--split",
            "test_benchmark",
            "--batch-size",
            "8",
        ],
        data_dir,
    )
    results = sorted((data_dir / "eval" / "results").glob("*_finetuned_*.json"))
    assert results, "no evaluation JSON written"
    payload = json.loads(results[-1].read_text(encoding="utf-8"))
    assert payload["model"] == "finetuned"
    assert "splits" in payload
    assert payload["tuned_on"] in {"default", "fixed", "val"}
    assert "accuracy" in payload["splits"]["val"]
    assert result.returncode == 0
