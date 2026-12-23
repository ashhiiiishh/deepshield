"""Guard rails around the fusion configuration.

While the face branch is untrained no fusion weights may be tuned, saved or
claimed.  These tests fail loudly if that invariant is broken.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from deepshield.config import FACE_BRANCH_READY, FUSION_CONFIG_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_no_fusion_config_is_committed_or_saved_while_the_face_branch_is_untrained() -> None:
    if FACE_BRANCH_READY:
        return
    assert not FUSION_CONFIG_PATH.exists(), (
        f"{FUSION_CONFIG_PATH} exists although the face branch is flagged untrained; "
        "fusion weights must not be saved or claimed in that state."
    )


def test_tuner_refuses_to_run_while_the_face_branch_is_untrained(tmp_path: Path) -> None:
    if FACE_BRANCH_READY:
        return
    target = tmp_path / "fusion_config.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["DEEPSHIELD_FUSION_CONFIG"] = str(target)
    env["DEEPSHIELD_FACE_BRANCH_READY"] = "0"
    result = subprocess.run(
        [sys.executable, "-m", "deepshield.training.tune_fusion", "--variant", "letterbox"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=300,
        check=False,
    )
    assert result.returncode != 0, "the tuner must not succeed while the face branch is untrained"
    message = (result.stderr + result.stdout).lower()
    assert "face branch untrained" in message, message
    assert not target.exists(), "the tuner must not write a fusion config"


def test_default_fusion_weights_are_branch_b_only_while_the_face_branch_is_untrained() -> None:
    from deepshield.config import load_fusion_config

    settings = load_fusion_config()
    if FACE_BRANCH_READY:
        return
    assert settings["face_weight"] == 0.0
    assert settings["ai_weight"] == 1.0
