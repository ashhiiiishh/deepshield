"""Regression tests for the branch-B detector label mapping.

These guard the classic "label flip" failure: if the fake class index is
wrong, every reported metric is silently inverted.
"""

from __future__ import annotations

import json

import pytest

from deepshield.core.ai_detectors import DETECTORS
from deepshield.scripts.detector_sanity import empirical_fake_index


def test_empirical_fake_index_keeps_declared_index_when_auc_above_chance() -> None:
    assert empirical_fake_index(0, 0.585) == 0
    assert empirical_fake_index(1, 0.72) == 1


def test_empirical_fake_index_detects_a_genuine_flip() -> None:
    # AUC 0.2 on the declared index means the model is anti-correlated.
    assert empirical_fake_index(0, 0.2) == 1
    assert empirical_fake_index(1, 0.31) == 0


def test_empirical_fake_index_is_safe_at_chance_and_nan() -> None:
    assert empirical_fake_index(0, 0.5) == 0
    assert empirical_fake_index(1, float("nan")) == 1


def test_all_registered_detectors_declare_a_single_fake_label() -> None:
    for key, spec in DETECTORS.items():
        assert spec.fake_labels, f"{key} declares no fake label"
        assert all(label.islower() for label in spec.fake_labels)


def test_latest_detector_sanity_report_agrees_with_the_declared_index() -> None:
    from deepshield.config import EVAL_RESULTS_DIR

    reports = sorted(EVAL_RESULTS_DIR.glob("detector_sanity_*.json"))
    if not reports:
        pytest.skip("no detector sanity report available")
    payload = json.loads(reports[-1].read_text(encoding="utf-8"))
    for key, entry in payload.get("detectors", {}).items():
        assert entry["index_agrees_with_empirics"], f"{key}: label index mismatch"
        assert entry["separation_ok"], f"{key}: fake and real scores do not separate"
