"""Tests for the Streamlit-free UI logic (no GPU, no Streamlit needed)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from deepshield.core import db
from deepshield.webapp import logic


def _eval_payload(model: str, variant: str, auc: float, ts: str) -> dict:
    return {
        "run_id": "r1",
        "timestamp": ts,
        "model": model,
        "variant": variant,
        "device": "cuda",
        "tuned_on": "val",
        "splits": {
            "val": {
                "n_samples": 10,
                "accuracy": 0.8,
                "roc_auc": auc,
                "precision": 0.8,
                "recall": 0.8,
                "f1": 0.8,
                "fpr": 0.2,
                "threshold": 0.5,
                "per_generator": {
                    "adm": {
                        "n_samples": 5,
                        "fake_recall": 0.4,
                        "accuracy": 0.4,
                        "mean_fake_score": 0.3,
                        "overlap_class": "",
                        "slice": "benchmark",
                    }
                },
            }
        },
    }


@pytest.fixture()
def results_dir(tmp_path, monkeypatch):
    directory = tmp_path / "results"
    directory.mkdir()
    monkeypatch.setattr(logic, "EVAL_RESULTS_DIR", directory)
    return directory


def test_reliability_picks_newest_matching_run(results_dir):
    (results_dir / "old.json").write_text(
        json.dumps(_eval_payload("swin_smogy", "canonical224", 0.9, "2026-01-01"))
    )
    (results_dir / "new.json").write_text(
        json.dumps(_eval_payload("swin_smogy", "canonical224", 0.57, "2026-02-01"))
    )
    (results_dir / "other.json").write_text(
        json.dumps(_eval_payload("swin_smogy", "letterbox", 0.99, "2026-03-01"))
    )
    summary = logic.reliability_summary("swin_smogy")
    assert summary["available"]
    assert summary["source_file"] == "new.json"
    assert summary["variant"] == "canonical224"
    assert summary["warning"] and "0.57" in summary["warning"]


def test_reliability_missing_model_is_flagged_not_invented(results_dir):
    summary = logic.reliability_summary("finetuned")
    assert summary["available"] is False
    assert summary["rows"] == []
    assert "unvalidated" in summary["warning"]


def test_good_model_has_no_weak_warning(results_dir):
    (results_dir / "ok.json").write_text(
        json.dumps(_eval_payload("finetuned", "canonical224", 0.88, "2026-02-01"))
    )
    assert logic.reliability_summary("finetuned")["warning"] is None


def test_broken_and_foreign_json_are_ignored(results_dir):
    (results_dir / "bad.json").write_text("{not json")
    (results_dir / "probe.json").write_text(json.dumps({"auc": 0.5}))
    assert logic.list_eval_files() == []


def test_generator_rows(results_dir):
    payload = _eval_payload("finetuned", "canonical224", 0.8, "2026-02-01")
    rows = logic.generator_rows(payload, "val")
    assert rows[0]["generator"] == "adm"
    assert rows[0]["fake_recall"] == 0.4


def test_validate_upload(monkeypatch):
    assert logic.validate_upload("a.JPG", b"x") == ".jpg"
    with pytest.raises(logic.UploadError):
        logic.validate_upload("a.exe", b"x")
    with pytest.raises(logic.UploadError):
        logic.validate_upload("a.png", b"")
    monkeypatch.setattr(logic, "MAX_IMAGE_BYTES", 4)
    with pytest.raises(logic.UploadError):
        logic.validate_upload("a.png", b"12345")


def test_input_warnings():
    assert logic.input_warnings(1024, 1024, 500_000, ".png") == []
    assert any("Small image" in w for w in logic.input_warnings(200, 200, 50_000, ".png"))
    assert any("compressed" in w for w in logic.input_warnings(1000, 1000, 1000, ".jpg"))


def test_csv_blocks_formula_injection():
    text = logic.to_csv([{"filename": "=HYPERLINK(1)", "n": 1}])
    assert "'=HYPERLINK(1)" in text
    assert logic.to_csv([]) == ""


def _fake_analysis(verdict="LIKELY AI-GENERATED", confidence=0.9):
    payload = {
        "path": "/tmp/secret/internal.png",
        "verdict": verdict,
        "confidence": confidence,
        "evidence": {"verdict": verdict},
        "metadata": {"evidence_level": "none"},
        "performance": {"device": "cpu", "processing_ms": 12.0},
    }
    return SimpleNamespace(as_dict=lambda: dict(payload))


def test_run_image_scan_logs_and_deletes_upload(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    monkeypatch.setattr(logic, "UPLOAD_DIR", uploads)
    database = tmp_path / "t.db"
    db.init_db(database)
    seen = {}

    def fake_analyze(path, **kwargs):
        seen["path"] = path
        seen["exists_during_scan"] = path.exists()
        seen["kwargs"] = kwargs
        return _fake_analysis()

    result = logic.run_image_scan(
        user=None,
        filename="photo.png",
        data=b"abc",
        detector_key="swin_smogy",
        analyze=fake_analyze,
        db_path=database,
    )
    assert seen["exists_during_scan"] is True
    assert not seen["path"].exists(), "upload must be deleted after the scan"
    assert seen["kwargs"] == {"branch_b_model": "swin_smogy"}
    assert result["path"] == "photo.png", "internal temp path must not leak"
    assert result["scan_id"] > 0
    rows = db.list_scans(db_path=database)
    assert rows[0]["verdict"] == "LIKELY AI-GENERATED"
    assert rows[0]["model_used"] == "swin_smogy"
    assert rows[0]["file_sha256"] == result["file_sha256"]


def test_run_image_scan_deletes_upload_when_analysis_fails(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    monkeypatch.setattr(logic, "UPLOAD_DIR", uploads)
    database = tmp_path / "t.db"
    db.init_db(database)

    def boom(path, **kwargs):
        raise RuntimeError("model exploded")

    with pytest.raises(RuntimeError):
        logic.run_image_scan(
            user=None,
            filename="x.jpg",
            data=b"abc",
            detector_key="swin_smogy",
            analyze=boom,
            db_path=database,
        )
    assert list(uploads.glob("*")) == []
    assert db.count_scans(db_path=database) == 0


def test_run_image_scan_rejects_bad_type_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(logic, "UPLOAD_DIR", tmp_path / "uploads")
    with pytest.raises(logic.UploadError):
        logic.run_image_scan(
            user=None, filename="x.exe", data=b"abc", detector_key="swin_smogy",
            analyze=lambda *a, **k: None,
        )
    assert not (tmp_path / "uploads").exists()


def test_history_rows_filter(tmp_path):
    database = tmp_path / "h.db"
    db.init_db(database)
    for verdict in ("REAL", "UNCERTAIN", "REAL"):
        db.record_scan(
            user_id=None, filename="f.png", media_type="image", verdict=verdict,
            confidence=0.7, model_used="m", device="cpu", processing_ms=1.0,
            db_path=database,
        )
    assert len(logic.history_rows(None, db_path=database)) == 3
    assert len(logic.history_rows(None, "REAL", db_path=database)) == 2
    assert len(logic.history_rows(None, "All", db_path=database)) == 3


def test_available_models_hides_weak_baselines_by_default(tmp_path, monkeypatch):
    import sys

    checkpoint = tmp_path / "ft.pt"
    checkpoint.write_bytes(b"x")
    monkeypatch.setattr(logic, "MODEL_REGISTRY", {"finetuned": checkpoint})
    fake = SimpleNamespace(_finetuned_whole_image_score=lambda image: (0.5, "ok"))
    monkeypatch.setitem(sys.modules, "deepshield.core.image_detector", fake)
    import deepshield.core as core

    monkeypatch.setattr(core, "image_detector", fake, raising=False)

    default = logic.available_models()
    assert list(default) == ["finetuned", "siglip_ai_human"]
    everything = logic.available_models(include_baselines=True)
    assert list(everything) == [
        "finetuned", "siglip_ai_human", "swin_smogy", "swin_umm",
    ]
    checkpoint.unlink()
    assert "finetuned" not in logic.available_models()
