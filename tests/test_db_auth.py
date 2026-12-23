"""SQLite and authentication tests (isolated temp database)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from deepshield.core import auth, db
from deepshield.core.errors import AuthenticationError, AuthorizationError, UserExistsError


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "test.db"
    db.init_db(path)
    return path


def test_create_and_authenticate(db_path: Path) -> None:
    user_id = auth.create_user("alice", "correct-horse", db_path=db_path)
    assert user_id > 0
    user = auth.authenticate("alice", "correct-horse", db_path=db_path)
    assert user["username"] == "alice"
    assert user["role"] == "user"
    assert user["last_login"] is not None


def test_wrong_password_fails(db_path: Path) -> None:
    auth.create_user("alice", "correct-horse", db_path=db_path)
    with pytest.raises(AuthenticationError):
        auth.authenticate("alice", "wrong", db_path=db_path)


def test_duplicate_username_case_insensitive(db_path: Path) -> None:
    auth.create_user("Alice", "correct-horse", db_path=db_path)
    with pytest.raises(UserExistsError):
        auth.create_user("alice", "another-pass", db_path=db_path)


def test_disabled_account_cannot_login(db_path: Path) -> None:
    user_id = auth.create_user("alice", "correct-horse", db_path=db_path)
    db.set_user_active(user_id, False, db_path=db_path)
    with pytest.raises(AuthenticationError):
        auth.authenticate("alice", "correct-horse", db_path=db_path)


def test_admin_role_helpers(db_path: Path) -> None:
    user_id = auth.create_user("root", "correct-horse", role="admin", db_path=db_path)
    user = db.get_user_by_id(user_id, db_path=db_path)
    assert user is not None
    auth.require_admin(user)
    db.set_user_role(user_id, "user", db_path=db_path)
    with pytest.raises(AuthorizationError):
        auth.require_admin(db.get_user_by_id(user_id, db_path=db_path))


def test_username_validation(db_path: Path) -> None:
    with pytest.raises(ValueError):
        auth.create_user("x", "correct-horse", db_path=db_path)
    with pytest.raises(ValueError):
        auth.create_user("bad name", "correct-horse", db_path=db_path)


def test_bcrypt_72_byte_limit(db_path: Path) -> None:
    with pytest.raises(ValueError):
        auth.create_user("alice", "a" * 73, db_path=db_path)


def test_scan_history_roundtrip(db_path: Path) -> None:
    user_id = auth.create_user("alice", "correct-horse", db_path=db_path)
    scan_id = db.record_scan(
        user_id=user_id,
        filename="sample.jpg",
        media_type="image",
        verdict="DEEPFAKE",
        confidence=0.93,
        model_used="finetuned",
        device="cuda",
        processing_ms=41.5,
        metadata={"Make": "Canon"},
        evidence={"summary": "face manipulation"},
        db_path=db_path,
    )
    assert scan_id > 0
    scan = db.get_scan(scan_id, user_id=user_id, db_path=db_path)
    assert scan is not None
    assert scan["verdict"] == "DEEPFAKE"
    assert scan["metadata_json"] == '{"Make": "Canon"}'
    assert db.count_scans(user_id=user_id, db_path=db_path) == 1
    stats = db.dashboard_stats(user_id=user_id, db_path=db_path)
    assert stats["total"] == 1
    assert stats["by_verdict"]["DEEPFAKE"] == 1


def test_scan_rejects_bad_verdict(db_path: Path) -> None:
    with pytest.raises(ValueError):
        db.record_scan(
            user_id=None,
            filename="x.jpg",
            media_type="image",
            verdict="FAKE",
            confidence=0.5,
            model_used="m",
            device="cpu",
            processing_ms=1.0,
            db_path=db_path,
        )


def test_parameterized_username_lookup(db_path: Path) -> None:
    auth.create_user("alice", "correct-horse", db_path=db_path)
    assert db.get_user_by_username("' OR 1=1 --", db_path=db_path) is None
    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    assert count == 1


def test_eval_result_upsert(db_path: Path) -> None:
    db.save_eval_result(
        "run-1", "baseline_b0", "benchmark", {"accuracy": 0.8}, db_path=db_path
    )
    db.save_eval_result(
        "run-1", "baseline_b0", "benchmark", {"accuracy": 0.9}, db_path=db_path
    )
    rows = db.list_eval_results(db_path=db_path)
    assert len(rows) == 1
    assert '"accuracy": 0.9' in rows[0]["metrics_json"]


def test_bootstrap_admin_only_once(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSHIELD_ADMIN_PASSWORD", "bootstrap-pass")
    first = auth.bootstrap_admin(db_path=db_path)
    assert first is not None and first.username == "admin"
    second = auth.bootstrap_admin(db_path=db_path)
    assert second is None
