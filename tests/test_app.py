"""AppTest smoke test: the app starts logged-out and shows the login page."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_renders_login_without_exception():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("DeepShield" in title.value for title in at.title)
    assert len(at.tabs) == 2  # Log in / Register
