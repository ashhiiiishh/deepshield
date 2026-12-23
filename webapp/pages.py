"""Streamlit pages for DeepShield (image UI).

All non-UI work lives in :mod:`deepshield.webapp.logic`.  This module only
renders and wires session state.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st

from deepshield.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    FACE_BRANCH_READY,
    MAX_VIDEO_BYTES,
    SESSION_TIMEOUT_MINUTES,
    VERDICT_AI,
    VERDICT_DEEPFAKE,
    VERDICT_REAL,
    VERDICTS,
    get_device,
)
from deepshield.core import auth, db
from deepshield.core.errors import AuthenticationError, UserExistsError
from deepshield.webapp import logic

logger = logging.getLogger(__name__)

PAGES_USER = ("Scan Image", "Scan Video", "History", "Dashboard")
PAGES_ADMIN = (*PAGES_USER, "Admin")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _fmt(value: Any, digits: int = 3) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return "-" if value in (None, "") else str(value)


def _pretty_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: _fmt(val) if isinstance(val, float) else val for key, val in row.items()}
        for row in rows
    ]


@st.cache_resource
def _bootstrap() -> dict[str, Any]:
    """Create the DB and the first admin once per server process."""
    db.init_db()
    info: dict[str, Any] = {"first_run": False}
    result = auth.bootstrap_admin()
    if result is not None:
        info["first_run"] = True
        # Never put the generated password in the browser; the operator sees it here.
        message = f"[DeepShield] Admin account '{result.username}' created."
        if result.generated:
            message += f" Generated password (shown once): {result.password}"
        sys.stdout.write(message + "\n")
        sys.stdout.flush()
    try:
        info["device"] = get_device()
    except Exception as exc:  # no torch / CUDA problem should not stop the UI
        info["device"] = f"unavailable ({exc})"
    return info


def _current_user() -> dict[str, Any] | None:
    user = st.session_state.get("user")
    if user is None:
        return None
    idle = time.time() - float(st.session_state.get("last_active", 0.0))
    if idle > SESSION_TIMEOUT_MINUTES * 60:
        _logout("Session expired. Please log in again.")
        return None
    st.session_state["last_active"] = time.time()
    return user


def _logout(message: str | None = None) -> None:
    user = st.session_state.get("user")
    if user:
        db.audit("logout", user_id=int(user["id"]))
    for key in ("user", "last_active", "last_result", "page"):
        st.session_state.pop(key, None)
    if message:
        st.session_state["flash"] = message


# ---------------------------------------------------------------------------
# Auth page
# ---------------------------------------------------------------------------
def _login_page(info: dict[str, Any]) -> None:
    st.title("🛡️ DeepShield")
    st.caption("AI-powered deepfake and synthetic media forensics")
    flash = st.session_state.pop("flash", None)
    if flash:
        st.info(flash)
    if info.get("first_run"):
        st.info(
            "First run: an admin account was created. Its password was printed in the "
            "terminal (or set DEEPSHIELD_ADMIN_PASSWORD before starting)."
        )

    login_tab, register_tab = st.tabs(["Log in", "Register"])
    with login_tab, st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary"):
            try:
                user = auth.authenticate(username, password)
            except AuthenticationError as exc:
                st.error(str(exc))
            else:
                user.pop("password_hash", None)
                st.session_state["user"] = user
                st.session_state["last_active"] = time.time()
                st.rerun()
    with register_tab, st.form("register_form"):
        new_user = st.text_input("Choose a username")
        new_pass = st.text_input("Choose a password", type="password")
        confirm = st.text_input("Confirm password", type="password")
        if st.form_submit_button("Create account"):
            if new_pass != confirm:
                st.error("Passwords do not match.")
            else:
                try:
                    auth.create_user(new_user, new_pass, role="user")
                except (ValueError, UserExistsError) as exc:
                    st.error(str(exc))
                else:
                    st.success("Account created. You can log in now.")


# ---------------------------------------------------------------------------
# Scan page
# ---------------------------------------------------------------------------
def _verdict_banner(verdict: str, confidence: float) -> None:
    text = f"**{verdict}** · confidence {confidence:.0%}"
    if verdict == VERDICT_REAL:
        st.success(text)
    elif verdict in (VERDICT_AI, VERDICT_DEEPFAKE):
        st.error(text)
    else:
        st.warning(text)
    st.caption(
        "A probabilistic estimate from a model with measured limits, not proof. "
        "See the Reliability tab before relying on it."
    )


def _render_result(result: dict[str, Any], detector_key: str, preview: bytes | None) -> None:
    evidence = result.get("evidence", {})
    performance = result.get("performance", {})
    branches = result.get("branches", {})

    left, right = st.columns([1, 2])
    with left:
        if preview:
            import io

            from PIL import Image, ImageOps
            st.image(ImageOps.exif_transpose(Image.open(io.BytesIO(preview))), caption=result.get("path", ""))  # noqa: E501
    with right:
        _verdict_banner(
            str(result.get("verdict", "UNCERTAIN")), float(result.get("confidence", 0.0))
        )
        cols = st.columns(4)
        cols[0].metric("Device", str(performance.get("device", "-")).upper())
        cols[1].metric("Processing", f"{performance.get('processing_ms', 0.0):.0f} ms")
        size = performance.get("image_size") or ["-", "-"]
        cols[2].metric("Image size", f"{size[0]}x{size[1]}")
        cols[3].metric("Faces found", str(performance.get("faces_detected", 0)))
        branch_a = branches.get("branch_a", {})
        branch_b = branches.get("branch_b", {})
        if not FACE_BRANCH_READY:
            st.info(
                "Face-manipulation (face-swap) branch: **not trained** - pending "
                "FaceForensics++ dataset access. It does not influence this verdict."
            )
        else:
            st.info(f"Face branch: {branch_a.get('status', '-')}")
        st.caption(
            f"Model used: **{detector_key}** (status: {branch_b.get('status', '-')}) · "
            f"scan #{result.get('scan_id')} saved to history"
        )

    evidence_tab, reliability_tab, metadata_tab, signals_tab = st.tabs(
        ["Evidence summary", "Reliability", "Metadata", "Signals & raw"]
    )

    with evidence_tab:
        st.markdown(f"**Overall assessment:** {evidence.get('overall_assessment', '-')}")
        cols = st.columns(3)
        cols[0].metric("ML fake probability", _fmt(evidence.get("ml_confidence")))
        cols[1].metric("Metadata evidence", str(evidence.get("metadata_evidence_level", "-")))
        cols[2].metric("Decision threshold", _fmt(evidence.get("threshold"), 2))
        band = evidence.get("uncertain_band") or []
        if len(band) == 2:
            st.caption(f"Scores in [{band[0]:.2f}, {band[1]:.2f}) are reported as UNCERTAIN.")
        for line in evidence.get("rationale", []):
            st.markdown(f"- {line}")

    with reliability_tab:
        _render_reliability(result, detector_key)

    with metadata_tab:
        _render_metadata(result.get("metadata", {}))

    with signals_tab:
        st.markdown("**Frequency-domain signals** (descriptive, not scored)")
        st.json(result.get("frequency", {}), expanded=False)
        st.markdown("**Face detections**")
        st.json(result.get("faces", []), expanded=False)
        st.markdown("**Full result**")
        st.json({k: v for k, v in result.items() if k != "metadata"}, expanded=False)


def _render_reliability(result: dict[str, Any], detector_key: str) -> None:
    size = (result.get("performance") or {}).get("image_size") or [0, 0]
    meta = result.get("metadata") or {}
    suffix = Path(str(result.get("path", ""))).suffix
    for warning in logic.input_warnings(
        int(size[0] or 0), int(size[1] or 0), int(meta.get("file_size") or 0), suffix
    ):
        st.warning(warning)

    summary = logic.reliability_summary(detector_key)
    if summary["warning"]:
        st.warning(summary["warning"])
    if not summary["available"]:
        return
    st.markdown(
        f"**Measured performance of `{detector_key}`** "
        f"(variant `{summary['variant']}`, run `{summary['run_id']}`, "
        f"thresholds tuned on `{summary['tuned_on']}` only)"
    )
    st.dataframe(_pretty_rows(summary["rows"]), hide_index=True)
    st.caption(
        "These numbers were measured offline on normalized 224px datasets. They describe "
        "the model in general, not the accuracy of this single scan. Splits named "
        "'external' are unseen generators; the gap between benchmark and external is the "
        "generalization gap."
    )


def _render_metadata(meta: dict[str, Any]) -> None:
    st.caption("Supporting evidence only — missing metadata is not proof of manipulation.")
    if not meta:
        st.write("No metadata extracted.")
        return
    basic = meta.get("basic_summary") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Camera / Device", str(basic.get("camera", "Not specified")))
    c2.metric("Software", str(basic.get("software", "Not specified")))
    c3.metric("Resolution", str(basic.get("resolution", "-")))
    c4.metric("Location (GPS)", str(basic.get("location", "No GPS data")))
    if meta.get("gps_map_url"):
        st.markdown(f"📍 **[Open GPS Location in Google Maps]({meta['gps_map_url']})**")
    if meta.get("ai_indicators"):
        st.warning("AI-tool tags detected: " + "; ".join(meta["ai_indicators"]))
    with st.expander("Raw technical metadata (EXIF / XMP / C2PA)"):
        st.json({k: v for k, v in meta.items() if k != "basic_summary"}, expanded=False)


def _scan_page(user: dict[str, Any]) -> None:
    st.header("Scan an image")
    show_baselines = st.checkbox(
        "Also show weak baseline detectors (comparison only)", value=False, key="show_baselines"
    )
    models = logic.available_models(include_baselines=show_baselines)
    if st.session_state.get("model_key") not in models:
        st.session_state.pop("model_key", None)
    detector_key = st.selectbox(
        "Detection model",
        list(models),
        format_func=lambda key: models[key],
        key="model_key",
    )
    summary = logic.reliability_summary(detector_key)
    if summary["warning"]:
        st.warning(summary["warning"])
    st.caption("Two-branch detection: Branch A (face-swap) + Branch B (whole-image AI).")

    allowed = sorted(ext.lstrip(".") for ext in ALLOWED_IMAGE_EXTENSIONS)
    upload = st.file_uploader("Upload an image", type=allowed)
    if upload is not None and st.button("Analyze", type="primary"):
        data = upload.getvalue()
        with st.spinner("Analyzing (first scan loads the model)..."):
            try:
                result = logic.run_image_scan(
                    user=user, filename=upload.name, data=data, detector_key=detector_key
                )
            except logic.UploadError as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                logger.exception("Scan failed")
                st.error(f"Scan failed: {exc}")
                return
        st.session_state["last_result"] = (result, detector_key, data)

    stored = st.session_state.get("last_result")
    if stored:
        result, key, data = stored
        _render_result(result, key, data)


# ---------------------------------------------------------------------------
# History / dashboard
# ---------------------------------------------------------------------------
def _history_page(user: dict[str, Any]) -> None:
    st.header("Scan history")
    is_admin = user.get("role") == "admin"
    scope_all = is_admin and st.toggle("Show all users' scans", value=False)
    verdict = st.selectbox("Filter by verdict", ["All", *VERDICTS])
    rows = logic.history_rows(None if scope_all else int(user["id"]), verdict)
    if not rows:
        st.info("No scans yet.")
        return
    st.dataframe(_pretty_rows(rows), hide_index=True)
    st.download_button(
        "Download CSV",
        logic.to_csv(rows, logic.HISTORY_COLUMNS),
        file_name="deepshield_history.csv",
        mime="text/csv",
    )


def _dashboard_page(user: dict[str, Any]) -> None:
    import pandas as pd

    st.header("Dashboard")
    uid = None if user.get("role") == "admin" else int(user["id"])
    stats = db.dashboard_stats(uid)
    cols = st.columns(4)
    cols[0].metric("Total scans", stats["total"])
    cols[1].metric("Today", stats["today"])
    cols[2].metric("Mean confidence", f"{stats['avg_confidence']:.0%}")
    cols[3].metric("Scope", "All users" if uid is None else "Your scans")
    if stats["total"] == 0:
        st.info("No scans yet. Run one from the Scan page.")
        return
    st.subheader("Verdict distribution")
    st.bar_chart(pd.DataFrame({"scans": stats["by_verdict"]}))
    daily = db.scans_last_days(7, uid)
    if daily:
        st.subheader("Scans, last 7 days")
        st.bar_chart(pd.DataFrame(daily).set_index("day"))
    st.subheader("Recent scans")
    st.dataframe(_pretty_rows(logic.history_rows(uid, limit=10)), hide_index=True)


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------
def _admin_page(user: dict[str, Any]) -> None:
    auth.require_admin(user)
    st.header("Administration")
    usage_tab, users_tab, eval_tab, audit_tab = st.tabs(
        ["Platform usage", "Users", "Model evaluation", "Audit log"]
    )

    with usage_tab:
        stats = db.dashboard_stats(None)
        cols = st.columns(3)
        cols[0].metric("Total scans", stats["total"])
        cols[1].metric("Users", db.count_users())
        cols[2].metric("Mean confidence", f"{stats['avg_confidence']:.0%}")
        st.json(stats["by_verdict"])

    with users_tab:
        users = db.list_users()
        st.dataframe(_pretty_rows(users), hide_index=True)
        names = [u["username"] for u in users]
        with st.form("user_admin"):
            target = st.selectbox("User", names)
            action = st.selectbox("Action", ["Disable", "Enable", "Make admin", "Make user"])
            if st.form_submit_button("Apply"):
                row = db.get_user_by_username(target)
                if row is None:
                    st.error("User not found.")
                elif int(row["id"]) == int(user["id"]):
                    st.error("You cannot change your own account here.")
                else:
                    uid = int(row["id"])
                    if action == "Disable":
                        db.set_user_active(uid, False)
                    elif action == "Enable":
                        db.set_user_active(uid, True)
                    elif action == "Make admin":
                        db.set_user_role(uid, "admin")
                    else:
                        db.set_user_role(uid, "user")
                    db.audit(
                        "admin_user_change",
                        user_id=int(user["id"]),
                        detail=f"{target}:{action}",
                    )
                    st.success(f"{action} applied to {target}.")
                    st.rerun()

    with eval_tab:
        _evaluation_tab()

    with audit_tab:
        st.dataframe(_pretty_rows(db.list_audit(100)), hide_index=True)


def _evaluation_tab() -> None:
    files = logic.list_eval_files()
    if not files:
        st.info("No evaluation results found in eval/results/.")
        return
    labels = [
        f"{f.get('model')} | {f.get('variant')} | run {f.get('run_id')} | {f['_file']}"
        for f in files
    ]
    index = st.selectbox("Evaluation run", range(len(files)), format_func=lambda i: labels[i])
    payload = files[index]
    if payload.get("variant") in {"letterbox", "nativecrop"}:
        st.warning(
            f"Variant '{payload.get('variant')}' keeps a geometry/aspect-ratio shortcut: its "
            "scores are inflated by a dataset confound and are NOT accuracy. Headline "
            f"numbers use '{logic.HEADLINE_VARIANT}'."
        )
    st.caption(f"Thresholds tuned on: {payload.get('tuned_on')} · device: {payload.get('device')}")
    st.dataframe(_pretty_rows(logic.split_rows(payload)), hide_index=True)

    splits = list(payload.get("splits", {}))
    if splits:
        split = st.selectbox("Per-generator breakdown for split", splits)
        gens = logic.generator_rows(payload, split)
        if gens:
            st.dataframe(_pretty_rows(gens), hide_index=True)
            st.caption(
                "Generators marked 'overlap' also appear in the benchmark set and are not "
                "'unseen'. fake_recall is the share of that generator's fakes caught."
            )

    st.subheader("Robustness (external set)")
    robust = logic.list_robustness()
    if not robust:
        st.write("No robustness results found.")
    for item in robust:
        with st.expander(item["file"]):
            st.json(item["payload"], expanded=False)

    export = logic.eval_export_rows()
    if export:
        st.download_button(
            "Download all evaluation metrics (CSV)",
            logic.to_csv(export),
            file_name="deepshield_evaluation.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _video_page(user: dict[str, Any]) -> None:
    st.header("Scan a video")
    st.caption("DeepShield samples 1 frame per second to analyze faces and AI generator artifacts.")

    models = logic.available_models(include_baselines=False)
    detector_key = st.selectbox(
        "Detection model",
        list(models),
        format_func=lambda key: models[key],
        key="video_model_key",
    )

    allowed = sorted(ext.lstrip(".") for ext in ALLOWED_VIDEO_EXTENSIONS)
    upload = st.file_uploader("Upload a video", type=allowed)
    if upload is not None and st.button("Analyze Video", type="primary"):
        import uuid

        from deepshield.config import UPLOAD_DIR
        from deepshield.scan import scan_video

        data = upload.getvalue()
        if len(data) > MAX_VIDEO_BYTES:
            st.error(f"File too large. Limit is {MAX_VIDEO_BYTES // (1024*1024)} MB.")
            return

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        target = UPLOAD_DIR / f"{uuid.uuid4().hex}{Path(upload.name).suffix}"
        target.write_bytes(data)

        with st.spinner("Analyzing video frames (this may take a minute)..."):
            try:
                result = scan_video(
                    target,
                    branch_a_model="hybrid",
                    branch_b_model=detector_key,
                    use_metadata=True,
                    threshold=0.5
                )
                from deepshield.scan import _save_to_history
                result["path"] = upload.name
                _save_to_history(target, result, user["username"] if user else None)
                st.session_state["last_video_result"] = result
            except Exception as exc:
                st.error(f"Video scan failed: {exc}")
            finally:
                target.unlink(missing_ok=True)

    stored = st.session_state.get("last_video_result")
    if stored:
        evidence = stored.get("evidence", {})
        st.divider()
        left, right = st.columns([1, 2])
        with left:
            st.markdown("### Verdict")
            _verdict_banner(
                str(stored.get("verdict", "UNCERTAIN")), float(stored.get("confidence", 0.0))
            )
        with right:
            cols = st.columns(3)
            perf = stored.get("performance", {})
            cols[0].metric("Frames Scanned", perf.get("frames_analyzed", 0))
            cols[1].metric("Processing Time", f"{perf.get('processing_ms', 0) / 1000:.1f} s")
            cols[2].metric("Faces Found", perf.get("faces_detected", 0))

        st.markdown(f"**Overall assessment:** {evidence.get('overall_assessment', '-')}")
        for line in evidence.get("rationale", []):
            st.markdown(f"- {line}")

        st.subheader("Frame-by-Frame Breakdown")
        st.dataframe(stored.get("per_frame", []), use_container_width=True)

        st.subheader("Metadata & Location")
        _render_metadata(stored.get("metadata", {}))

def main() -> None:
    """Render the app (called from ``app.py`` on every Streamlit rerun)."""
    st.set_page_config(page_title="DeepShield", page_icon="🛡️", layout="wide")
    info = _bootstrap()
    user = _current_user()
    if user is None:
        _login_page(info)
        return

    pages = PAGES_ADMIN if user.get("role") == "admin" else PAGES_USER
    with st.sidebar:
        st.markdown(f"### 🛡️ DeepShield\nSigned in as **{user['username']}** ({user['role']})")
        page = st.radio("Navigate", pages, key="page")
        st.caption(f"Device: {str(info.get('device', '-')).upper()}")
        if st.button("Log out"):
            _logout()
            st.rerun()

    if page == "Scan Image":
        _scan_page(user)
    elif page == "Scan Video":
        _video_page(user)
    elif page == "History":
        _history_page(user)
    elif page == "Dashboard":
        _dashboard_page(user)
    else:
        _admin_page(user)
