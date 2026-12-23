"""Shared Streamlit helpers: auth gates, panels and metric loading.

Nothing in this module hard-codes a metric: the reliability panel reads the
measured results from ``eval/results/*.json``, so the numbers on screen are
always the ones that were actually measured.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import streamlit as st

from deepshield.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    DEFAULT_ADMIN_USERNAME,
    MAX_IMAGE_BYTES,
)
from deepshield.core import db
from deepshield.core.errors import AuthenticationError

logger = logging.getLogger(__name__)

SESSION_USER = "deepshield_user"
EVAL_RESULTS_DIR = Path(__file__).resolve().parents[1] / "eval" / "results"

VERDICT_COLORS = {
    "REAL": "#1b7f3b",
    "LIKELY AI-GENERATED": "#b3541e",
    "DEEPFAKE": "#8c1c13",
    "UNCERTAIN": "#5b5f66",
}


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
def current_user() -> dict[str, Any] | None:
    """Return the signed-in user row, if any."""
    return st.session_state.get(SESSION_USER)


def is_admin(user: dict[str, Any] | None = None) -> bool:
    """True when the signed-in user is an administrator."""
    user = user or current_user()
    return bool(user and user.get("role") == "admin")


def sign_in(user: dict[str, Any]) -> None:
    """Store the user in the session."""
    st.session_state[SESSION_USER] = user
    st.session_state["deepshield_login_at"] = datetime.now(UTC).isoformat()


def sign_out() -> None:
    """Clear the session."""
    st.session_state.pop(SESSION_USER, None)
    st.session_state.pop("deepshield_login_at", None)


def require_login(page: str = "login") -> dict[str, Any] | None:
    """Gate a page behind the login; returns the user or ``None``."""
    user = current_user()
    if user is None:
        st.warning("Please sign in to use DeepShield.")
        st.page_link(f"pages/{page}.py", label="Go to sign in", icon="🔑")
        return None
    return user


def require_admin() -> dict[str, Any] | None:
    """Gate an admin page; returns the user or ``None``."""
    user = require_login()
    if user is None:
        return None
    if not is_admin(user):
        st.error("This page is restricted to administrators.")
        return None
    return user


def bootstrap_admin_from_env() -> str | None:
    """Create the first admin from ``DEEPSHIELD_ADMIN_PASSWORD`` if unset.

    Returns a message when an admin was created, otherwise ``None``.  No
    password is ever hard-coded.
    """
    import os

    from deepshield.core import auth

    password = os.environ.get("DEEPSHIELD_ADMIN_PASSWORD", "").strip()
    if not password:
        return None
    db.init_db()
    if db.count_users() > 0:
        return None
    try:
        auth.create_user(DEFAULT_ADMIN_USERNAME, password, role="admin")
    except Exception as exc:  # pragma: no cover - only on a malformed password
        logger.warning("Could not bootstrap the admin: %s", exc)
        return None
    return (
        f"Created the administrator '{DEFAULT_ADMIN_USERNAME}' from "
        "DEEPSHIELD_ADMIN_PASSWORD. Change that password before exposing the app."
    )


def authenticate(username: str, password: str) -> dict[str, Any] | None:
    """Sign a user in, returning the user row or ``None`` on failure."""
    db.init_db()
    try:
        return auth_authenticate(username, password)
    except AuthenticationError:
        return None


def auth_authenticate(username: str, password: str) -> dict[str, Any]:
    """Thin wrapper so the UI does not import the auth module directly."""
    from deepshield.core import auth

    return auth.authenticate(username, password)


# ---------------------------------------------------------------------------
# Measured results (never hard-coded)
# ---------------------------------------------------------------------------
@dataclass
class MeasuredModel:
    """Measured performance of one model on one variant."""

    model: str
    variant: str
    benchmark_accuracy: float | None
    benchmark_auc: float | None
    external_accuracy: float | None
    external_auc: float | None
    external_recall: float | None
    external_fpr: float | None
    per_generator: dict[str, Any]
    threshold: float | None
    tuned_on: str | None
    source_file: str


@st.cache_resource(show_spinner=False)
def load_measured_results(results_dir: str | None = None) -> dict[str, MeasuredModel]:
    """Load the newest measured result per (model, variant)."""
    directory = Path(results_dir) if results_dir else EVAL_RESULTS_DIR
    best: dict[tuple[str, str], dict[str, Any]] = {}
    if not directory.is_dir():
        return {}
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or "splits" not in payload:
            continue
        model = str(payload.get("model", "?"))
        variant = str(payload.get("variant", "?"))
        key = (model, variant)
        stamp = str(payload.get("timestamp", ""))
        if key not in best or stamp > best[key].get("timestamp", ""):
            best[key] = payload

    measured: dict[str, MeasuredModel] = {}
    for (model, variant), payload in best.items():
        splits = payload.get("splits", {})
        benchmark = splits.get("test_benchmark", {})
        external = splits.get("external_test", {})
        measured[f"{model}|{variant}"] = MeasuredModel(
            model=model,
            variant=variant,
            benchmark_accuracy=benchmark.get("accuracy"),
            benchmark_auc=benchmark.get("roc_auc"),
            external_accuracy=external.get("accuracy"),
            external_auc=external.get("roc_auc"),
            external_recall=external.get("recall"),
            external_fpr=external.get("fpr"),
            per_generator=external.get("per_generator", {}),
            threshold=payload.get("threshold"),
            tuned_on=payload.get("tuned_on"),
            source_file=payload.get("_file", ""),
        )
    return measured


def measured_for(model: str, variant: str) -> MeasuredModel | None:
    """Return the measured results for one model/variant, if any."""
    return load_measured_results().get(f"{model}|{variant}")


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def render_verdict_card(
    verdict: str,
    confidence: float,
    model_name: str,
    device: str,
    processing_ms: float,
    face_status: str,
) -> None:
    """Show the headline verdict with its confidence and run information."""
    color = VERDICT_COLORS.get(verdict, VERDICT_COLORS["UNCERTAIN"])
    st.markdown(
        f"""
        <div style="border-left:6px solid {color};padding:12px 16px;border-radius:6px;
                    background:rgba(127,127,127,0.08)">
          <div style="font-size:26px;font-weight:700">{verdict}</div>
          <div style="font-size:15px;color:#555">confidence {confidence * 100:.1f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    left, middle, right = st.columns(3)
    left.metric("Model", model_name)
    middle.metric("Device", device.upper())
    right.metric("Processing", f"{processing_ms:.0f} ms")
    if face_status:
        st.caption(f"Face branch: {face_status}")


def render_reliability_panel(model_name: str, variant: str) -> None:
    """Show this model's measured benchmark vs external performance.

    The numbers come from ``eval/results/*.json``; if nothing was measured for
    the model the panel says so instead of inventing a figure.
    """
    measured = measured_for(model_name, variant)
    if measured is None:
        st.info(
            "No measured evaluation result is stored for this model yet. "
            "Reliability figures appear once an evaluation run exists in eval/results/."
        )
        return
    st.subheader("Reliability of this model (measured)")
    left, right = st.columns(2)
    with left:
        st.markdown("**Benchmark (GenImage, in-distribution)**")
        st.metric("Accuracy", _fmt(measured.benchmark_accuracy))
        st.metric("ROC AUC", _fmt(measured.benchmark_auc))
    with right:
        st.markdown("**External (Synthbuster, unseen generators)**")
        st.metric("Accuracy", _fmt(measured.external_accuracy))
        st.metric("ROC AUC", _fmt(measured.external_auc))
    st.caption(
        f"Threshold {measured.threshold} (tuned on {measured.tuned_on}); "
        f"source: eval/results/{measured.source_file}"
    )
    if measured.per_generator:
        with st.expander("External performance per generator"):
            rows = []
            for generator, entry in measured.per_generator.items():
                rows.append(
                    {
                        "generator": generator,
                        "slice": entry.get("slice", ""),
                        "overlap": entry.get("overlap_class", ""),
                        "n": entry.get("n_samples", 0),
                        "fake_recall": entry.get("fake_recall"),
                        "mean_score": entry.get("mean_fake_score"),
                    }
                )
            st.dataframe(rows, use_container_width=True)
            st.caption(
                "Generators marked as overlapping with the benchmark set are not unseen."
            )


def render_input_warnings(metadata: dict[str, Any], image_size: tuple[int, int] | None) -> None:
    """Warn about inputs that degrade the detector's reliability."""
    warnings: list[str] = []
    if image_size:
        width, height = image_size
        smallest = min(width, height)
        if smallest < 256:
            warnings.append(
                f"Small image ({width}x{height}): very low resolution weakens the "
                "high-frequency evidence the detector relies on."
            )
        elif smallest < 384:
            warnings.append(
                f"Low resolution ({width}x{height}): detection reliability drops for "
                "images below ~512 px."
            )
    size_bytes = int(metadata.get("file_size") or 0)
    if size_bytes and size_bytes < 20_000:
        warnings.append(
            "Very small file: the image is likely heavily compressed or downscaled, "
            "which the robustness tests show reduces the AUC towards chance."
        )
    compression = metadata.get("compression_hints") or []
    if any("quantization" in str(hint).lower() for hint in compression):
        warnings.append(
            "JPEG quantization tables present: the file has been re-encoded, which "
            "removes part of the frequency evidence."
        )
    if warnings:
        st.warning("Input quality warnings")
        for warning in warnings:
            st.markdown(f"- {warning}")


def render_metadata_panel(metadata: dict[str, Any]) -> None:
    """Show the metadata forensics with the supporting-evidence-only banner."""
    st.subheader("Metadata forensics")
    st.info(
        "Supporting evidence only: missing metadata is not proof of anything, and "
        "metadata alone never changes the verdict."
    )
    if not metadata:
        st.caption("No metadata could be extracted.")
        return
    columns = st.columns(2)
    with columns[0]:
        st.markdown("**EXIF**")
        st.json(metadata.get("exif") or {}, expanded=False)
        st.markdown("**XMP**")
        st.json(metadata.get("xmp") or {}, expanded=False)
    with columns[1]:
        st.markdown("**IPTC**")
        st.json(metadata.get("iptc") or {}, expanded=False)
        st.markdown("**PNG chunks**")
        st.json(metadata.get("png_text") or {}, expanded=False)
    c2pa = metadata.get("c2pa") or {}
    st.markdown("**C2PA / Content Credentials**")
    if metadata.get("c2pa_present"):
        st.json(c2pa, expanded=False)
    else:
        st.caption("No C2PA manifest present.")
    st.caption(
        f"ICC profile: {'present' if metadata.get('icc_profile_present') else 'absent'} | "
        f"metadata evidence level: {metadata.get('evidence_level', 'none')} | "
        f"tool: {metadata.get('tool_used', 'none')}"
    )
    if metadata.get("ai_indicators"):
        st.warning("AI-tool indicators found: " + "; ".join(metadata["ai_indicators"]))


def render_evidence_panel(evidence: dict[str, Any], frequency: dict[str, Any]) -> None:
    """Show the combined evidence summary."""
    st.subheader("Evidence summary")
    columns = st.columns(4)
    columns[0].metric("ML confidence", f"{float(evidence.get('ml_confidence', 0)) * 100:.1f}%")
    columns[1].metric("Frequency signals", _level(evidence.get("synthetic_evidence_level")))
    columns[2].metric("Metadata evidence", _level(evidence.get("metadata_evidence_level")))
    columns[3].metric("Overall", _level(evidence.get("overall_assessment")))
    st.markdown(f"**Assessment:** {evidence.get('overall_assessment', '-')}")
    rationale = evidence.get("rationale") or []
    if rationale:
        st.markdown("**Why**")
        for note in rationale:
            st.markdown(f"- {note}")
    if frequency:
        with st.expander("Frequency-domain signals (native-resolution crop)"):
            st.json(
                {
                    key: value
                    for key, value in frequency.items()
                    if key != "radial_profile"
                }
            )


def _fmt(value: float | None) -> str:
    """Format a metric for display."""
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _level(value: Any) -> str:
    """Format an evidence level for display."""
    if not value:
        return "n/a"
    text = str(value).replace("_", " ")
    return text[:1].upper() + text[1:]


def validate_upload(name: str, size_bytes: int) -> str | None:
    """Return an error message for an unacceptable upload, else ``None``."""
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_IMAGE_EXTENSIONS))
        return f"Unsupported file type '{suffix or 'unknown'}'. Allowed: {allowed}"
    if size_bytes <= 0:
        return "The uploaded file is empty."
    if size_bytes > MAX_IMAGE_BYTES:
        return (
            f"File is too large ({size_bytes / 2**20:.1f} MiB). "
            f"The limit is {MAX_IMAGE_BYTES / 2**20:.0f} MiB."
        )
    return None
