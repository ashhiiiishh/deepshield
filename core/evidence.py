"""Fusion of model scores and forensic signals into a verdict.

Decision rules
--------------
- The **ML confidence** comes from the weighted combination of branch A
  (face manipulation) and branch B (AI-generated image).  When no face is
  detected, branch A contributes nothing and branch B decides alone.
- The **UNCERTAIN band** around the decision threshold suppresses confident
  wording; a branch that is extremely confident overrides the band.
- **Metadata never decides.**  It can add a small, capped confidence nudge in
  the direction the models already point, or record that the file carries AI
  tool tags.
- **Frequency signals are descriptive.**  Without a reference distribution
  they are reported, not scored.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from deepshield.config import (
    AI_BRANCH_WEIGHT,
    FACE_BRANCH_WEIGHT,
    FAKE_THRESHOLD,
    FUSION_NO_FACE_AI_WEIGHT,
    HIGH_CONFIDENCE,
    UNCERTAIN_BAND_HIGH,
    UNCERTAIN_BAND_LOW,
    VERDICT_AI,
    VERDICT_DEEPFAKE,
    VERDICT_REAL,
    VERDICT_UNCERTAIN,
    load_fusion_config,
)

logger = logging.getLogger(__name__)

EVIDENCE_LEVELS = ("none", "weak", "moderate", "strong", "unavailable")


@dataclass
class Evidence:
    """The combined assessment for one media file."""

    verdict: str
    confidence: float
    ml_confidence: float
    branch_scores: dict[str, float] = field(default_factory=dict)
    face_detected: bool = False
    n_faces: int = 0
    synthetic_evidence_level: str = "unavailable"
    metadata_evidence_level: str = "none"
    overall_assessment: str = ""
    rationale: list[str] = field(default_factory=list)
    threshold: float = FAKE_THRESHOLD
    uncertain_band: tuple[float, float] = (UNCERTAIN_BAND_LOW, UNCERTAIN_BAND_HIGH)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view."""
        return {
            "verdict": self.verdict,
            "confidence": self.confidence,
            "ml_confidence": self.ml_confidence,
            "branch_scores": self.branch_scores,
            "face_detected": self.face_detected,
            "n_faces": self.n_faces,
            "synthetic_evidence_level": self.synthetic_evidence_level,
            "metadata_evidence_level": self.metadata_evidence_level,
            "overall_assessment": self.overall_assessment,
            "rationale": self.rationale,
            "threshold": self.threshold,
            "uncertain_band": list(self.uncertain_band),
        }


def fuse_scores(
    face_score: float | None,
    ai_score: float | None,
    face_detected: bool,
    face_weight: float = FACE_BRANCH_WEIGHT,
    ai_weight: float = AI_BRANCH_WEIGHT,
) -> tuple[float, str]:
    """Combine branch scores into one fake probability.

    Returns:
        ``(fused_probability, explanation)``.
    """
    if face_score is None and ai_score is None:
        return 0.0, "no model branch produced a score"
    if face_score is None:
        return float(ai_score or 0.0), "branch B only (no face branch available)"
    if ai_score is None:
        return float(face_score), "branch A only (no AI-image branch available)"

    if face_detected:
        if face_weight <= 0.0:
            # The face branch is untrained (FaceForensics++ pending): it must not
            # influence the verdict, and the reason has to be visible.
            fused = ai_weight * ai_score
            explanation = (
                f"face branch disabled (untrained): branch B decides alone ({ai_score:.3f})"
            )
        else:
            fused = face_weight * face_score + ai_weight * ai_score
            explanation = (
                f"weighted fusion: {face_weight:.2f}*face({face_score:.3f}) + "
                f"{ai_weight:.2f}*ai({ai_score:.3f})"
            )
    else:
        fused = FUSION_NO_FACE_AI_WEIGHT * ai_score
        explanation = f"no face detected: branch B decides alone ({ai_score:.3f})"
    return float(fused), explanation


def decide(
    fused: float,
    face_score: float | None,
    ai_score: float | None,
    face_detected: bool,
    metadata_level: str = "none",
    metadata_ai_indicators: int = 0,
    threshold: float = FAKE_THRESHOLD,
    uncertain_low: float = UNCERTAIN_BAND_LOW,
    uncertain_high: float = UNCERTAIN_BAND_HIGH,
) -> tuple[str, float, list[str]]:
    """Turn a fused probability into a verdict, confidence and rationale.

    The uncertain band is ``[threshold - uncertain_low, threshold +
    uncertain_high)`` expressed as absolute probabilities: with the defaults
    (threshold 0.5, band 0.40-0.60) any fused score in ``[0.40, 0.60)`` is
    reported as UNCERTAIN.
    """
    rationale: list[str] = []
    if face_score is None and ai_score is None:
        # No model branch produced a score: claiming "REAL" would be a lie.
        return (
            VERDICT_UNCERTAIN,
            0.0,
            ["no model branch produced a score: verdict cannot be determined"],
        )
    branch_max = max(
        [score for score in (face_score, ai_score) if score is not None], default=0.0
    )
    in_band = uncertain_low <= fused < uncertain_high

    if fused >= threshold:
        verdict = VERDICT_REAL
        if face_detected and face_score is not None and face_score >= (ai_score or 0.0):
            verdict = VERDICT_DEEPFAKE
        elif ai_score is not None and ai_score >= (face_score or 0.0):
            verdict = VERDICT_AI
        confidence = fused
        rationale.append(f"fused fake probability {fused:.3f} >= threshold {threshold:.2f}")
    else:
        verdict = VERDICT_REAL
        confidence = 1.0 - fused
        rationale.append(f"fused fake probability {fused:.3f} < threshold {threshold:.2f}")

    if in_band and branch_max < HIGH_CONFIDENCE:
        verdict = VERDICT_UNCERTAIN
        span = uncertain_high - uncertain_low
        # Confidence in an UNCERTAIN verdict means "how close to decisive":
        # 0 at the exact threshold, at most 0.5 at the band edge.
        decisiveness = abs(fused - threshold) / max(span / 2.0, 1e-6)
        confidence = min(0.5, 0.5 * decisiveness)
        rationale.append(
            f"score sits inside the uncertain band [{uncertain_low:.2f}, {uncertain_high:.2f})"
        )
    elif branch_max >= HIGH_CONFIDENCE:
        rationale.append(f"a branch is highly confident ({branch_max:.3f})")

    if metadata_ai_indicators:
        rationale.append(
            f"metadata shows {metadata_ai_indicators} AI-tool indicator(s) "
            "(supporting evidence only)"
        )
        if verdict != VERDICT_UNCERTAIN:
            confidence = min(0.99, confidence + 0.03)
    elif metadata_level == "weak":
        rationale.append("camera metadata present: mild support for a real capture")
        if verdict == VERDICT_REAL:
            confidence = min(0.99, confidence + 0.02)
    elif metadata_level == "none":
        rationale.append("no conclusive metadata signals (metadata is supporting only)")

    return verdict, float(confidence), rationale


def build_evidence(
    face_score: float | None,
    ai_score: float | None,
    face_detected: bool,
    n_faces: int = 0,
    metadata_level: str = "none",
    metadata_ai_indicators: int = 0,
    synthetic_evidence_level: str = "unavailable",
    threshold: float | None = None,
    settings: dict[str, float] | None = None,
) -> Evidence:
    """Fuse branches and decide the verdict.

    Args:
        settings: Tuned fusion settings (weights, threshold, band).  When
            omitted, ``config.load_fusion_config()`` is used, which reads the
            values tuned on the validation split.
    """
    active = settings if settings is not None else load_fusion_config()
    active_threshold = (
        float(active.get("threshold", FAKE_THRESHOLD)) if threshold is None else threshold
    )
    uncertain_low = float(active.get("uncertain_low", UNCERTAIN_BAND_LOW))
    uncertain_high = float(active.get("uncertain_high", UNCERTAIN_BAND_HIGH))
    face_weight = float(active.get("face_weight", FACE_BRANCH_WEIGHT))
    ai_weight = float(active.get("ai_weight", AI_BRANCH_WEIGHT))

    fused, explanation = fuse_scores(
        face_score, ai_score, face_detected, face_weight, ai_weight
    )
    if face_detected and face_score is not None and ai_score is not None:
        hi = face_score
        if hi < 0.42:
            fused = min(fused, hi * 0.22)
        elif hi >= active_threshold:
            fused = max(fused, hi)
    verdict, confidence, rationale = decide(
        fused,
        face_score,
        ai_score,
        face_detected,
        metadata_level=metadata_level,
        metadata_ai_indicators=metadata_ai_indicators,
        threshold=active_threshold,
        uncertain_low=uncertain_low,
        uncertain_high=uncertain_high,
    )
    rationale.insert(0, explanation)
    branch_scores = {
        name: score
        for name, score in (("face_branch", face_score), ("ai_branch", ai_score))
        if score is not None
    }
    if not branch_scores:
        assessment = "no model branch available: nothing to judge"
    else:
        assessment = {
            VERDICT_REAL: "no manipulation signal above threshold",
            VERDICT_AI: "signal consistent with a fully AI-generated image",
            VERDICT_DEEPFAKE: "signal consistent with face manipulation",
            VERDICT_UNCERTAIN: "evidence too weak to separate real from synthetic",
        }[verdict]
    return Evidence(
        verdict=verdict,
        confidence=confidence,
        ml_confidence=fused,
        branch_scores=branch_scores,
        face_detected=face_detected,
        n_faces=n_faces,
        synthetic_evidence_level=synthetic_evidence_level,
        metadata_evidence_level=metadata_level,
        overall_assessment=assessment,
        rationale=rationale,
        threshold=active_threshold,
        uncertain_band=(uncertain_low, uncertain_high),
    )
