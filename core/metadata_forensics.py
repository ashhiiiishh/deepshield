"""Metadata forensics: EXIF, XMP/IPTC, PNG chunks, C2PA, ICC and GPS location.

Rules that this module never breaks:

- Metadata is **supporting evidence only**. It can strengthen a verdict that
  the models already support, but it never produces a FAKE verdict by itself.
- **Missing EXIF is not evidence of tampering.** Social platforms strip
  metadata routinely, so an absent EXIF block yields a neutral finding.
- Every finding is reported with the tool that produced it, so the UI can
  show provenance.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from deepshield.config import resolve_tool

logger = logging.getLogger(__name__)

AI_SOFTWARE_MARKERS = (
    "stable diffusion",
    "stablediffusion",
    "midjourney",
    "dall-e",
    "dalle",
    "firefly",
    "gemini",
    "imagen",
    "comfyui",
    "automatic1111",
    "a1111",
    "invokeai",
    "novelai",
    "dreamstudio",
    "leonardo.ai",
    "ideogram",
    "grok",
    "flux",
    "gpt-image",
    "chatgpt",
)

AI_DIGITAL_SOURCE_TYPES = (
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "algorithmicmedia",
    "compositewithalgorithmicmedia",
    "synthetic",
)

CAMERA_KEYS = (
    "makemodel",
    "make",
    "model",
    "lensmodel",
    "lensmake",
    "serialnumber",
    "bodyserialnumber",
    "software",
    "createfunction",
    "datetimeoriginal",
    "createdate",
    "modifydate",
    "gpslatitude",
    "gpslongitude",
    "gpsposition",
    "imagedimensions",
    "imagesize",
    "filesize",
    "encodingprocess",
    "compression",
    "quantizationtables",
    "jpegextensions",
)

EVIDENCE_NONE = "none"
EVIDENCE_WEAK = "weak"
EVIDENCE_MODERATE = "moderate"
EVIDENCE_STRONG = "strong"


@dataclass
class MetadataFindings:
    """Everything the metadata layer can say about one file."""

    path: str
    file_type: str = ""
    file_size: int = 0
    tool_used: str = "none"
    exif: dict[str, Any] = field(default_factory=dict)
    xmp: dict[str, Any] = field(default_factory=dict)
    iptc: dict[str, Any] = field(default_factory=dict)
    png_text: dict[str, Any] = field(default_factory=dict)
    c2pa: dict[str, Any] = field(default_factory=dict)
    c2pa_present: bool = False
    icc_profile_present: bool = False
    dimensions: tuple[int, int] | None = None
    ai_indicators: list[str] = field(default_factory=list)
    camera_hints: list[str] = field(default_factory=list)
    compression_hints: list[str] = field(default_factory=list)
    missing_exif: bool = True
    evidence_level: str = EVIDENCE_NONE
    notes: list[str] = field(default_factory=list)
    gps_latitude: float | None = None
    gps_longitude: float | None = None
    gps_map_url: str | None = None
    basic_summary: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view."""
        return {
            "path": self.path,
            "file_type": self.file_type,
            "file_size": self.file_size,
            "tool_used": self.tool_used,
            "dimensions": list(self.dimensions) if self.dimensions else None,
            "exif": self.exif,
            "xmp": self.xmp,
            "iptc": self.iptc,
            "png_text": self.png_text,
            "c2pa": self.c2pa,
            "c2pa_present": self.c2pa_present,
            "icc_profile_present": self.icc_profile_present,
            "ai_indicators": self.ai_indicators,
            "camera_hints": self.camera_hints,
            "compression_hints": self.compression_hints,
            "missing_exif": self.missing_exif,
            "evidence_level": self.evidence_level,
            "notes": self.notes,
            "gps_latitude": self.gps_latitude,
            "gps_longitude": self.gps_longitude,
            "gps_map_url": self.gps_map_url,
            "basic_summary": self.basic_summary,
        }


def _run_exiftool(path: Path) -> dict[str, Any] | None:
    """Run ExifTool and return its JSON output, or ``None`` when unavailable."""
    tool = resolve_tool("exiftool")
    if tool is None:
        return None
    try:
        result = subprocess.run(
            [tool, "-json", "-a", "-u", "-G", "-n", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("ExifTool failed on %s: %s", path, exc)
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    if not payload:
        return None
    return payload[0]


def _split_groups(flat: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Split an ExifTool ``-G`` record into groups."""
    groups: dict[str, dict[str, Any]] = {}
    for key, value in flat.items():
        group, _, name = key.partition(":")
        groups.setdefault(group.lower(), {})[name or key] = value
    return groups


def _collect_png_text(path: Path) -> dict[str, Any]:
    """Read PNG text chunks (Stable Diffusion writes a ``parameters`` chunk)."""
    if path.suffix.lower() != ".png":
        return {}
    try:
        with Image.open(path) as image:
            text = getattr(image, "text", None) or {}
            info_text = {
                key: value
                for key, value in image.info.items()
                if isinstance(value, str) and key not in {"exif", "icc_profile"}
            }
    except (OSError, ValueError):
        return {}
    merged = {**info_text, **text}
    return {key: value for key, value in merged.items() if isinstance(value, str)}


def _collect_c2pa(path: Path) -> tuple[bool, dict[str, Any]]:
    """Read a C2PA manifest when present."""
    try:
        import c2pa
    except ImportError:
        return False, {}
    try:
        reader = c2pa.Reader.try_create(str(path))
    except Exception as exc:  # pragma: no cover
        logger.debug("C2PA read failed for %s: %s", path, exc)
        return False, {}
    if reader is None:
        return False, {}
    manifest: dict[str, Any] = {}
    try:
        manifest = json.loads(reader.json())
    except Exception as exc:  # pragma: no cover
        logger.debug("C2PA json parse failed for %s: %s", path, exc)
    validation = str(getattr(reader, "validation_state", "") or "")
    return True, {"manifest": manifest, "validation_state": validation}


def _dms_to_decimal(dms: Any, ref: str = "") -> float | None:
    """Convert a Pillow GPS (deg, min, sec) tuple to decimal degrees."""
    try:
        if isinstance(dms, (int, float)):
            val = float(dms)
        elif isinstance(dms, (list, tuple)) and len(dms) == 3:
            deg = float(dms[0])
            minutes = float(dms[1])
            seconds = float(dms[2])
            val = deg + minutes / 60.0 + seconds / 3600.0
        else:
            return None
        if str(ref).strip().upper() in {"S", "W"} and val > 0:
            val = -val
        return round(val, 6)
    except Exception:
        return None


def _extract_gps(
    exif: dict[str, Any],
    composite: dict[str, Any],
    path: Path,
) -> tuple[float | None, float | None]:
    """Extract decimal (latitude, longitude) from ExifTool or Pillow GPS IFD."""
    merged = {
        **{k.lower(): v for k, v in composite.items()},
        **{k.lower(): v for k, v in exif.items()},
    }
    lat_raw = merged.get("gpslatitude")
    lon_raw = merged.get("gpslongitude")
    lat_ref = str(merged.get("gpslatituderef", ""))
    lon_ref = str(merged.get("gpslongituderef", ""))

    lat = _dms_to_decimal(lat_raw, lat_ref) if lat_raw is not None else None
    lon = _dms_to_decimal(lon_raw, lon_ref) if lon_raw is not None else None
    if lat is not None and lon is not None and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
        return lat, lon

    try:
        with Image.open(path) as image:
            raw_exif = image.getexif()
            gps_ifd = raw_exif.get_ifd(0x8825) if hasattr(raw_exif, "get_ifd") else {}
            if gps_ifd:
                lat = _dms_to_decimal(gps_ifd.get(2), str(gps_ifd.get(1, "N")))
                lon = _dms_to_decimal(gps_ifd.get(4), str(gps_ifd.get(3, "E")))
                if lat is not None and lon is not None:
                    return lat, lon
    except Exception:
        pass
    return None, None


def _build_basic_summary(
    exif: dict[str, Any],
    xmp: dict[str, Any],
    dimensions: tuple[int, int] | None,
    file_size: int,
    file_type: str,
    lat: float | None,
    lon: float | None,
    map_url: str | None,
) -> dict[str, Any]:
    """Build a clean, uncluttered dictionary of essential metadata fields."""
    lower_exif = {k.lower(): v for k, v in exif.items()}
    lower_xmp = {k.lower(): v for k, v in xmp.items()}

    make = str(lower_exif.get("make") or lower_exif.get("271") or "").strip()
    model = str(lower_exif.get("model") or lower_exif.get("272") or "").strip()
    if make and model and model.lower().startswith(make.lower()):
        camera = model
    else:
        camera = " ".join(part for part in (make, model) if part) or "Not specified"

    software = str(
        lower_exif.get("software")
        or lower_xmp.get("creatortool")
        or lower_xmp.get("software")
        or "Not specified"
    ).strip()

    date_taken = str(
        lower_exif.get("datetimeoriginal")
        or lower_exif.get("createdate")
        or lower_exif.get("modifydate")
        or "Not specified"
    ).strip()

    res_str = f"{dimensions[0]} x {dimensions[1]} px" if dimensions else "Unknown"
    if lat is not None and lon is not None:
        location_str = f"{lat:.5f}, {lon:.5f}"
    else:
        location_str = "No GPS coordinates in file"

    return {
        "camera": camera,
        "software": software,
        "date_taken": date_taken,
        "resolution": res_str,
        "file_type": file_type or "Unknown",
        "file_size_kb": round(file_size / 1024.0, 1) if file_size else 0.0,
        "location": location_str,
        "gps_map_url": map_url,
    }


def _detect_ai_indicators(
    exif: dict[str, Any],
    xmp: dict[str, Any],
    png_text: dict[str, Any],
    c2pa: dict[str, Any],
) -> list[str]:
    """Return human-readable indicators of synthetic origin."""
    indicators: list[str] = []

    def scan_text(text: str, origin: str) -> None:
        lowered = text.lower()
        for marker in AI_SOFTWARE_MARKERS:
            if marker in lowered:
                snippet = " ".join(text.split())[:80]
                indicators.append(f"{origin}: mentions '{marker}' (value: {snippet})")
                return

    for key, value in list(exif.items()) + list(xmp.items()):
        if isinstance(value, str):
            scan_text(value, f"metadata[{key}]")

    for key, value in png_text.items():
        if isinstance(value, str):
            lowered = key.lower()
            if lowered in {"parameters", "prompt", "workflow", "sd-metadata"}:
                indicators.append(f"PNG chunk '{key}' contains generator parameters")
            scan_text(value, f"PNG chunk[{key}]")

    digital_source = ""
    for key, value in xmp.items():
        if "digitalsourcetype" in key.lower():
            digital_source = str(value)
    if digital_source and any(
        marker in digital_source.lower() for marker in AI_DIGITAL_SOURCE_TYPES
    ):
        indicators.append(f"XMP DigitalSourceType={digital_source}")
    if c2pa:
        blob = json.dumps(c2pa).lower()
        for m in AI_DIGITAL_SOURCE_TYPES + ("google generative ai", "synthid", "sora", "runway", "veo", "kling", "luma"):  # noqa: E501, RUF005
            if m in blob:
                indicators.append(f"C2PA provenance: {m}")
    return sorted(set(indicators))


def _detect_camera_hints(exif: dict[str, Any]) -> list[str]:
    """Camera/provenance hints that mildly support a real capture."""
    hints: list[str] = []
    for key, value in exif.items():
        lowered = key.lower()
        if (
            any(lowered.startswith(candidate) for candidate in ("make", "model", "lensmodel"))
            and isinstance(value, str)
            and value.strip()
        ):
            hints.append(f"{key}={value}")
        if lowered.startswith("gps") and value not in (None, ""):
            hints.append(f"{key} present")
    return sorted(set(hints))


def _detect_compression_hints(exif: dict[str, Any]) -> list[str]:
    """Compression/quantization hints."""
    hints: list[str] = []
    for key, value in exif.items():
        lowered = key.lower()
        if "quantization" in lowered or "encodingprocess" in lowered:
            hints.append(f"{key}={value}")
        if lowered.endswith("colorspace"):
            hints.append(f"{key}={value}")
    return sorted(set(hints))


def _grade(findings: MetadataFindings) -> str:
    """Grade the metadata evidence."""
    level = EVIDENCE_NONE
    if findings.ai_indicators:
        level = EVIDENCE_STRONG
    elif findings.c2pa_present:
        level = EVIDENCE_MODERATE
    if findings.missing_exif and level == EVIDENCE_NONE:
        findings.notes.append(
            "No EXIF block found. Metadata is commonly stripped by platforms; "
            "this is not treated as evidence of manipulation."
        )
    if findings.camera_hints and level == EVIDENCE_NONE:
        level = EVIDENCE_WEAK
        findings.notes.append("Camera identifiers present: consistent with a real capture.")
    if findings.compression_hints and level == EVIDENCE_NONE:
        findings.notes.append(
            "Quantization/compression information present: the file was re-encoded "
            "or produced by a specific encoder."
        )
    return level


def extract_metadata(path: Path | str) -> MetadataFindings:
    """Extract every metadata signal from one image."""
    target = Path(path)
    findings = MetadataFindings(path=str(target))
    if not target.is_file():
        findings.notes.append("File not found.")
        return findings

    findings.file_size = target.stat().st_size
    composite_group: dict[str, Any] = {}

    flat = _run_exiftool(target)
    if flat is not None:
        findings.tool_used = "exiftool"
        groups = _split_groups(flat)
        findings.exif = {**groups.get("quicktime", {}), **groups.get("track1", {}), **groups.get("exif", {})}  # noqa: E501
        findings.xmp = groups.get("xmp", {})
        findings.iptc = groups.get("iptc", {})
        composite_group = groups.get("composite", {})
        file_group = groups.get("file", {})
        findings.file_type = str(file_group.get("filetype", target.suffix.lstrip(".")))
        findings.icc_profile_present = bool(groups.get("icc_profile"))
        width = file_group.get("imagewidth") or groups.get("exif", {}).get("exifimagewidth")
        height = file_group.get("imageheight") or groups.get("exif", {}).get("exifimageheight")
        if width and height:
            findings.dimensions = (int(width), int(height))
    else:
        findings.notes.append("ExifTool unavailable; using the Pillow fallback.")

    try:
        with Image.open(target) as image:
            if findings.file_type == "":
                findings.file_type = image.format or target.suffix.lstrip(".")
            findings.dimensions = findings.dimensions or image.size
            findings.icc_profile_present = findings.icc_profile_present or bool(
                image.info.get("icc_profile")
            )
            exif_dict = image.getexif()
            if exif_dict:
                findings.missing_exif = False
                if not findings.exif:
                    findings.exif = {str(key): value for key, value in exif_dict.items()}
    except (OSError, ValueError) as exc:
        if target.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".avi"}:
            findings.notes.append(f"Could not decode image for metadata: {exc}")

    findings.png_text = _collect_png_text(target)
    findings.c2pa_present, findings.c2pa = _collect_c2pa(target)
    findings.ai_indicators = _detect_ai_indicators(
        findings.exif, findings.xmp, findings.png_text, findings.c2pa
    )
    findings.camera_hints = _detect_camera_hints(findings.exif)
    findings.compression_hints = _detect_compression_hints(findings.exif)
    if findings.png_text:
        findings.missing_exif = False

    lat, lon = _extract_gps(findings.exif, composite_group, target)
    findings.gps_latitude = lat
    findings.gps_longitude = lon
    if lat is not None and lon is not None:
        findings.gps_map_url = f"https://www.google.com/maps?q={lat},{lon}"

    findings.basic_summary = _build_basic_summary(
        findings.exif,
        findings.xmp,
        findings.dimensions,
        findings.file_size,
        findings.file_type,
        lat,
        lon,
        findings.gps_map_url,
    )
    findings.evidence_level = _grade(findings)
    return findings


def summarize(findings: MetadataFindings) -> str:
    """One-line human summary of the metadata evidence."""
    if findings.evidence_level == EVIDENCE_NONE:
        return "No conclusive metadata signals"
    parts = [f"metadata evidence: {findings.evidence_level}"]
    if findings.ai_indicators:
        parts.append(f"{len(findings.ai_indicators)} AI indicator(s)")
    if findings.c2pa_present:
        parts.append("C2PA manifest present")
    return "; ".join(parts)


def _looks_like_marker(text: str) -> bool:
    """Helper used by tests: does a string contain a generator marker?"""
    lowered = text.lower()
    return any(re.search(re.escape(marker), lowered) for marker in AI_SOFTWARE_MARKERS)


def exiftool_available() -> bool:
    """True when ExifTool is on PATH."""
    return shutil.which("exiftool") is not None or resolve_tool("exiftool") is not None
