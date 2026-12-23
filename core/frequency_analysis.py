"""Frequency-domain forensic signals (FFT / DCT).

All signals are computed on **native-resolution** crops: resizing to the model
input size imposes its own resampling filter, which would dominate the
spectrum and hide the generator's high-frequency fingerprints.  The model
input pipeline (``letterbox`` / ``nativecrop`` variants) is therefore kept
separate from this module.

Signals are descriptive evidence only -- they support a verdict, they never
produce one on their own.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.fft import dctn

_EPS = 1e-12


@dataclass(frozen=True)
class FrequencySignals:
    """Summary of a spectrum, all values dimensionless."""

    high_freq_ratio: float
    spectral_flatness: float
    peak_ratio: float
    dominant_frequency: float
    radial_profile: tuple[float, ...]

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view."""
        payload = asdict(self)
        payload["radial_profile"] = list(self.radial_profile)
        return payload


def to_gray_float(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR image to float64 grayscale in ``[0, 1]`` without resizing."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image")
    if image_bgr.ndim == 2:
        gray = image_bgr
    elif image_bgr.shape[2] == 4:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2GRAY)
    else:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float64) / 255.0


def fft_magnitude_spectrum(gray: np.ndarray) -> np.ndarray:
    """Return the fftshifted magnitude spectrum of a grayscale array."""
    centered = gray - gray.mean()
    spectrum = np.fft.fftshift(np.fft.fft2(centered))
    return np.abs(spectrum)


def radial_mask(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(radius_map, normalized_radius)`` for the spectrum centre."""
    rows = np.arange(height)[:, None] - height // 2
    cols = np.arange(width)[None, :] - width // 2
    radius = np.sqrt(rows**2 + cols**2)
    max_radius = max(1.0, min(height, width) / 2.0)
    return radius, radius / max_radius


def compute_frequency_signals(image_bgr: np.ndarray, bins: int = 16) -> FrequencySignals:
    """Compute FFT descriptors for one native-resolution image.

    Args:
        image_bgr: BGR uint8 image (native resolution, not resized).
        bins: Number of radial bins in the returned profile.

    Returns:
        A :class:`FrequencySignals` record.
    """
    gray = to_gray_float(image_bgr)
    magnitude = fft_magnitude_spectrum(gray)
    height, width = magnitude.shape
    _, normalized = radial_mask(height, width)

    centre = (height // 2, width // 2)
    magnitude[centre] = 0.0
    total = float(magnitude.sum()) + _EPS

    high_mask = normalized >= 0.5
    high_freq_ratio = float(magnitude[high_mask].sum()) / total

    mean_magnitude = float(magnitude.mean()) + _EPS
    geometric_mean = float(np.exp(np.mean(np.log(magnitude + _EPS))))
    # Flat images can push the ratio a hair above 1.0 through rounding.
    spectral_flatness = float(min(1.0, max(0.0, geometric_mean / mean_magnitude)))

    peak_index = int(np.argmax(magnitude))
    peak_ratio = float(magnitude.flat[peak_index]) / mean_magnitude
    dominant_frequency = float(normalized.flat[peak_index])

    edges = np.linspace(0.0, 1.0, bins + 1)
    radial_profile: list[float] = []
    for index in range(bins):
        selection = (normalized >= edges[index]) & (normalized < edges[index + 1])
        if index == bins - 1:
            selection = normalized >= edges[index]
        radial_profile.append(float(magnitude[selection].sum()) / total)

    return FrequencySignals(
        high_freq_ratio=high_freq_ratio,
        spectral_flatness=spectral_flatness,
        peak_ratio=peak_ratio,
        dominant_frequency=dominant_frequency,
        radial_profile=tuple(radial_profile),
    )


def dct_energy_profile(image_bgr: np.ndarray, blocks: int = 8) -> np.ndarray:
    """Return the mean DCT energy per 8x8 block index (JPEG-block forensics)."""
    gray = to_gray_float(image_bgr)
    height, width = gray.shape
    block_h, block_w = height // blocks, width // blocks
    if block_h < 1 or block_w < 1:
        raise ValueError("Image too small for a block-wise DCT profile")
    energy = np.zeros((blocks, blocks), dtype=np.float64)
    for row in range(blocks):
        for col in range(blocks):
            patch = gray[
                row * block_h : (row + 1) * block_h,
                col * block_w : (col + 1) * block_w,
            ]
            coefficients = np.abs(dctn(patch - patch.mean(), type=2, norm="ortho"))
            energy[row, col] = coefficients[1:, 1:].sum()
    total = energy.sum() + _EPS
    if energy.sum() <= 0:
        return np.zeros_like(energy)
    return energy / total


def spectrum_preview(image_bgr: np.ndarray) -> np.ndarray:
    """Return a uint8 log-magnitude spectrum image for visualization."""
    gray = to_gray_float(image_bgr)
    magnitude = fft_magnitude_spectrum(gray)
    log_magnitude = np.log1p(magnitude)
    scaled = log_magnitude / (log_magnitude.max() + _EPS) * 255.0
    return scaled.astype(np.uint8)
