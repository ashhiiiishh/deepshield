"""Typed exceptions for DeepShield.

Using explicit exception types keeps CLI/UI error handling honest: a missing
model or tool is reported as such instead of being silently swallowed.
"""

from __future__ import annotations


class DeepShieldError(Exception):
    """Base class for all project-specific errors."""


class ConfigError(DeepShieldError):
    """Invalid or inconsistent configuration."""


class ToolMissingError(DeepShieldError):
    """An external binary (ffmpeg, ffprobe, exiftool) is unavailable."""


class DiskSpaceError(DeepShieldError):
    """Not enough free disk space for a download or extraction."""


class ChecksumError(DeepShieldError):
    """A downloaded archive failed checksum verification."""


class DatasetAccessError(DeepShieldError):
    """A dataset needs credentials or an approval that is not available yet."""


class ModelNotAvailableError(DeepShieldError):
    """A required model file or checkpoint is missing."""


class ModelIntegrityError(DeepShieldError):
    """A model file failed its SHA256 verification."""


class InvalidInputError(DeepShieldError):
    """Uploaded media is unsupported, corrupt, or too large."""


class AuthenticationError(DeepShieldError):
    """Invalid credentials or an inactive account."""


class UserExistsError(DeepShieldError):
    """A username is already registered."""


class AuthorizationError(DeepShieldError):
    """An operation requires a role the user does not have."""


class EvaluationError(DeepShieldError):
    """An evaluation run could not be completed."""
