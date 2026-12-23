"""Logging configuration shared by the CLI, Streamlit, and tests.

Logs go to stderr and to ``data/logs/deepshield.log`` with rotation.  The
function is idempotent so Streamlit reruns do not duplicate handlers.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from deepshield.config import LOG_FILE, LOG_LEVEL

_HANDLER_MARK = "_deepshield_handler"
_CONFIGURED = False
_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def setup_logging(
    level: str | int | None = None,
    log_file: Path | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure root logging once and return the project logger.

    Args:
        level: Logging level name or numeric level. Defaults to config.
        log_file: Override the log file path (tests use a temp file).
        force: Rebuild handlers even when logging was already configured.
    """
    global _CONFIGURED
    logger = logging.getLogger("deepshield")
    if _CONFIGURED and not force:
        return logger

    root = logging.getLogger()
    root.setLevel(level or LOG_LEVEL)

    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            root.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    setattr(console, _HANDLER_MARK, True)
    root.addHandler(console)

    target = Path(log_file) if log_file else LOG_FILE
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            target, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HANDLER_MARK, True)
        root.addHandler(file_handler)
    except OSError as exc:  # read-only FS in some test environments
        logger.warning("File logging disabled (%s): %s", target, exc)

    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    _CONFIGURED = True
    return logger
