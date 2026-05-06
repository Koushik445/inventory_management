"""
utils/logger.py
================
Centralised logging configuration for the RL Inventory project.

Sets up:
* Console handler with coloured level labels (if colorlog is available)
* Rotating file handler writing to logs/rl_inventory.log
* A project-wide root logger ``rl_inventory``

Usage
-----
    from utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Training started")
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

# Colour support is optional
try:
    import colorlog
    _HAS_COLORLOG = True
except ImportError:
    _HAS_COLORLOG = False

_ROOT_LOGGER_NAME = "rl_inventory"
_LOG_FILE = Path("logs") / "rl_inventory.log"
_INITIALISED = False


def setup_logging(
    level: str = "INFO",
    log_dir: str | Path | None = None,
    log_to_file: bool = True,
) -> None:
    """
    Configure the project root logger.  Call once at programme entry.

    Parameters
    ----------
    level       : str  — "DEBUG", "INFO", "WARNING", "ERROR"
    log_dir     : path — override log directory (default: logs/)
    log_to_file : bool — whether to add a rotating file handler
    """
    global _INITIALISED
    if _INITIALISED:
        return

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger(_ROOT_LOGGER_NAME)
    root.setLevel(numeric_level)
    root.propagate = False

    # ------------------------------------------------------------------
    # Console handler
    # ------------------------------------------------------------------
    if _HAS_COLORLOG:
        fmt = colorlog.ColoredFormatter(
            "%(log_color)s%(levelname)-8s%(reset)s │ %(name)s │ %(message)s",
            log_colors={
                "DEBUG": "cyan",
                "INFO": "green",
                "WARNING": "yellow",
                "ERROR": "red",
                "CRITICAL": "bold_red",
            },
        )
    else:
        fmt = logging.Formatter(
            "%(levelname)-8s │ %(name)s │ %(message)s"
        )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    console.setLevel(numeric_level)
    root.addHandler(console)

    # ------------------------------------------------------------------
    # File handler
    # ------------------------------------------------------------------
    if log_to_file:
        log_path = Path(log_dir) / "rl_inventory.log" if log_dir else _LOG_FILE
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = logging.handlers.RotatingFileHandler(
            log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(file_fmt)
        file_handler.setLevel(numeric_level)
        root.addHandler(file_handler)

    _INITIALISED = True
    root.info("Logging initialised  level=%s  file=%s", level, log_to_file)


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger under the project root.

    Parameters
    ----------
    name : str
        Typically ``__name__`` of the calling module.
    """
    # Ensure the root logger exists even if setup_logging wasn't called
    if not logging.getLogger(_ROOT_LOGGER_NAME).handlers:
        setup_logging()
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")
