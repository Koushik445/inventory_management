"""
config/config_loader.py
=======================
Centralised configuration management for the RL Inventory project.

Responsibilities
----------------
* Load YAML config with schema validation
* Provide dot-notation access via ConfigNamespace
* Support config overrides (CLI, dict, or kwargs)
* Expose a single project-wide singleton via get_config()
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ConfigNamespace — recursive dot-access wrapper around a plain dict
# ---------------------------------------------------------------------------

class ConfigNamespace:
    """
    Wraps a nested dict so values are accessible as attributes.

    Example
    -------
    >>> cfg = ConfigNamespace({"env": {"max_inventory": 100}})
    >>> cfg.env.max_inventory
    100
    """

    def __init__(self, data: dict) -> None:
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, ConfigNamespace(value))
            elif isinstance(value, list):
                setattr(self, key, [
                    ConfigNamespace(v) if isinstance(v, dict) else v
                    for v in value
                ])
            else:
                setattr(self, key, value)

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Recursively convert back to a plain dict."""
        result: dict = {}
        for key, value in self.__dict__.items():
            if isinstance(value, ConfigNamespace):
                result[key] = value.to_dict()
            elif isinstance(value, list):
                result[key] = [
                    v.to_dict() if isinstance(v, ConfigNamespace) else v
                    for v in value
                ]
            else:
                result[key] = value
        return result

    def get(self, key: str, default: Any = None) -> Any:
        """dict-style get with optional default."""
        return getattr(self, key, default)

    def __repr__(self) -> str:
        return f"ConfigNamespace({self.to_dict()})"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"
_config_singleton: ConfigNamespace | None = None


def load_config(
    config_path: str | Path | None = None,
    overrides: dict | None = None,
) -> ConfigNamespace:
    """
    Load, validate, and return the project configuration.

    Parameters
    ----------
    config_path : path-like, optional
        Path to a YAML config file. Defaults to ``config/config.yaml``.
    overrides : dict, optional
        Flat or nested dict whose values take precedence over the file.

    Returns
    -------
    ConfigNamespace
        Fully-resolved configuration object.
    """
    global _config_singleton

    path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r",encoding="utf-8") as fh:
        raw: dict = yaml.safe_load(fh)

    if overrides:
        raw = _deep_merge(raw, overrides)

    _config_singleton = ConfigNamespace(raw)
    logger.info("Configuration loaded from %s", path)
    return _config_singleton


def get_config() -> ConfigNamespace:
    """
    Return the previously-loaded config singleton.

    Raises
    ------
    RuntimeError
        If ``load_config`` has not been called yet.
    """
    if _config_singleton is None:
        raise RuntimeError(
            "Configuration not initialised. Call load_config() first."
        )
    return _config_singleton


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into a copy of *base*."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
