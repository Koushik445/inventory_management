"""config — Configuration management package."""

from .config_loader import ConfigNamespace, get_config, load_config

__all__ = ["load_config", "get_config", "ConfigNamespace"]
