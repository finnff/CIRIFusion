"""Configuration system for CIRI - YAML loader with inheritance support."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

LOGGER = logging.getLogger(__name__)


class Config:
    """YAML configuration loader with inheritance support."""

    def __init__(self, config_path: Optional[Path] = None, overrides: Optional[Dict[str, Any]] = None):
        """Initialize configuration from YAML file with optional overrides.

        Args:
            config_path: Path to YAML configuration file
            overrides: Dictionary of configuration overrides (dot-notation keys)
        """
        self._config: Dict[str, Any] = {}
        self._config_path = config_path

        if config_path:
            self._load_config(config_path)

        if overrides:
            self._apply_overrides(overrides)

    def _load_config(self, config_path: Path) -> None:
        """Load configuration from YAML file, resolving inheritance."""
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        # Resolve inheritance chain
        base_config = {}
        self._resolve_inheritance(config, base_config, config_path, visited=set())

        self._config = base_config
        self._resolve_env_vars(self._config)

    def _resolve_inheritance(
        self,
        config: Dict[str, Any],
        base_config: Dict[str, Any],
        config_path: Path,
        visited: set,
    ) -> None:
        """Recursively resolve configuration inheritance."""
        current_path = config_path.resolve()
        config_str = str(current_path)

        # Detect circular inheritance
        if config_str in visited:
            raise ValueError(f"Circular inheritance detected: {visited}")
        visited.add(config_str)

        # Load and process base config first
        extends = config.get("extends")
        if extends:
            extends_path = self._resolve_path(extends, config_path)
            if extends_path.exists():
                parent_config = {}
                self._resolve_inheritance(
                    yaml.safe_load(extends_path.read_text(encoding="utf-8")) or {},
                    parent_config,
                    extends_path,
                    visited,
                )
                # Populate the caller's base_config with parent values
                base_config.update(parent_config)

        # Remove extends key before merging
        config_clean = {k: v for k, v in config.items() if k != "extends"}
        # Merge current config into base (deep merge)
        self._merge_configs(base_config, config_clean)

    def _resolve_env_vars(self, config: Dict[str, Any]) -> None:
        """Resolve ${VAR} environment variable references in string values."""
        for key, value in config.items():
            if isinstance(value, dict):
                self._resolve_env_vars(value)
            elif isinstance(value, str) and "${" in value:
                config[key] = re.sub(
                    r'\$\{(\w+)\}',
                    lambda m: os.environ.get(m.group(1), m.group(0)),
                    value,
                )

    def _resolve_path(self, extends: str, current_path: Path) -> Path:
        """Resolve extends path relative to current config file."""
        extends_path = Path(extends)
        if not extends_path.is_absolute():
            extends_path = current_path.parent / extends_path
        return extends_path

    def _merge_configs(self, base: Dict[str, Any], overlay: Dict[str, Any]) -> None:
        """Deep merge overlay into base configuration."""
        for key, value in overlay.items():
            if (
                key in base
                and isinstance(base[key], dict)
                and isinstance(value, dict)
            ):
                self._merge_configs(base[key], value)
            else:
                base[key] = value

    def _apply_overrides(self, overrides: Dict[str, Any]) -> None:
        """Apply configuration overrides using dot notation."""
        for key, value in overrides.items():
            parts = key.split(".")
            config = self._config

            for part in parts[:-1]:
                if part not in config:
                    config[part] = {}
                elif not isinstance(config[part], dict):
                    config[part] = {}
                config = config[part]

            config[parts[-1]] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation."""
        parts = key.split(".")
        value = self._config

        for part in parts:
            if isinstance(value, dict) and part in value:
                value = value[part]
            else:
                return default

        return value

    def __getitem__(self, key: str) -> Any:
        """Dictionary-style access."""
        return self.get(key)

    def __contains__(self, key: str) -> bool:
        """Check if key exists in configuration."""
        parts = key.split(".")
        value = self._config

        for part in parts:
            if isinstance(value, dict) and part in value:
                value = value[part]
            else:
                return False

        return True

    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary."""
        return self._config.copy()

    def save(self, path: Path) -> None:
        """Save current configuration to YAML file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self._config, f, default_flow_style=False, sort_keys=False)


def load_config(
    config_path: Optional[Path | str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Config:
    """Convenience function to load configuration.

    Args:
        config_path: Path to YAML configuration file
        overrides: Dictionary of configuration overrides

    Returns:
        Config object
    """
    if isinstance(config_path, str):
        config_path = Path(config_path)
    return Config(config_path, overrides)