"""
Configuration Loader
====================
Centralized configuration management with environment variable support,
validation, and dynamic reloading capabilities.
"""

import os
import re
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from loguru import logger


def _resolve_env_vars(config: Any) -> Any:
    """Recursively resolve ${ENV_VAR} patterns in configuration values."""
    if isinstance(config, dict):
        return {k: _resolve_env_vars(v) for k, v in config.items()}
    elif isinstance(config, list):
        return [_resolve_env_vars(item) for item in config]
    elif isinstance(config, str):
        pattern = re.compile(r'\$\{(\w+)\}')
        matches = pattern.findall(config)
        for match in matches:
            env_value = os.environ.get(match, "")
            config = config.replace(f"${{{match}}}", env_value)
        return config
    return config


class Config:
    """
    Centralized configuration manager.
    
    Loads YAML config, resolves environment variables, and provides
    dot-notation access to nested configuration values.
    """
    
    _instance: Optional['Config'] = None
    _config: Dict[str, Any] = {}
    
    def __new__(cls, config_path: Optional[str] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, config_path: Optional[str] = None):
        if config_path and not self._config:
            self.load(config_path)
    
    def load(self, config_path: str) -> None:
        """Load configuration from YAML file."""
        path = Path(config_path)
        if not path.exists():
            logger.warning(f"Config file not found: {config_path}, using defaults")
            self._load_defaults()
            return
        
        with open(path, 'r') as f:
            raw_config = yaml.safe_load(f)
        
        self._config = _resolve_env_vars(raw_config)
        logger.info(f"Configuration loaded from {config_path}")
    
    def _load_defaults(self) -> None:
        """Load default configuration."""
        default_path = Path(__file__).parent / "default.yaml"
        if default_path.exists():
            with open(default_path, 'r') as f:
                raw_config = yaml.safe_load(f)
            self._config = _resolve_env_vars(raw_config)
            logger.info("Default configuration loaded")
        else:
            logger.error("No configuration file found!")
            self._config = {}
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Example:
            config.get("risk_engine.weights.alpha")  # returns 0.35
        """
        keys = key.split(".")
        value = self._config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        return value
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """Get an entire configuration section."""
        return self._config.get(section, {})
    
    @property
    def device(self) -> str:
        """Get the compute device."""
        import torch
        device_config = self.get("system.device", "auto")
        if device_config == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device_config
    
    def __repr__(self) -> str:
        return f"Config(sections={list(self._config.keys())})"


def get_config(config_path: Optional[str] = None) -> Config:
    """Get or create the global configuration instance."""
    if config_path is None:
        config_path = os.environ.get(
            "CROWD_CONFIG_PATH",
            str(Path(__file__).parent / "default.yaml")
        )
    return Config(config_path)
