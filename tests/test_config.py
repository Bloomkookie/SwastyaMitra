"""
Test Suite — Configuration
===========================
Tests for config loading, env var resolution, and defaults.
"""

import os
import pytest
import tempfile
import yaml
from pathlib import Path

# Ensure project root is importable
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestConfigLoader:
    """Tests for the Config singleton."""

    def test_load_default_config(self):
        """Config loads from default.yaml without errors."""
        from configs.config_loader import Config

        # Reset singleton
        Config._instance = None
        Config._config = {}

        config = Config(str(Path(__file__).parent.parent / "configs" / "default.yaml"))
        assert config._config is not None
        assert "system" in config._config
        assert config._config["system"]["name"] == "CrowdRiskIntelligence"

    def test_dot_notation_access(self):
        """Config.get() supports dot-notation keys."""
        from configs.config_loader import Config

        Config._instance = None
        Config._config = {}

        config = Config(str(Path(__file__).parent.parent / "configs" / "default.yaml"))
        assert config.get("system.name") == "CrowdRiskIntelligence"
        assert config.get("risk_engine.weights.alpha") == 0.35
        assert config.get("nonexistent.key", "default") == "default"

    def test_env_var_resolution(self):
        """Environment variables in ${VAR} syntax are resolved."""
        from configs.config_loader import _resolve_env_vars

        os.environ["TEST_VAR_123"] = "hello_world"
        result = _resolve_env_vars({"key": "${TEST_VAR_123}"})
        assert result["key"] == "hello_world"
        del os.environ["TEST_VAR_123"]

    def test_missing_config_file(self):
        """Config gracefully handles missing file."""
        from configs.config_loader import Config

        Config._instance = None
        Config._config = {}

        config = Config("/nonexistent/path/config.yaml")
        # Should fall back to defaults or empty
        assert isinstance(config._config, dict)

    def test_section_access(self):
        """get_section returns complete config sections."""
        from configs.config_loader import Config

        Config._instance = None
        Config._config = {}

        config = Config(str(Path(__file__).parent.parent / "configs" / "default.yaml"))
        risk_cfg = config.get_section("risk_engine")
        assert "weights" in risk_cfg
        assert "thresholds" in risk_cfg


class TestConfigValidation:
    """Tests for config value validation."""

    def test_risk_weights_sum(self):
        """Risk weights should approximately sum to 1.0."""
        from configs.config_loader import Config

        Config._instance = None
        Config._config = {}

        config = Config(str(Path(__file__).parent.parent / "configs" / "default.yaml"))
        weights = config.get_section("risk_engine").get("weights", {})
        total = sum(weights.values())
        assert 0.9 <= total <= 1.1, f"Risk weights sum to {total}, expected ~1.0"

    def test_threshold_ordering(self):
        """Risk thresholds should be in ascending order."""
        from configs.config_loader import Config

        Config._instance = None
        Config._config = {}

        config = Config(str(Path(__file__).parent.parent / "configs" / "default.yaml"))
        thresholds = config.get_section("risk_engine").get("thresholds", {})
        assert thresholds["low"] < thresholds["medium"]
        assert thresholds["medium"] < thresholds["high"]
        assert thresholds["high"] < thresholds["critical"]
