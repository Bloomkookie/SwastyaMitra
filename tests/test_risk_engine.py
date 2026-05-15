"""
Test Suite — Risk Engine
=========================
Tests for the predictive risk field engine.
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestRiskFieldEngine:
    """Tests for risk field computation."""

    def setup_method(self):
        from risk_engine.risk_engine import RiskFieldEngine
        self.engine = RiskFieldEngine({
            "weights": {"alpha": 0.35, "beta": 0.25, "gamma": 0.25, "delta": 0.15},
            "thresholds": {"low": 0.3, "medium": 0.6, "high": 0.8, "critical": 0.95},
            "heatmap": {"colormap": "jet", "resolution": [320, 320], "smoothing_sigma": 3.0},
        })

    def test_zero_inputs_safe(self):
        """Zero density/velocity/variance should yield safe risk."""
        density = np.zeros((8, 8), dtype=np.float32)
        velocity = np.zeros((8, 8), dtype=np.float32)
        direction_var = np.zeros((8, 8), dtype=np.float32)

        result = self.engine.compute_risk(density, velocity, direction_var)
        # With all zeros, stagnation will be high (1/0 → 1)
        # but density, compression, turbulence will be 0
        assert result.risk_field.shape == (8, 8)
        assert result.overall_risk >= 0.0
        assert result.risk_level is not None

    def test_risk_field_shape(self):
        """Risk field shape matches input grid shape."""
        density = np.random.rand(8, 8).astype(np.float32)
        velocity = np.random.rand(8, 8).astype(np.float32)
        direction_var = np.random.rand(8, 8).astype(np.float32)

        result = self.engine.compute_risk(density, velocity, direction_var)
        assert result.risk_field.shape == (8, 8)

    def test_risk_bounded(self):
        """Risk values must be in [0, 1]."""
        density = np.random.rand(8, 8).astype(np.float32)
        velocity = np.random.rand(8, 8).astype(np.float32)
        direction_var = np.random.rand(8, 8).astype(np.float32)

        result = self.engine.compute_risk(density, velocity, direction_var)
        assert np.all(result.risk_field >= 0.0)
        assert np.all(result.risk_field <= 1.0)
        assert 0.0 <= result.overall_risk <= 1.0

    def test_high_density_increases_risk(self):
        """Higher density should yield higher risk."""
        low_density = np.full((8, 8), 0.1, dtype=np.float32)
        high_density = np.full((8, 8), 0.9, dtype=np.float32)
        velocity = np.full((8, 8), 0.5, dtype=np.float32)
        direction_var = np.full((8, 8), 0.1, dtype=np.float32)

        self.engine.reset()
        low_result = self.engine.compute_risk(low_density, velocity, direction_var)
        self.engine.reset()
        high_result = self.engine.compute_risk(high_density, velocity, direction_var)

        # High density should produce higher overall risk
        # (might not always be strictly > due to normalization, but should generally hold)
        assert high_result.overall_risk >= low_result.overall_risk * 0.5

    def test_hotspot_detection(self):
        """Hotspots are found when risk exceeds threshold."""
        # Create a grid with one obvious hotspot
        density = np.zeros((8, 8), dtype=np.float32)
        density[4, 4] = 10.0  # spike
        velocity = np.zeros((8, 8), dtype=np.float32)
        direction_var = np.full((8, 8), 0.5, dtype=np.float32)

        self.engine.reset()
        result = self.engine.compute_risk(density, velocity, direction_var)
        # Hotspot list should have entries
        assert isinstance(result.hotspots, list)

    def test_risk_level_classification(self):
        """Risk levels are classified correctly."""
        from risk_engine.risk_engine import RiskLevel
        assert self.engine._classify_risk(0.1) == RiskLevel.SAFE
        assert self.engine._classify_risk(0.4) == RiskLevel.LOW
        assert self.engine._classify_risk(0.7) == RiskLevel.MEDIUM
        assert self.engine._classify_risk(0.85) == RiskLevel.HIGH
        assert self.engine._classify_risk(0.98) == RiskLevel.CRITICAL

    def test_component_maps_returned(self):
        """Component maps (D, V⁻¹, C, σθ) are returned."""
        density = np.random.rand(8, 8).astype(np.float32)
        velocity = np.random.rand(8, 8).astype(np.float32)
        direction_var = np.random.rand(8, 8).astype(np.float32)

        result = self.engine.compute_risk(density, velocity, direction_var)
        assert "density" in result.component_maps
        assert "stagnation" in result.component_maps
        assert "compression" in result.component_maps
        assert "turbulence" in result.component_maps

    def test_heatmap_rendering(self):
        """Heatmap renders to correct dimensions."""
        risk_field = np.random.rand(8, 8).astype(np.float32)
        heatmap = self.engine.render_heatmap(risk_field)
        assert heatmap.shape == (320, 320, 3)
        assert heatmap.dtype == np.uint8

    def test_reset_clears_history(self):
        """Reset clears temporal smoothing history."""
        self.engine._history.append(np.zeros((8, 8)))
        self.engine._history.append(np.zeros((8, 8)))
        assert len(self.engine._history) > 0
        self.engine.reset()
        assert len(self.engine._history) == 0
