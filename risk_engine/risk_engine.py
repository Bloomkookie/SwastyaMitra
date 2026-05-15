"""
Predictive Risk Field Engine
==============================
Computes spatially-resolved risk fields from crowd analytics.

Risk formula:  R(x,y,t) = α·D + β·V⁻¹ + γ·C + δ·σθ

Where:
  D  = normalized crowd density
  V⁻¹ = inverse mean velocity (stagnation indicator)
  C  = compression ratio (density gradient magnitude)
  σθ = direction variance (turbulence indicator)
"""

import cv2
import numpy as np
from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger
import time


class RiskLevel(Enum):
    """Risk severity levels."""
    SAFE = "safe"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class RiskAssessment:
    """Complete risk assessment for a single frame."""
    risk_field: np.ndarray  # (H, W) risk map [0, 1]
    overall_risk: float = 0.0
    max_risk: float = 0.0
    risk_level: RiskLevel = RiskLevel.SAFE
    hotspots: List[Dict[str, Any]] = field(default_factory=list)
    component_maps: Dict[str, np.ndarray] = field(default_factory=dict)
    timestamp: float = 0.0
    processing_time_ms: float = 0.0


class RiskFieldEngine:
    """
    Computes composite risk fields from multi-modal crowd features.

    Combines:
    1. Density (D): Normalized people count per region
    2. Stagnation (V⁻¹): Inverse velocity — high risk when crowd stops
    3. Compression (C): Spatial density gradient — high risk at bottlenecks
    4. Turbulence (σθ): Direction variance — high risk with chaotic movement
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        weights = cfg.get("weights", {})
        thresholds = cfg.get("thresholds", {})
        heatmap_cfg = cfg.get("heatmap", {})

        # Risk weights (must sum to ~1.0)
        self.alpha = weights.get("alpha", 0.35)  # density
        self.beta = weights.get("beta", 0.25)   # stagnation
        self.gamma = weights.get("gamma", 0.25)  # compression
        self.delta = weights.get("delta", 0.15)  # turbulence

        # Risk level thresholds
        self.thresh_low = thresholds.get("low", 0.3)
        self.thresh_medium = thresholds.get("medium", 0.6)
        self.thresh_high = thresholds.get("high", 0.8)
        self.thresh_critical = thresholds.get("critical", 0.95)

        # Heatmap settings
        self.colormap = heatmap_cfg.get("colormap", "jet")
        self.heatmap_resolution = tuple(heatmap_cfg.get("resolution", [640, 640]))
        self.smoothing_sigma = heatmap_cfg.get("smoothing_sigma", 5.0)

        # Temporal smoothing
        self._history: List[np.ndarray] = []
        self._history_max = 10

        logger.info(
            f"RiskFieldEngine: α={self.alpha}, β={self.beta}, "
            f"γ={self.gamma}, δ={self.delta}"
        )

    def compute_risk(
        self,
        density_grid: np.ndarray,
        velocity_grid: np.ndarray,
        direction_variance_grid: np.ndarray,
    ) -> RiskAssessment:
        """
        Compute the risk field from per-region features.

        Args:
            density_grid: (H, W) normalized density [0, 1].
            velocity_grid: (H, W) mean velocity magnitude.
            direction_variance_grid: (H, W) direction variance.

        Returns:
            RiskAssessment with risk field, level, and hotspots.
        """
        t0 = time.perf_counter()

        # Normalize inputs to [0, 1]
        D = self._normalize(density_grid)
        V_inv = self._compute_stagnation(velocity_grid)
        C = self._compute_compression(density_grid)
        sigma_theta = self._normalize(direction_variance_grid)

        # Composite risk field
        R = (
            self.alpha * D
            + self.beta * V_inv
            + self.gamma * C
            + self.delta * sigma_theta
        )

        # Clamp to [0, 1]
        R = np.clip(R, 0.0, 1.0)

        # Temporal smoothing
        R = self._temporal_smooth(R)

        # Overall statistics
        overall = float(np.mean(R))
        max_risk = float(np.max(R))
        level = self._classify_risk(overall)

        # Find hotspots
        hotspots = self._find_hotspots(R)

        elapsed = (time.perf_counter() - t0) * 1000

        return RiskAssessment(
            risk_field=R,
            overall_risk=overall,
            max_risk=max_risk,
            risk_level=level,
            hotspots=hotspots,
            component_maps={
                "density": D,
                "stagnation": V_inv,
                "compression": C,
                "turbulence": sigma_theta,
            },
            timestamp=time.time(),
            processing_time_ms=elapsed,
        )

    def _normalize(self, grid: np.ndarray) -> np.ndarray:
        """Min-max normalize a grid to [0, 1]."""
        g_min, g_max = grid.min(), grid.max()
        if g_max - g_min < 1e-8:
            return np.zeros_like(grid)
        return (grid - g_min) / (g_max - g_min)

    def _compute_stagnation(self, velocity_grid: np.ndarray) -> np.ndarray:
        """Inverse velocity — high when crowd is stuck."""
        v_max = velocity_grid.max()
        if v_max < 1e-8:
            return np.ones_like(velocity_grid)
        v_norm = velocity_grid / v_max
        return 1.0 - v_norm  # stagnation = 1 - normalized_velocity

    def _compute_compression(self, density_grid: np.ndarray) -> np.ndarray:
        """
        Compression ratio via density gradient magnitude.
        High gradient = people being compressed into an area.
        """
        # Sobel gradient on density
        dx = cv2.Sobel(density_grid.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(density_grid.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(dx ** 2 + dy ** 2)
        return self._normalize(gradient_mag)

    def _temporal_smooth(self, risk_field: np.ndarray) -> np.ndarray:
        """Exponential moving average smoothing over time."""
        self._history.append(risk_field.copy())
        if len(self._history) > self._history_max:
            self._history.pop(0)

        if len(self._history) == 1:
            return risk_field

        # EMA with decay
        alpha = 0.7  # weight for current frame
        smoothed = risk_field.copy()
        for i, hist in enumerate(reversed(self._history[:-1])):
            weight = (1 - alpha) ** (i + 1)
            if hist.shape == smoothed.shape:
                smoothed = smoothed + weight * hist
        smoothed = smoothed / (1 + sum((1 - alpha) ** (i + 1) for i in range(len(self._history) - 1)))
        return np.clip(smoothed, 0, 1)

    def _classify_risk(self, risk_value: float) -> RiskLevel:
        """Classify a risk score into a severity level."""
        if risk_value >= self.thresh_critical:
            return RiskLevel.CRITICAL
        elif risk_value >= self.thresh_high:
            return RiskLevel.HIGH
        elif risk_value >= self.thresh_medium:
            return RiskLevel.MEDIUM
        elif risk_value >= self.thresh_low:
            return RiskLevel.LOW
        return RiskLevel.SAFE

    def _find_hotspots(
        self, risk_field: np.ndarray, min_risk: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Identify high-risk spatial hotspots in the risk field.

        Returns:
            List of dicts with 'row', 'col', 'risk', 'level'.
        """
        hotspots = []
        H, W = risk_field.shape

        for i in range(H):
            for j in range(W):
                if risk_field[i, j] >= min_risk:
                    hotspots.append({
                        "row": i,
                        "col": j,
                        "risk": float(risk_field[i, j]),
                        "level": self._classify_risk(risk_field[i, j]).value,
                        "region": f"R{i}_{j}",
                    })

        # Sort by risk descending
        hotspots.sort(key=lambda h: h["risk"], reverse=True)
        return hotspots[:20]  # top 20 hotspots

    def render_heatmap(
        self,
        risk_field: np.ndarray,
        overlay_frame: Optional[np.ndarray] = None,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Render a colored risk heatmap, optionally overlaid on a frame.

        Args:
            risk_field: (H, W) risk values in [0, 1].
            overlay_frame: Optional BGR frame to overlay on.
            alpha: Overlay blend factor.

        Returns:
            BGR heatmap image.
        """
        colormap_map = {
            "jet": cv2.COLORMAP_JET,
            "hot": cv2.COLORMAP_HOT,
            "inferno": cv2.COLORMAP_INFERNO,
            "turbo": cv2.COLORMAP_TURBO,
        }
        cm = colormap_map.get(self.colormap, cv2.COLORMAP_JET)

        # Scale to target resolution
        risk_resized = cv2.resize(
            risk_field.astype(np.float32),
            self.heatmap_resolution,
            interpolation=cv2.INTER_LINEAR,
        )

        # Gaussian smoothing
        if self.smoothing_sigma > 0:
            ksize = int(self.smoothing_sigma * 6) | 1  # ensure odd
            risk_resized = cv2.GaussianBlur(
                risk_resized, (ksize, ksize), self.smoothing_sigma
            )

        # Convert to uint8 heatmap
        risk_uint8 = (np.clip(risk_resized, 0, 1) * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(risk_uint8, cm)

        # Overlay if frame provided
        if overlay_frame is not None:
            frame_resized = cv2.resize(overlay_frame, self.heatmap_resolution)
            heatmap = cv2.addWeighted(frame_resized, 1 - alpha, heatmap, alpha, 0)

        return heatmap

    def reset(self):
        """Clear temporal history."""
        self._history.clear()
