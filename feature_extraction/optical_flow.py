"""
Optical Flow Estimator
======================
Motion field estimation using Farnebäck or RAFT methods.
Provides velocity magnitudes and direction fields for crowd flow analysis.
"""

import cv2
import numpy as np
from typing import Optional, Dict, Any, Tuple
from loguru import logger


class OpticalFlowEstimator:
    """
    Optical flow estimation for crowd motion analysis.

    Provides:
    - Dense flow fields (u, v) per pixel
    - Magnitude and direction maps
    - Regional velocity statistics for risk computation
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        flow_cfg = cfg.get("optical_flow", cfg)
        self.method = flow_cfg.get("method", "farneback")
        self.params = flow_cfg.get("params", {})

        # Farnebäck defaults
        self.pyr_scale = self.params.get("pyr_scale", 0.5)
        self.levels = self.params.get("levels", 3)
        self.winsize = self.params.get("winsize", 15)
        self.iterations = self.params.get("iterations", 3)
        self.poly_n = self.params.get("poly_n", 5)
        self.poly_sigma = self.params.get("poly_sigma", 1.2)

        self._prev_gray: Optional[np.ndarray] = None
        self._raft_model = None

        if self.method == "raft":
            self._load_raft()

        logger.info(f"OpticalFlowEstimator initialized: method={self.method}")

    def _load_raft(self):
        """Load RAFT optical flow model from torchvision."""
        try:
            import torch
            from torchvision.models.optical_flow import raft_large, Raft_Large_Weights

            weights = Raft_Large_Weights.DEFAULT
            self._raft_model = raft_large(weights=weights)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._raft_model = self._raft_model.to(device).eval()
            self._raft_transforms = weights.transforms()
            self._raft_device = device
            logger.info(f"RAFT model loaded on {device}")
        except Exception as e:
            logger.warning(f"RAFT unavailable ({e}), falling back to Farnebäck")
            self.method = "farneback"

    def estimate(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Estimate optical flow between the previous frame and current frame.

        Args:
            frame: BGR image (H, W, 3).

        Returns:
            Dict with 'flow' (H, W, 2), 'magnitude', 'direction',
            'mean_velocity', 'max_velocity'.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None:
            self._prev_gray = gray
            h, w = gray.shape
            return {
                "flow": np.zeros((h, w, 2), dtype=np.float32),
                "magnitude": np.zeros((h, w), dtype=np.float32),
                "direction": np.zeros((h, w), dtype=np.float32),
                "mean_velocity": 0.0,
                "max_velocity": 0.0,
                "has_motion": False,
            }

        if self.method == "raft":
            flow = self._estimate_raft(self._prev_gray, gray)
        else:
            flow = self._estimate_farneback(self._prev_gray, gray)

        self._prev_gray = gray

        # Compute magnitude and direction
        mag, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        return {
            "flow": flow,
            "magnitude": mag,
            "direction": angle,
            "mean_velocity": float(np.mean(mag)),
            "max_velocity": float(np.max(mag)),
            "has_motion": float(np.mean(mag)) > 0.5,
        }

    def _estimate_farneback(
        self, prev_gray: np.ndarray, curr_gray: np.ndarray
    ) -> np.ndarray:
        """Dense optical flow using Farnebäck method."""
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            curr_gray,
            None,
            pyr_scale=self.pyr_scale,
            levels=self.levels,
            winsize=self.winsize,
            iterations=self.iterations,
            poly_n=self.poly_n,
            poly_sigma=self.poly_sigma,
            flags=0,
        )
        return flow

    def _estimate_raft(
        self, prev_gray: np.ndarray, curr_gray: np.ndarray
    ) -> np.ndarray:
        """Dense optical flow using RAFT deep model."""
        import torch

        # Convert to 3-channel tensors
        prev_rgb = cv2.cvtColor(prev_gray, cv2.COLOR_GRAY2RGB)
        curr_rgb = cv2.cvtColor(curr_gray, cv2.COLOR_GRAY2RGB)

        t_prev = torch.from_numpy(prev_rgb).permute(2, 0, 1).float().unsqueeze(0)
        t_curr = torch.from_numpy(curr_rgb).permute(2, 0, 1).float().unsqueeze(0)

        t_prev, t_curr = self._raft_transforms(t_prev, t_curr)
        t_prev = t_prev.to(self._raft_device)
        t_curr = t_curr.to(self._raft_device)

        with torch.no_grad():
            flow_list = self._raft_model(t_prev, t_curr)

        flow = flow_list[-1].squeeze().permute(1, 2, 0).cpu().numpy()

        # Resize back if needed
        if flow.shape[:2] != prev_gray.shape[:2]:
            flow = cv2.resize(flow, (prev_gray.shape[1], prev_gray.shape[0]))

        return flow

    def get_flow_visualization(
        self, flow: np.ndarray, scale: float = 1.0
    ) -> np.ndarray:
        """
        Create HSV visualization of the flow field.

        Args:
            flow: (H, W, 2) flow field.
            scale: Visualization scaling factor.

        Returns:
            BGR image (H, W, 3) of the flow visualization.
        """
        h, w = flow.shape[:2]
        hsv = np.zeros((h, w, 3), dtype=np.uint8)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(
            mag * scale, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def get_regional_velocities(
        self,
        flow: np.ndarray,
        grid_size: Tuple[int, int] = (8, 8),
    ) -> Dict[str, np.ndarray]:
        """
        Compute per-region velocity statistics on a grid.

        Returns:
            Dict with 'mean_velocity' (H_g, W_g), 'mean_direction' (H_g, W_g),
            'velocity_variance' (H_g, W_g).
        """
        H, W = flow.shape[:2]
        gh, gw = grid_size
        cell_h = H // gh
        cell_w = W // gw

        mean_vel = np.zeros((gh, gw), dtype=np.float32)
        mean_dir = np.zeros((gh, gw), dtype=np.float32)
        vel_var = np.zeros((gh, gw), dtype=np.float32)

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        for i in range(gh):
            for j in range(gw):
                y0, y1 = i * cell_h, (i + 1) * cell_h
                x0, x1 = j * cell_w, (j + 1) * cell_w
                region_mag = mag[y0:y1, x0:x1]
                region_ang = ang[y0:y1, x0:x1]
                mean_vel[i, j] = region_mag.mean()
                mean_dir[i, j] = region_ang.mean()
                vel_var[i, j] = region_ang.var()  # direction variance

        return {
            "mean_velocity": mean_vel,
            "mean_direction": mean_dir,
            "direction_variance": vel_var,
        }

    def reset(self):
        """Reset previous frame buffer."""
        self._prev_gray = None
