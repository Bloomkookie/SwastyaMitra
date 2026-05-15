"""
Frame Preprocessor
==================
Core preprocessing: resize, denoise, normalize, CLAHE enhancement.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Dict, Any
from loguru import logger


class FramePreprocessor:
    """
    Production frame preprocessor with configurable pipeline stages.
    
    Pipeline: Resize → Denoise → Normalize → CLAHE → Output
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.target_size = tuple(self.config.get("target_size", [640, 640]))
        
        # Denoise config
        denoise_cfg = self.config.get("denoise", {})
        self.denoise_method = denoise_cfg.get("method", "gaussian")
        self.denoise_kernel = denoise_cfg.get("kernel_size", 5)
        self.denoise_sigma = denoise_cfg.get("sigma", 1.0)
        
        # Normalize config
        norm_cfg = self.config.get("normalize", {})
        self.norm_method = norm_cfg.get("method", "clahe")
        self.clip_limit = norm_cfg.get("clip_limit", 2.0)
        self.tile_grid = tuple(norm_cfg.get("tile_grid_size", [8, 8]))
        
        # CLAHE instance
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid
        )
        
        self._processed_count = 0
        logger.info(f"Preprocessor initialized: target={self.target_size}, denoise={self.denoise_method}")

    def process(self, frame: np.ndarray, metadata: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        """
        Run full preprocessing pipeline on a frame.
        
        Returns:
            Tuple of (processed_frame, updated_metadata)
        """
        meta = metadata or {}
        
        # 1. Resize
        frame = self._resize(frame)
        
        # 2. Denoise
        frame = self._denoise(frame)
        
        # 3. Normalize / CLAHE
        frame = self._normalize(frame)
        
        self._processed_count += 1
        meta["preprocessed"] = True
        meta["preprocessed_size"] = frame.shape[:2]
        
        return frame, meta

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        """Resize frame to target dimensions."""
        h, w = frame.shape[:2]
        th, tw = self.target_size
        if (h, w) != (th, tw):
            frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LINEAR)
        return frame

    def _denoise(self, frame: np.ndarray) -> np.ndarray:
        """Apply denoising filter."""
        if self.denoise_method == "gaussian":
            k = self.denoise_kernel
            return cv2.GaussianBlur(frame, (k, k), self.denoise_sigma)
        elif self.denoise_method == "bilateral":
            return cv2.bilateralFilter(frame, self.denoise_kernel, 75, 75)
        elif self.denoise_method == "nlmeans":
            return cv2.fastNlMeansDenoisingColored(frame, None, 10, 10, 7, 21)
        return frame

    def _normalize(self, frame: np.ndarray) -> np.ndarray:
        """Apply normalization / contrast enhancement."""
        if self.norm_method == "clahe":
            # Apply CLAHE to L channel in LAB color space
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l_channel = lab[:, :, 0]
            l_channel = self._clahe.apply(l_channel)
            lab[:, :, 0] = l_channel
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        elif self.norm_method == "histogram":
            channels = cv2.split(frame)
            eq_channels = [cv2.equalizeHist(ch) for ch in channels]
            return cv2.merge(eq_channels)
        return frame

    def to_tensor(self, frame: np.ndarray) -> "torch.Tensor":
        """Convert preprocessed frame to PyTorch tensor (C, H, W), normalized [0,1]."""
        import torch
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
        return tensor

    @property
    def processed_count(self) -> int:
        return self._processed_count
