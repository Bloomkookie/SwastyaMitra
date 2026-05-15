"""
Frame Sampler
=============
Intelligent frame sampling strategies: uniform, keyframe, and adaptive.
"""

import cv2
import numpy as np
from typing import Optional, Dict, Any, Tuple
from loguru import logger


class FrameSampler:
    """Reduces frame rate intelligently to optimize processing throughput."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.strategy = cfg.get("strategy", "uniform")
        self.rate = cfg.get("rate", 5)  # 1 frame every N frames
        self._counter = 0
        self._prev_frame = None
        self._change_threshold = 30.0  # for adaptive sampling
        logger.info(f"FrameSampler: strategy={self.strategy}, rate={self.rate}")

    def should_process(self, frame: np.ndarray) -> bool:
        """Determine if this frame should be processed."""
        self._counter += 1

        if self.strategy == "uniform":
            return self._counter % self.rate == 0

        elif self.strategy == "keyframe":
            return self._is_keyframe(frame)

        elif self.strategy == "adaptive":
            return self._adaptive_check(frame)

        return True

    def _is_keyframe(self, frame: np.ndarray) -> bool:
        """Detect scene changes using histogram difference."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_frame is None:
            self._prev_frame = gray
            return True

        hist_curr = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_prev = cv2.calcHist([self._prev_frame], [0], None, [256], [0, 256])
        diff = cv2.compareHist(hist_curr, hist_prev, cv2.HISTCMP_BHATTACHARYYA)

        self._prev_frame = gray
        return diff > 0.3  # significant scene change

    def _adaptive_check(self, frame: np.ndarray) -> bool:
        """Adaptive: process more frames when scene is changing."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_frame is None:
            self._prev_frame = gray
            return True

        diff = cv2.absdiff(gray, self._prev_frame)
        mean_diff = np.mean(diff)
        self._prev_frame = gray

        if mean_diff > self._change_threshold:
            return True  # high motion → process every frame
        return self._counter % self.rate == 0

    def reset(self):
        self._counter = 0
        self._prev_frame = None
