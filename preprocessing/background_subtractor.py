"""
Background Subtractor
=====================
Motion-aware background subtraction for foreground extraction.
"""

import cv2
import numpy as np
from typing import Optional, Dict, Any, Tuple
from loguru import logger


class BackgroundSubtractor:
    """Background subtraction using MOG2 or KNN for motion isolation."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.method = cfg.get("method", "mog2")
        history = cfg.get("history", 500)
        threshold = cfg.get("threshold", 16)
        detect_shadows = cfg.get("detect_shadows", True)

        if self.method == "mog2":
            self._subtractor = cv2.createBackgroundSubtractorMOG2(
                history=history,
                varThreshold=threshold,
                detectShadows=detect_shadows,
            )
        else:
            self._subtractor = cv2.createBackgroundSubtractorKNN(
                history=history,
                dist2Threshold=threshold,
                detectShadows=detect_shadows,
            )

        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        logger.info(f"BackgroundSubtractor initialized: method={self.method}")

    def apply(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply background subtraction.
        
        Returns:
            (foreground_mask, cleaned_mask) - raw and morphologically cleaned masks
        """
        fg_mask = self._subtractor.apply(frame)

        # Clean up mask
        cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self._kernel)
        cleaned = cv2.threshold(cleaned, 200, 255, cv2.THRESH_BINARY)[1]

        return fg_mask, cleaned

    def extract_foreground(self, frame: np.ndarray) -> np.ndarray:
        """Extract foreground region from frame."""
        _, mask = self.apply(frame)
        return cv2.bitwise_and(frame, frame, mask=mask)
