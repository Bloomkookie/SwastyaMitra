"""
Utility Functions
==================
Shared helpers for device detection, timing, image conversion,
and array operations used across all pipeline modules.
"""

import time
import functools
import numpy as np
from typing import Optional, Tuple, Callable
from loguru import logger


def get_device() -> str:
    """Detect best available compute device."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            logger.debug(f"CUDA device: {name}")
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def timer(func: Callable) -> Callable:
    """Decorator to log function execution time."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = (time.perf_counter() - t0) * 1000
        logger.debug(f"{func.__qualname__}: {elapsed:.1f}ms")
        return result
    return wrapper


def resize_with_aspect(
    image: np.ndarray,
    target_size: Tuple[int, int],
    pad_color: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Resize image preserving aspect ratio with letterbox padding.

    Args:
        image: Input BGR image.
        target_size: (width, height) target dimensions.
        pad_color: Padding fill color.

    Returns:
        (resized_image, scale_factor, (pad_x, pad_y))
    """
    import cv2

    tw, th = target_size
    h, w = image.shape[:2]

    scale = min(tw / w, th / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((th, tw, 3), pad_color, dtype=np.uint8)
    px = (tw - nw) // 2
    py = (th - nh) // 2
    canvas[py : py + nh, px : px + nw] = resized

    return canvas, scale, (px, py)


def normalize_grid(grid: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Min-max normalize a 2D grid to [0, 1]."""
    g_min, g_max = grid.min(), grid.max()
    if g_max - g_min < eps:
        return np.zeros_like(grid)
    return (grid - g_min) / (g_max - g_min)


def frame_to_tensor(frame: np.ndarray) -> "torch.Tensor":
    """Convert BGR frame to normalized (C, H, W) PyTorch tensor."""
    import torch
    import cv2

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


def overlay_text(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int] = (10, 30),
    color: Tuple[int, int, int] = (0, 255, 0),
    scale: float = 0.7,
    thickness: int = 2,
) -> np.ndarray:
    """Draw text with background onto a frame."""
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = position
    cv2.rectangle(frame, (x - 2, y - th - 6), (x + tw + 2, y + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness)
    return frame


class FPSTracker:
    """Tracks real-time frames-per-second with smoothing."""

    def __init__(self, window_size: int = 30):
        self._timestamps = []
        self._window = window_size

    def tick(self) -> float:
        """Record a frame and return current FPS."""
        now = time.time()
        self._timestamps.append(now)
        if len(self._timestamps) > self._window:
            self._timestamps.pop(0)

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed
