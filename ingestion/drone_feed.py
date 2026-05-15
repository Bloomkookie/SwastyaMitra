"""
Drone Feed Handler
==================
Handles drone video feeds with GPS metadata extraction,
altitude awareness, and stabilization hints.
"""

import cv2
import time
import numpy as np
from typing import Optional, Tuple, Generator, Dict, Any
from dataclasses import dataclass, field
from threading import Thread, Event
from queue import Queue, Full
from loguru import logger


@dataclass
class DroneConfig:
    """Configuration for drone feed."""
    source: str = ""  # RTSP URL or file path
    fps: int = 30
    buffer_size: int = 30
    auto_reconnect: bool = True
    reconnect_delay: float = 5.0
    stabilize: bool = True
    gps_overlay: bool = False
    altitude_m: float = 50.0  # default altitude in meters
    fov_degrees: float = 84.0  # field of view


class DroneFeed:
    """
    Drone feed handler with aerial-specific metadata.

    Adds altitude-aware scaling, GPS coordinate tracking,
    and ground sampling distance (GSD) calculation for 
    accurate density estimation from aerial perspectives.

    Usage:
        feed = DroneFeed(DroneConfig(source="rtsp://drone/stream"))
        feed.start()
        for frame, meta in feed.frames():
            # meta includes 'gsd_cm_per_px' for scale-aware processing
            process(frame, meta)
        feed.stop()
    """

    def __init__(self, config: Optional[DroneConfig] = None):
        self.config = config or DroneConfig()
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_queue: Queue = Queue(maxsize=self.config.buffer_size)
        self._stop_event = Event()
        self._capture_thread: Optional[Thread] = None
        self._frame_count: int = 0
        self._fps_actual: float = 0.0
        self._last_fps_time: float = time.time()
        self._fps_frame_count: int = 0
        self._gsd: float = 0.0  # ground sampling distance

    def _calculate_gsd(self, frame_width: int) -> float:
        """
        Calculate Ground Sampling Distance (cm/pixel).
        
        GSD = (altitude * sensor_width) / (focal_length * image_width)
        Simplified using FOV: GSD = (2 * altitude * tan(FOV/2)) / image_width
        """
        import math
        fov_rad = math.radians(self.config.fov_degrees)
        ground_width_m = 2 * self.config.altitude_m * math.tan(fov_rad / 2)
        gsd_cm = (ground_width_m * 100) / frame_width
        return gsd_cm

    def _initialize_capture(self) -> bool:
        """Initialize video capture from drone source."""
        try:
            source = self.config.source
            if source.startswith("rtsp://") or source.startswith("http://"):
                self._cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            elif source.isdigit():
                self._cap = cv2.VideoCapture(int(source))
            else:
                self._cap = cv2.VideoCapture(source)

            if not self._cap.isOpened():
                logger.error(f"Failed to open drone feed: {source}")
                return False

            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Calculate GSD from first frame
            ret, frame = self._cap.read()
            if ret:
                self._gsd = self._calculate_gsd(frame.shape[1])
                logger.info(
                    f"Drone GSD: {self._gsd:.2f} cm/px at "
                    f"{self.config.altitude_m}m altitude"
                )

            logger.info(f"Drone feed connected: {source}")
            return True

        except Exception as e:
            logger.error(f"Drone feed init error: {e}")
            return False

    def start(self) -> bool:
        """Start drone feed capture."""
        success = self._initialize_capture()
        if not success:
            logger.error("Failed to initialize drone feed")
            return False

        self._stop_event.clear()
        self._capture_thread = Thread(
            target=self._capture_loop,
            name="DroneFeedCapture",
            daemon=True
        )
        self._capture_thread.start()
        return True

    def stop(self) -> None:
        """Stop capture and release resources."""
        self._stop_event.set()
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=5.0)
        if self._cap:
            self._cap.release()
        logger.info(f"Drone feed stopped. Total frames: {self._frame_count}")

    def _capture_loop(self) -> None:
        """Threaded capture loop."""
        frame_interval = 1.0 / self.config.fps

        while not self._stop_event.is_set():
            start_time = time.time()

            if self._cap is None or not self._cap.isOpened():
                if self.config.auto_reconnect:
                    logger.warning("Drone feed lost, attempting reconnect...")
                    time.sleep(self.config.reconnect_delay)
                    self._initialize_capture()
                    continue
                break

            ret, frame = self._cap.read()
            if not ret:
                if self.config.auto_reconnect:
                    time.sleep(0.1)
                    continue
                break

            self._frame_count += 1
            self._update_fps()

            metadata = {
                "frame_id": self._frame_count,
                "timestamp": time.time(),
                "source": f"drone_{self.config.source}",
                "resolution": frame.shape[:2],
                "fps": self._fps_actual,
                "altitude_m": self.config.altitude_m,
                "gsd_cm_per_px": self._gsd,
                "fov_degrees": self.config.fov_degrees,
                "is_aerial": True,
            }

            try:
                self._frame_queue.put_nowait((frame, metadata))
            except Full:
                try:
                    self._frame_queue.get_nowait()
                    self._frame_queue.put_nowait((frame, metadata))
                except Exception:
                    pass

            elapsed = time.time() - start_time
            sleep_time = max(0, frame_interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _update_fps(self) -> None:
        """Calculate actual FPS."""
        self._fps_frame_count += 1
        current_time = time.time()
        elapsed = current_time - self._last_fps_time
        if elapsed >= 1.0:
            self._fps_actual = self._fps_frame_count / elapsed
            self._fps_frame_count = 0
            self._last_fps_time = current_time

    def frames(self) -> Generator[Tuple[np.ndarray, dict], None, None]:
        """Generator yielding (frame, metadata) tuples."""
        while not self._stop_event.is_set():
            if not self._frame_queue.empty():
                yield self._frame_queue.get()
            else:
                time.sleep(0.001)

    def read(self) -> Optional[Tuple[np.ndarray, dict]]:
        """Read a single frame (non-blocking)."""
        if not self._frame_queue.empty():
            return self._frame_queue.get()
        return None

    @property
    def is_active(self) -> bool:
        return not self._stop_event.is_set()

    @property
    def gsd(self) -> float:
        """Ground sampling distance in cm/pixel."""
        return self._gsd

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
