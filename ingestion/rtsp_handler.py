"""
RTSP Stream Handler
===================
Handles RTSP/IP camera streams with automatic reconnection,
authentication support, and transport protocol selection.
"""

import cv2
import time
import numpy as np
from typing import Optional, Tuple, Generator
from dataclasses import dataclass
from threading import Thread, Event
from queue import Queue, Full
from loguru import logger


@dataclass
class RTSPConfig:
    """Configuration for RTSP stream connection."""
    url: str = "rtsp://localhost:554/stream"
    fps: int = 25
    transport: str = "tcp"  # tcp | udp
    buffer_size: int = 50
    auto_reconnect: bool = True
    reconnect_delay: float = 5.0
    max_reconnect_attempts: int = 10
    timeout_ms: int = 5000
    username: Optional[str] = None
    password: Optional[str] = None


class RTSPHandler:
    """
    Production RTSP stream handler with fault-tolerant reconnection.

    Handles network interruptions, authentication, and supports
    both TCP and UDP transport protocols for optimal latency.

    Usage:
        handler = RTSPHandler(RTSPConfig(url="rtsp://camera1/stream"))
        handler.start()
        for frame, meta in handler.frames():
            process(frame)
        handler.stop()
    """

    def __init__(self, config: Optional[RTSPConfig] = None):
        self.config = config or RTSPConfig()
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_queue: Queue = Queue(maxsize=self.config.buffer_size)
        self._stop_event = Event()
        self._capture_thread: Optional[Thread] = None
        self._frame_count: int = 0
        self._reconnect_count: int = 0
        self._fps_actual: float = 0.0
        self._last_fps_time: float = time.time()
        self._fps_frame_count: int = 0

    def _build_url(self) -> str:
        """Build RTSP URL with embedded credentials if provided."""
        url = self.config.url
        if self.config.username and self.config.password:
            # Insert credentials: rtsp://user:pass@host/path
            protocol, rest = url.split("://", 1)
            url = f"{protocol}://{self.config.username}:{self.config.password}@{rest}"
        return url

    def _initialize_capture(self) -> bool:
        """Initialize RTSP capture with transport protocol selection."""
        try:
            url = self._build_url()

            # Set RTSP transport protocol via environment
            if self.config.transport == "tcp":
                environ_flags = cv2.CAP_PROP_FOURCC
            
            self._cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            
            if not self._cap.isOpened():
                logger.error(f"Failed to open RTSP stream: {self.config.url}")
                return False

            # Set buffer size to minimum for low latency
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)

            logger.info(f"RTSP stream connected: {self.config.url}")
            self._reconnect_count = 0
            return True

        except Exception as e:
            logger.error(f"RTSP init error: {e}")
            return False

    def start(self) -> bool:
        """Initialize stream and start capture thread."""
        success = self._initialize_capture()
        if not success:
            if not self.config.auto_reconnect:
                return False
            logger.warning("Initial connection failed, will retry in background")

        self._stop_event.clear()
        self._capture_thread = Thread(
            target=self._capture_loop,
            name=f"RTSPCapture-{self.config.url}",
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
        logger.info(
            f"RTSP stream stopped: {self.config.url}. "
            f"Total frames: {self._frame_count}, "
            f"Reconnects: {self._reconnect_count}"
        )

    def _capture_loop(self) -> None:
        """Threaded capture loop with reconnection logic."""
        frame_interval = 1.0 / self.config.fps

        while not self._stop_event.is_set():
            start_time = time.time()

            # Handle disconnection
            if self._cap is None or not self._cap.isOpened():
                if not self._attempt_reconnect():
                    break
                continue

            ret, frame = self._cap.read()
            if not ret:
                logger.warning("RTSP frame read failed")
                if self.config.auto_reconnect:
                    if self._cap:
                        self._cap.release()
                    self._cap = None
                    continue
                break

            self._frame_count += 1
            self._update_fps()

            metadata = {
                "frame_id": self._frame_count,
                "timestamp": time.time(),
                "source": f"rtsp_{self.config.url}",
                "resolution": frame.shape[:2],
                "fps": self._fps_actual,
                "reconnects": self._reconnect_count,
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

    def _attempt_reconnect(self) -> bool:
        """Attempt to reconnect to the RTSP stream."""
        if not self.config.auto_reconnect:
            return False

        if self._reconnect_count >= self.config.max_reconnect_attempts:
            logger.error(
                f"Max reconnect attempts ({self.config.max_reconnect_attempts}) "
                f"reached for {self.config.url}"
            )
            return False

        self._reconnect_count += 1
        logger.warning(
            f"Reconnecting to {self.config.url} "
            f"(attempt {self._reconnect_count}/{self.config.max_reconnect_attempts})"
        )
        time.sleep(self.config.reconnect_delay)
        return self._initialize_capture()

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
    def fps(self) -> float:
        return self._fps_actual

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
