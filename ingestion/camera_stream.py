"""
Camera Stream Handler
=====================
Captures video frames from local webcams and USB cameras.
Supports configurable FPS, resolution, and frame buffering.
"""

import cv2
import time
import numpy as np
from typing import Optional, Tuple, Generator
from dataclasses import dataclass, field
from threading import Thread, Event
from queue import Queue, Full
from loguru import logger


@dataclass
class CameraConfig:
    """Configuration for camera capture."""
    device_id: int = 0
    fps: int = 30
    resolution: Tuple[int, int] = (1920, 1080)
    buffer_size: int = 30
    auto_reconnect: bool = True
    reconnect_delay: float = 5.0


class CameraStream:
    """
    High-performance camera stream with threaded capture
    and automatic reconnection support.
    
    Usage:
        stream = CameraStream(CameraConfig(device_id=0))
        stream.start()
        
        for frame, metadata in stream.frames():
            process(frame)
        
        stream.stop()
    """
    
    def __init__(self, config: Optional[CameraConfig] = None):
        self.config = config or CameraConfig()
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_queue: Queue = Queue(maxsize=self.config.buffer_size)
        self._stop_event = Event()
        self._capture_thread: Optional[Thread] = None
        self._frame_count: int = 0
        self._fps_actual: float = 0.0
        self._last_fps_time: float = time.time()
        self._fps_frame_count: int = 0
        
    def start(self) -> bool:
        """Initialize camera and start capture thread."""
        success = self._initialize_capture()
        if not success:
            logger.error(f"Failed to initialize camera {self.config.device_id}")
            return False
        
        self._stop_event.clear()
        self._capture_thread = Thread(
            target=self._capture_loop,
            name=f"CameraCapture-{self.config.device_id}",
            daemon=True
        )
        self._capture_thread.start()
        logger.info(f"Camera {self.config.device_id} started at {self.config.resolution}")
        return True
    
    def stop(self) -> None:
        """Stop capture and release resources."""
        self._stop_event.set()
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=5.0)
        if self._cap:
            self._cap.release()
        logger.info(f"Camera {self.config.device_id} stopped. Total frames: {self._frame_count}")
    
    def _initialize_capture(self) -> bool:
        """Initialize OpenCV VideoCapture."""
        try:
            self._cap = cv2.VideoCapture(self.config.device_id)
            if not self._cap.isOpened():
                return False
            
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.resolution[0])
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.resolution[1])
            self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            return True
        except Exception as e:
            logger.error(f"Camera init error: {e}")
            return False
    
    def _capture_loop(self) -> None:
        """Threaded capture loop with FPS tracking."""
        frame_interval = 1.0 / self.config.fps
        
        while not self._stop_event.is_set():
            start_time = time.time()
            
            if self._cap is None or not self._cap.isOpened():
                if self.config.auto_reconnect:
                    logger.warning("Camera disconnected, attempting reconnect...")
                    time.sleep(self.config.reconnect_delay)
                    self._initialize_capture()
                    continue
                else:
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
                "source": f"camera_{self.config.device_id}",
                "resolution": frame.shape[:2],
                "fps": self._fps_actual,
            }
            
            try:
                self._frame_queue.put_nowait((frame, metadata))
            except Full:
                # Drop oldest frame to prevent lag
                try:
                    self._frame_queue.get_nowait()
                    self._frame_queue.put_nowait((frame, metadata))
                except Exception:
                    pass
            
            # Frame rate limiting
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
        """
        Generator yielding (frame, metadata) tuples.
        
        Yields:
            tuple: (numpy array frame, metadata dict)
        """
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
        return not self._stop_event.is_set() and self._cap is not None
    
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
