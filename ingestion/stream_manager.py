"""
Stream Manager
==============
Orchestrates multiple video sources (cameras, RTSP, drones, files)
and provides a unified frame interface.
"""

import cv2
import time
import numpy as np
from typing import Optional, Tuple, Generator, List, Dict, Any
from threading import Thread, Event
from queue import Queue, Full, Empty
from loguru import logger

from .camera_stream import CameraStream, CameraConfig
from .rtsp_handler import RTSPHandler, RTSPConfig
from .drone_feed import DroneFeed, DroneConfig


class FileSource:
    """Video file source handler."""

    def __init__(self, path: str, fps: int = 30, loop: bool = False):
        self.path = path
        self.fps = fps
        self.loop = loop
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_count = 0

    def start(self) -> bool:
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            logger.error(f"Cannot open video file: {self.path}")
            return False
        logger.info(f"File source opened: {self.path}")
        return True

    def read(self) -> Optional[Tuple[np.ndarray, dict]]:
        if self._cap is None or not self._cap.isOpened():
            return None
        ret, frame = self._cap.read()
        if not ret:
            if self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self._cap.read()
                if not ret:
                    return None
            else:
                return None
        self._frame_count += 1
        meta = {
            "frame_id": self._frame_count,
            "timestamp": time.time(),
            "source": f"file_{self.path}",
            "resolution": frame.shape[:2],
        }
        return frame, meta

    def stop(self):
        if self._cap:
            self._cap.release()

    @property
    def is_active(self) -> bool:
        return self._cap is not None and self._cap.isOpened()


class StreamManager:
    """
    Unified stream manager that aggregates frames from multiple sources.
    
    Usage:
        manager = StreamManager(config)
        manager.start()
        for frame, meta in manager.frames():
            pipeline.process(frame, meta)
        manager.stop()
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._sources: List[Any] = []
        self._output_queue: Queue = Queue(maxsize=200)
        self._stop_event = Event()
        self._threads: List[Thread] = []
        self._total_frames = 0

    def add_camera(self, config: CameraConfig) -> None:
        stream = CameraStream(config)
        self._sources.append(("camera", stream))

    def add_rtsp(self, config: RTSPConfig) -> None:
        handler = RTSPHandler(config)
        self._sources.append(("rtsp", handler))

    def add_drone(self, config: DroneConfig) -> None:
        feed = DroneFeed(config)
        self._sources.append(("drone", feed))

    def add_file(self, path: str, fps: int = 30, loop: bool = False) -> None:
        source = FileSource(path, fps, loop)
        self._sources.append(("file", source))

    def start(self) -> None:
        """Start all registered sources."""
        for source_type, source in self._sources:
            if source.start():
                t = Thread(
                    target=self._source_reader,
                    args=(source_type, source),
                    daemon=True,
                )
                t.start()
                self._threads.append(t)
                logger.info(f"Started {source_type} source")
            else:
                logger.error(f"Failed to start {source_type} source")

    def _source_reader(self, source_type: str, source: Any) -> None:
        """Read frames from a source and put them in the unified queue."""
        if source_type == "file":
            interval = 1.0 / source.fps
            while not self._stop_event.is_set() and source.is_active:
                result = source.read()
                if result is None:
                    break
                frame, meta = result
                self._enqueue(frame, meta)
                time.sleep(interval)
        else:
            for frame, meta in source.frames():
                if self._stop_event.is_set():
                    break
                self._enqueue(frame, meta)

    def _enqueue(self, frame: np.ndarray, meta: dict) -> None:
        try:
            self._output_queue.put_nowait((frame, meta))
            self._total_frames += 1
        except Full:
            try:
                self._output_queue.get_nowait()
                self._output_queue.put_nowait((frame, meta))
                self._total_frames += 1
            except Exception:
                pass

    def frames(self) -> Generator[Tuple[np.ndarray, dict], None, None]:
        """Unified generator across all sources."""
        while not self._stop_event.is_set():
            try:
                yield self._output_queue.get(timeout=0.1)
            except Empty:
                continue

    def stop(self) -> None:
        self._stop_event.set()
        for _, source in self._sources:
            source.stop()
        for t in self._threads:
            t.join(timeout=3.0)
        logger.info(f"StreamManager stopped. Total frames: {self._total_frames}")

    @property
    def source_count(self) -> int:
        return len(self._sources)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
