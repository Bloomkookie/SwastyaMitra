"""
YOLOv8 Crowd Detector
======================
Person detection and counting using Ultralytics YOLOv8.
Provides bounding boxes, centroids, and per-region counts.
"""

import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class Detection:
    """Single person detection."""
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    centroid: Tuple[float, float] = (0.0, 0.0)
    track_id: Optional[int] = None

    def __post_init__(self):
        x1, y1, x2, y2 = self.bbox
        self.centroid = ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass
class DetectionResult:
    """Result from a single frame detection."""
    detections: List[Detection] = field(default_factory=list)
    count: int = 0
    frame_id: int = 0
    processing_time_ms: float = 0.0
    grid_counts: Optional[np.ndarray] = None  # (H, W) region counts

    def __post_init__(self):
        self.count = len(self.detections)


class YOLOCrowdDetector:
    """
    YOLOv8-based person detector for crowd counting and localization.

    Provides:
    - Per-frame person bounding boxes
    - Centroid extraction for graph nodes
    - Grid-based region counting for density maps
    - Optional ByteTrack multi-object tracking
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        yolo_cfg = cfg.get("yolo", cfg)
        self.model_path = yolo_cfg.get("model", "yolov8m.pt")
        self.confidence = yolo_cfg.get("confidence", 0.25)
        self.iou_threshold = yolo_cfg.get("iou_threshold", 0.45)
        self.classes = yolo_cfg.get("classes", [0])  # person = 0
        self.device = yolo_cfg.get("device", "auto")
        self.grid_size = cfg.get("grid_size", (8, 8))

        self.model = None
        self._load_model()

    def _load_model(self):
        """Load YOLOv8 model from Ultralytics."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            device = self.device
            if device == "auto":
                import torch
                if torch.cuda.is_available():
                    device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            self._device = device
            logger.info(f"YOLOv8 loaded: {self.model_path}, device={device}")
        except ImportError:
            logger.error("ultralytics not installed — pip install ultralytics")
            self.model = None

    def detect(self, frame: np.ndarray, frame_id: int = 0) -> DetectionResult:
        """
        Run detection on a single frame.

        Args:
            frame: BGR image as numpy array (H, W, 3).
            frame_id: Frame sequence number.

        Returns:
            DetectionResult with bounding boxes and counts.
        """
        import time
        t0 = time.perf_counter()

        if self.model is None:
            return DetectionResult(frame_id=frame_id)

        results = self.model.predict(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            classes=self.classes,
            device=self._device,
            verbose=False,
        )

        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy().tolist()
                conf = float(boxes.conf[i].cpu())
                track_id = int(boxes.id[i].cpu()) if boxes.id is not None else None
                detections.append(Detection(
                    bbox=tuple(bbox),
                    confidence=conf,
                    track_id=track_id,
                ))

        elapsed = (time.perf_counter() - t0) * 1000

        result = DetectionResult(
            detections=detections,
            frame_id=frame_id,
            processing_time_ms=elapsed,
        )

        # Compute grid counts
        result.grid_counts = self._compute_grid_counts(
            detections, frame.shape[:2]
        )

        return result

    def detect_with_tracking(self, frame: np.ndarray, frame_id: int = 0) -> DetectionResult:
        """Run detection with ByteTrack multi-object tracking."""
        import time
        t0 = time.perf_counter()

        if self.model is None:
            return DetectionResult(frame_id=frame_id)

        results = self.model.track(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            classes=self.classes,
            device=self._device,
            persist=True,
            verbose=False,
        )

        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy().tolist()
                conf = float(boxes.conf[i].cpu())
                track_id = int(boxes.id[i].cpu()) if boxes.id is not None else None
                detections.append(Detection(
                    bbox=tuple(bbox),
                    confidence=conf,
                    track_id=track_id,
                ))

        elapsed = (time.perf_counter() - t0) * 1000

        result = DetectionResult(
            detections=detections,
            frame_id=frame_id,
            processing_time_ms=elapsed,
        )
        result.grid_counts = self._compute_grid_counts(
            detections, frame.shape[:2]
        )
        return result

    def _compute_grid_counts(
        self, detections: List[Detection], frame_shape: Tuple[int, int]
    ) -> np.ndarray:
        """
        Count detections per grid cell.

        Args:
            detections: List of Detection objects.
            frame_shape: (height, width) of the frame.

        Returns:
            (grid_h, grid_w) array of integer counts.
        """
        gh, gw = self.grid_size
        H, W = frame_shape
        grid = np.zeros((gh, gw), dtype=np.int32)

        cell_h = H / gh
        cell_w = W / gw

        for det in detections:
            cx, cy = det.centroid
            row = min(int(cy / cell_h), gh - 1)
            col = min(int(cx / cell_w), gw - 1)
            grid[row, col] += 1

        return grid

    def get_centroids(self, result: DetectionResult) -> np.ndarray:
        """Extract centroids as (N, 2) array from a detection result."""
        if not result.detections:
            return np.empty((0, 2), dtype=np.float32)
        return np.array(
            [d.centroid for d in result.detections], dtype=np.float32
        )
