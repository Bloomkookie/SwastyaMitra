"""
MODULE 4: Feature Extraction
==============================
Multi-modal feature extraction: YOLOv8 crowd detection,
CSRNet density estimation, and optical flow motion analysis.
"""

from .yolo_detector import YOLOCrowdDetector
from .csrnet_density import CSRNetDensityEstimator
from .optical_flow import OpticalFlowEstimator

__all__ = ["YOLOCrowdDetector", "CSRNetDensityEstimator", "OpticalFlowEstimator"]
