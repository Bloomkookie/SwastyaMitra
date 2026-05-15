"""
MODULE 1: Data Acquisition Layer
=================================
Real-time video ingestion from multiple sources:
CCTV, drones, RTSP streams, IP cameras, and file inputs.
"""

from .camera_stream import CameraStream
from .rtsp_handler import RTSPHandler
from .drone_feed import DroneFeed
from .kafka_producer import FrameProducer
from .stream_manager import StreamManager

__all__ = [
    "CameraStream",
    "RTSPHandler", 
    "DroneFeed",
    "FrameProducer",
    "StreamManager",
]
