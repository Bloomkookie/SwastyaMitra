"""
MODULE 3: Self-Supervised Representation Learning
===================================================
DINOv2-based feature extraction with FAISS clustering.
"""

from .dino_encoder import DINOv2Encoder
from .ssl_augmentations import SSLAugmentations
from .feature_cluster import FeatureClusterer

__all__ = ["DINOv2Encoder", "SSLAugmentations", "FeatureClusterer"]
