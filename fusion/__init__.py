"""
MODULE 6: Multi-Modal Feature Fusion
======================================
Attention-based fusion of DINOv2, YOLOv8, CSRNet,
optical flow, and GNN features into a unified representation.
"""

from .fusion_module import MultiModalFusion

__all__ = ["MultiModalFusion"]
