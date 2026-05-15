"""
MODULE 2: Preprocessing Pipeline
=================================
Frame preprocessing with denoising, normalization,
background subtraction, and adaptive sampling.
"""

from .preprocessor import FramePreprocessor
from .background_subtractor import BackgroundSubtractor
from .frame_sampler import FrameSampler

__all__ = [
    "FramePreprocessor",
    "BackgroundSubtractor",
    "FrameSampler",
]
