"""
Test Suite — Preprocessing
============================
Tests for frame preprocessor, background subtractor, and sampler.
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestFramePreprocessor:
    """Tests for the frame preprocessing pipeline."""

    def setup_method(self):
        from preprocessing.preprocessor import FramePreprocessor
        self.preprocessor = FramePreprocessor({
            "target_size": [320, 320],
            "denoise": {"method": "gaussian", "kernel_size": 3, "sigma": 0.5},
            "normalize": {"method": "clahe", "clip_limit": 2.0},
        })

    def test_resize(self):
        """Frames are resized to target dimensions."""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        processed, meta = self.preprocessor.process(frame)
        assert processed.shape == (320, 320, 3)
        assert meta["preprocessed"] is True

    def test_output_dtype(self):
        """Output remains uint8 BGR image."""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        processed, _ = self.preprocessor.process(frame)
        assert processed.dtype == np.uint8

    def test_counter_increments(self):
        """Processed count increments on each call."""
        frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        start_count = self.preprocessor.processed_count
        self.preprocessor.process(frame)
        self.preprocessor.process(frame)
        assert self.preprocessor.processed_count == start_count + 2

    def test_already_correct_size(self):
        """No-op resize when frame is already target size."""
        frame = np.random.randint(0, 255, (320, 320, 3), dtype=np.uint8)
        processed, _ = self.preprocessor.process(frame)
        assert processed.shape == (320, 320, 3)


class TestFrameSampler:
    """Tests for the frame sampling strategies."""

    def test_uniform_sampling(self):
        """Uniform sampler processes every Nth frame."""
        from preprocessing.frame_sampler import FrameSampler
        sampler = FrameSampler({"strategy": "uniform", "rate": 3})
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        results = [sampler.should_process(frame) for _ in range(9)]
        # Frames 3, 6, 9 should be True (1-indexed counter % 3 == 0)
        assert results[2] is True   # frame 3
        assert results[5] is True   # frame 6
        assert results[0] is False  # frame 1

    def test_reset(self):
        """Reset clears the frame counter."""
        from preprocessing.frame_sampler import FrameSampler
        sampler = FrameSampler({"strategy": "uniform", "rate": 2})
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        sampler.should_process(frame)
        sampler.should_process(frame)
        sampler.reset()

        # After reset, counter should be back to 0
        assert sampler._counter == 0


class TestBackgroundSubtractor:
    """Tests for the background subtractor."""

    def test_init_default(self):
        """BackgroundSubtractor initializes with default params."""
        from preprocessing.background_subtractor import BackgroundSubtractor
        bs = BackgroundSubtractor()
        assert bs is not None

    def test_foreground_mask_shape(self):
        """Foreground mask has same spatial dims as input."""
        from preprocessing.background_subtractor import BackgroundSubtractor
        bs = BackgroundSubtractor({"method": "mog2"})
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        raw_mask, mask = bs.apply(frame)
        assert mask.shape == (240, 320)
