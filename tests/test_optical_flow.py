"""
Test Suite — Optical Flow
"""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestOpticalFlowEstimator:
    def setup_method(self):
        from feature_extraction.optical_flow import OpticalFlowEstimator
        self.est = OpticalFlowEstimator({"optical_flow": {"method": "farneback"}})

    def test_first_frame_zero(self):
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        r = self.est.estimate(frame)
        assert r["has_motion"] is False
        assert r["flow"].shape == (240, 320, 2)

    def test_second_frame_flow(self):
        f1 = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        f2 = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        self.est.estimate(f1)
        r = self.est.estimate(f2)
        assert r["flow"].shape == (240, 320, 2)
        assert r["magnitude"].shape == (240, 320)

    def test_regional_velocities(self):
        f1 = np.zeros((240, 320, 3), dtype=np.uint8)
        f2 = np.ones((240, 320, 3), dtype=np.uint8) * 128
        self.est.estimate(f1)
        r = self.est.estimate(f2)
        reg = self.est.get_regional_velocities(r["flow"], grid_size=(4, 4))
        assert reg["mean_velocity"].shape == (4, 4)

    def test_reset(self):
        self.est.estimate(np.zeros((100, 100, 3), dtype=np.uint8))
        self.est.reset()
        assert self.est._prev_gray is None
