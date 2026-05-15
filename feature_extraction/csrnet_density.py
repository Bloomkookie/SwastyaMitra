"""
CSRNet Density Estimator
========================
Crowd density map estimation using a CSRNet-style dilated CNN.
Generates smooth continuous density maps from crowd images.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict, Any, Tuple
from loguru import logger


class CSRNetBackend(nn.Module):
    """Dilated convolutional backend for CSRNet density estimation."""

    def __init__(self, in_channels: int = 512, out_size: Tuple[int, int] = (80, 80)):
        super().__init__()
        self.out_size = out_size

        self.backend = nn.Sequential(
            nn.Conv2d(in_channels, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),  # density map output
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backend(x)
        if x.shape[-2:] != self.out_size:
            x = F.interpolate(
                x, size=self.out_size, mode="bilinear", align_corners=False
            )
        return x


class CSRNetDensityEstimator:
    """
    CSRNet-based crowd density map estimator.

    Uses a VGG16 front-end (first 10 layers) followed by a dilated
    convolutional backend to produce continuous density maps.
    Estimated count = sum of the density map.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        csrnet_cfg = cfg.get("csrnet", cfg)
        self.backbone_name = csrnet_cfg.get("backbone", "vgg16")
        self.pretrained = csrnet_cfg.get("pretrained", True)
        self.output_size = tuple(csrnet_cfg.get("output_size", [80, 80]))
        self.sigma = csrnet_cfg.get("sigma", 15.0)
        self.model_path = csrnet_cfg.get("model_path", None)

        self.device = self._get_device()
        self.frontend = None
        self.backend = None
        self._build_model()

        logger.info(
            f"CSRNet initialized: backbone={self.backbone_name}, "
            f"output={self.output_size}, device={self.device}"
        )

    def _get_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _build_model(self):
        """Build VGG16 frontend + dilated backend."""
        try:
            import torchvision.models as models

            vgg = models.vgg16(
                weights=models.VGG16_Weights.DEFAULT if self.pretrained else None
            )
            # Use first 23 layers of VGG16 (through pool3)
            self.frontend = nn.Sequential(*list(vgg.features.children())[:23])
            self.backend = CSRNetBackend(
                in_channels=512, out_size=self.output_size
            )

            self.frontend = self.frontend.to(self.device)
            self.backend = self.backend.to(self.device)

            if self.model_path:
                try:
                    checkpoint = torch.load(self.model_path, map_location=self.device)
                    self.backend.load_state_dict(checkpoint)
                    logger.info(f"Loaded trained CSRNet backend weights from {self.model_path}")
                except Exception as e:
                    logger.warning(f"Failed to load weights from {self.model_path}: {e}")

            self.frontend.eval()
            self.backend.eval()

        except Exception as e:
            logger.error(f"Failed to build CSRNet: {e}")

    @torch.no_grad()
    def estimate_density(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Estimate crowd density map from a frame.

        Args:
            frame: BGR image as numpy array (H, W, 3).

        Returns:
            Dict with 'density_map' (H_out, W_out), 'estimated_count', 'max_density'.
        """
        import time
        t0 = time.perf_counter()

        tensor = self._preprocess(frame)
        features = self.frontend(tensor)
        density = self.backend(features)
        density = F.relu(density)  # ensure non-negative

        density_np = density.squeeze().cpu().numpy()
        count = float(density_np.sum())

        elapsed = (time.perf_counter() - t0) * 1000

        return {
            "density_map": density_np,
            "estimated_count": count,
            "max_density": float(density_np.max()),
            "mean_density": float(density_np.mean()),
            "processing_time_ms": elapsed,
        }

    def _preprocess(self, frame: np.ndarray) -> torch.Tensor:
        """Convert BGR frame to normalized tensor for VGG."""
        import cv2

        # Resize to manageable size
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (640, 480))

        tensor = torch.from_numpy(frame_resized).float().permute(2, 0, 1) / 255.0

        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std

        return tensor.unsqueeze(0).to(self.device)

    def get_density_heatmap(
        self,
        density_map: np.ndarray,
        target_size: Tuple[int, int] = (640, 640),
        colormap: int = None,
    ) -> np.ndarray:
        """
        Convert density map to a colored heatmap visualization.

        Args:
            density_map: 2D density array from estimate_density.
            target_size: (width, height) to resize the heatmap.
            colormap: OpenCV colormap constant (default: COLORMAP_JET).

        Returns:
            BGR heatmap image as uint8 numpy array.
        """
        import cv2

        if colormap is None:
            colormap = cv2.COLORMAP_JET

        # Normalize to [0, 255]
        d_min, d_max = density_map.min(), density_map.max()
        if d_max > d_min:
            normalized = ((density_map - d_min) / (d_max - d_min) * 255).astype(np.uint8)
        else:
            normalized = np.zeros_like(density_map, dtype=np.uint8)

        heatmap = cv2.applyColorMap(normalized, colormap)
        heatmap = cv2.resize(heatmap, target_size)
        return heatmap
