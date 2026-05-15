"""
DINOv2 Encoder
==============
Self-supervised feature extraction using DINOv2 vision transformer.
Extracts rich patch-level and CLS token embeddings without labels.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Any, List
from loguru import logger


class DINOv2Encoder:
    """
    DINOv2 feature extractor for self-supervised crowd representation learning.
    
    Extracts:
    - CLS token: global scene embedding
    - Patch tokens: local spatial embeddings (for density maps)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.backbone = cfg.get("backbone", "vit_small")
        self.pretrained = cfg.get("pretrained", True)
        self.embedding_dim = cfg.get("embedding_dim", 384)
        self.batch_size = cfg.get("batch_size", 32)

        self.device = self._get_device()
        self.model = self._load_model()
        self._feature_cache: Dict[int, torch.Tensor] = {}
        
        logger.info(
            f"DINOv2 encoder loaded: {self.backbone}, "
            f"dim={self.embedding_dim}, device={self.device}"
        )

    def _get_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load_model(self) -> nn.Module:
        """Load pretrained DINOv2 model from torch hub."""
        model_name = f"dinov2_{self.backbone.replace('vit_', 'vit')}"
        
        # Map backbone names to hub models
        hub_map = {
            "dinov2_vitsmall": "dinov2_vits14",
            "dinov2_vit_small": "dinov2_vits14",
            "dinov2_vitbase": "dinov2_vitb14",
            "dinov2_vit_base": "dinov2_vitb14",
            "dinov2_vitlarge": "dinov2_vitl14",
            "dinov2_vit_large": "dinov2_vitl14",
        }
        
        hub_name = hub_map.get(model_name, "dinov2_vits14")
        
        try:
            model = torch.hub.load("facebookresearch/dinov2", hub_name)
        except Exception:
            logger.warning("Failed to load from hub, using timm fallback")
            import timm
            model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True)
        
        model = model.to(self.device)
        model.eval()
        return model

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract features from a batch of images.
        
        Args:
            images: Tensor of shape (B, 3, 224, 224), normalized
            
        Returns:
            Dict with 'cls_token' (B, D) and 'patch_tokens' (B, N, D)
        """
        images = images.to(self.device)
        
        # DINOv2 forward pass
        features = self.model.forward_features(images)
        
        if isinstance(features, dict):
            cls_token = features.get("x_norm_clstoken", features.get("cls_token"))
            patch_tokens = features.get("x_norm_patchtokens", features.get("patch_tokens"))
        else:
            # Standard ViT output: (B, N+1, D) where first token is CLS
            cls_token = features[:, 0]
            patch_tokens = features[:, 1:]
        
        return {
            "cls_token": cls_token,
            "patch_tokens": patch_tokens,
            "embedding_dim": cls_token.shape[-1],
        }

    @torch.no_grad()
    def encode_frame(self, frame_tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode a single frame (adds batch dimension automatically)."""
        if frame_tensor.dim() == 3:
            frame_tensor = frame_tensor.unsqueeze(0)
        
        # Resize to 224x224 for ViT
        if frame_tensor.shape[-1] != 224 or frame_tensor.shape[-2] != 224:
            frame_tensor = torch.nn.functional.interpolate(
                frame_tensor, size=(224, 224), mode="bilinear", align_corners=False
            )
        
        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
        frame_tensor = (frame_tensor - mean) / std
        
        return self.encode(frame_tensor)

    def get_spatial_features(self, frame_tensor: torch.Tensor, grid_size: int = 8) -> torch.Tensor:
        """
        Get spatial feature map from patch tokens, reshaped to a grid.
        
        Returns:
            Tensor of shape (B, D, grid_h, grid_w)
        """
        result = self.encode_frame(frame_tensor)
        patch_tokens = result["patch_tokens"]  # (B, N, D)
        B, N, D = patch_tokens.shape
        
        # DINOv2 with patch_size=14 on 224x224 → 16x16 patches
        h = w = int(N ** 0.5)
        spatial = patch_tokens.reshape(B, h, w, D).permute(0, 3, 1, 2)  # (B, D, h, w)
        
        # Resize to desired grid
        if h != grid_size or w != grid_size:
            spatial = torch.nn.functional.interpolate(
                spatial, size=(grid_size, grid_size), mode="bilinear", align_corners=False
            )
        
        return spatial
