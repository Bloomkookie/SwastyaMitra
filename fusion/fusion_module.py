"""
Multi-Modal Feature Fusion
============================
Fuses features from multiple extraction heads (DINOv2, YOLO detections,
CSRNet density, optical flow, GNN embeddings) using learned attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict, Any, List
from loguru import logger


class ModalityProjector(nn.Module):
    """Projects a single modality feature into a shared embedding space."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossModalAttention(nn.Module):
    """Multi-head cross-modal attention for feature fusion."""

    def __init__(
        self,
        embed_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query: (B, N_q, D)
            context: (B, N_c, D)
        Returns:
            (B, N_q, D) attended features.
        """
        attn_out, _ = self.attn(query, context, context)
        x = self.norm1(query + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


class GatedFusion(nn.Module):
    """Gated fusion mechanism for two feature streams."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        gate_val = self.gate(torch.cat([x1, x2], dim=-1))
        return gate_val * x1 + (1 - gate_val) * x2


class MultiModalFusion(nn.Module):
    """
    Fuses multi-modal crowd features into a unified representation.

    Supported modalities:
    - ssl: DINOv2 self-supervised embeddings
    - detection: YOLO detection features (counts, positions)
    - density: CSRNet density map features
    - flow: Optical flow velocity features
    - graph: GNN node embeddings

    Fusion methods:
    - 'concat': Simple concatenation + projection
    - 'attention': Cross-modal multi-head attention
    - 'gated': Learned gating between modality pairs
    """

    # Default feature dimensions per modality
    DEFAULT_DIMS = {
        "ssl": 384,
        "detection": 32,
        "density": 64,
        "flow": 32,
        "graph": 256,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__()
        cfg = config or {}
        self.method = cfg.get("method", "attention")
        attn_cfg = cfg.get("attention", {})
        self.embed_dim = attn_cfg.get("embed_dim", 512)
        self.num_heads = attn_cfg.get("num_heads", 8)
        self.dropout = attn_cfg.get("dropout", 0.1)
        self.output_dim = cfg.get("output_dim", 256)

        # Modality projectors
        self.projectors = nn.ModuleDict()
        for mod, dim in self.DEFAULT_DIMS.items():
            self.projectors[mod] = ModalityProjector(dim, self.embed_dim, self.dropout)

        # Fusion-specific modules
        if self.method == "attention":
            self.cross_attn = CrossModalAttention(
                self.embed_dim, self.num_heads, self.dropout
            )
        elif self.method == "gated":
            self.gate = GatedFusion(self.embed_dim)

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.output_dim),
            nn.LayerNorm(self.output_dim),
            nn.GELU(),
        )

        self.device = self._get_device()
        self.to(self.device)

        param_count = sum(p.numel() for p in self.parameters())
        logger.info(
            f"MultiModalFusion [{self.method}]: embed={self.embed_dim}, "
            f"out={self.output_dim}, params={param_count:,}"
        )

    def _get_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def forward(self, modalities: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Fuse multi-modal features.

        Args:
            modalities: Dict mapping modality name to (B, N, D_mod) tensor.
                        N can be 1 for global features (auto-broadcast).

        Returns:
            (B, N, output_dim) fused feature tensor.
        """
        projected = {}
        max_n = 1

        for name, feat in modalities.items():
            if name not in self.projectors:
                continue
            if feat.dim() == 2:
                feat = feat.unsqueeze(1)  # (B, D) → (B, 1, D)
            projected[name] = self.projectors[name](feat)
            max_n = max(max_n, feat.size(1))

        if not projected:
            raise ValueError("No valid modalities provided.")

        # Broadcast all to max_n tokens
        for name in projected:
            if projected[name].size(1) < max_n:
                projected[name] = projected[name].expand(-1, max_n, -1)

        if self.method == "concat":
            return self._fuse_concat(projected)
        elif self.method == "attention":
            return self._fuse_attention(projected)
        elif self.method == "gated":
            return self._fuse_gated(projected)
        else:
            return self._fuse_concat(projected)

    def _fuse_concat(self, projected: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Average projected features and project to output dim."""
        stacked = torch.stack(list(projected.values()), dim=0)  # (M, B, N, D)
        fused = stacked.mean(dim=0)  # (B, N, D)
        return self.output_proj(fused)

    def _fuse_attention(self, projected: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Cross-modal attention fusion."""
        features = list(projected.values())
        # Use the first modality as query, all concatenated as context
        query = features[0]
        context = torch.cat(features, dim=1)  # (B, M*N, D)
        fused = self.cross_attn(query, context)
        return self.output_proj(fused)

    def _fuse_gated(self, projected: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Sequential gated fusion of all modalities."""
        features = list(projected.values())
        fused = features[0]
        for feat in features[1:]:
            fused = self.gate(fused, feat)
        return self.output_proj(fused)

    def fuse_numpy(self, modalities: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Convenience wrapper for numpy inputs.

        Args:
            modalities: Dict of modality_name → (B, [N,] D) numpy arrays.

        Returns:
            (B, N, output_dim) numpy array.
        """
        torch_mods = {}
        for name, arr in modalities.items():
            t = torch.from_numpy(arr.astype(np.float32)).to(self.device)
            torch_mods[name] = t

        with torch.no_grad():
            result = self.forward(torch_mods)
        return result.cpu().numpy()
