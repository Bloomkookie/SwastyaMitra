"""
Crowd GNN Model
================
Graph Attention Network for spatial crowd flow understanding.
Supports GCN, GAT, and GraphSAGE architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple
from loguru import logger


class GATLayer(nn.Module):
    """Single Graph Attention layer with multi-head attention."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        dropout: float = 0.3,
        concat: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.out_per_head = out_features // num_heads if concat else out_features
        self.concat = concat

        self.W = nn.Linear(in_features, self.out_per_head * num_heads, bias=False)
        self.a_src = nn.Parameter(torch.zeros(num_heads, self.out_per_head))
        self.a_tgt = nn.Parameter(torch.zeros(num_heads, self.out_per_head))
        nn.init.xavier_uniform_(self.a_src.data)
        nn.init.xavier_uniform_(self.a_tgt.data)

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Node features (N, F_in).
            edge_index: (2, E) long tensor.
        Returns:
            Updated node features (N, F_out).
        """
        N = x.size(0)
        h = self.W(x).view(N, self.num_heads, self.out_per_head)  # (N, H, D')

        src, tgt = edge_index[0], edge_index[1]

        # Attention scores
        alpha_src = (h[src] * self.a_src.unsqueeze(0)).sum(dim=-1)  # (E, H)
        alpha_tgt = (h[tgt] * self.a_tgt.unsqueeze(0)).sum(dim=-1)
        alpha = self.leaky_relu(alpha_src + alpha_tgt)

        # Softmax over incoming edges per node
        alpha = self._edge_softmax(alpha, tgt, N)
        alpha = self.dropout(alpha)

        # Aggregate
        out = torch.zeros(N, self.num_heads, self.out_per_head, device=x.device)
        alpha_expanded = alpha.unsqueeze(-1)  # (E, H, 1)
        messages = h[src] * alpha_expanded  # (E, H, D')
        out.scatter_add_(0, tgt.unsqueeze(-1).unsqueeze(-1).expand_as(messages), messages)

        if self.concat:
            return out.view(N, -1)  # (N, H * D')
        else:
            return out.mean(dim=1)  # (N, D')

    def _edge_softmax(
        self, alpha: torch.Tensor, tgt: torch.Tensor, N: int
    ) -> torch.Tensor:
        """Numerically stable edge softmax."""
        alpha_max = torch.zeros(N, alpha.size(1), device=alpha.device)
        alpha_max.scatter_reduce_(
            0, tgt.unsqueeze(-1).expand_as(alpha), alpha, reduce="amax"
        )
        alpha = alpha - alpha_max[tgt]
        alpha = torch.exp(alpha)

        alpha_sum = torch.zeros(N, alpha.size(1), device=alpha.device)
        alpha_sum.scatter_add_(0, tgt.unsqueeze(-1).expand_as(alpha), alpha)
        alpha = alpha / (alpha_sum[tgt] + 1e-10)
        return alpha


class GCNLayer(nn.Module):
    """Simple Graph Convolutional layer."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.3):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        src, tgt = edge_index[0], edge_index[1]

        # Compute degree for normalization
        deg = torch.zeros(N, device=x.device)
        deg.scatter_add_(0, tgt, torch.ones(src.size(0), device=x.device))
        deg_inv_sqrt = (deg + 1).pow(-0.5)

        # Message passing
        norm = deg_inv_sqrt[src] * deg_inv_sqrt[tgt]
        out = torch.zeros(N, x.size(1), device=x.device)
        messages = x[src] * norm.unsqueeze(-1)
        out.scatter_add_(0, tgt.unsqueeze(-1).expand_as(messages), messages)

        # Add self-loop
        out = out + x

        return self.dropout(F.relu(self.linear(out)))


class CrowdGNN(nn.Module):
    """
    Graph Neural Network for crowd spatial relationship modeling.

    Processes the spatio-temporal crowd graph to produce per-node
    embeddings encoding local density, flow context, and neighbor
    interactions.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__()
        cfg = config or {}
        gnn_cfg = cfg.get("gnn", cfg)

        self.gnn_type = gnn_cfg.get("type", "gat")
        self.in_features = cfg.get("node_features", 128)
        self.hidden_dim = gnn_cfg.get("hidden_dim", 256)
        self.num_layers = gnn_cfg.get("num_layers", 3)
        self.heads = gnn_cfg.get("heads", 4)
        self.dropout = gnn_cfg.get("dropout", 0.3)

        self.layers = nn.ModuleList()
        self._build_layers()

        # Output projection
        self.output_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.device = self._get_device()
        self.to(self.device)

        param_count = sum(p.numel() for p in self.parameters())
        logger.info(
            f"CrowdGNN [{self.gnn_type.upper()}]: {self.num_layers} layers, "
            f"hidden={self.hidden_dim}, heads={self.heads}, "
            f"params={param_count:,}"
        )

    def _get_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _build_layers(self):
        """Build GNN layers based on type."""
        in_dim = self.in_features

        for i in range(self.num_layers):
            out_dim = self.hidden_dim

            if self.gnn_type == "gat":
                layer = GATLayer(
                    in_dim,
                    out_dim,
                    num_heads=self.heads,
                    dropout=self.dropout,
                    concat=(i < self.num_layers - 1),
                )
                # When concat=True, output dim is heads * out_per_head
                if i < self.num_layers - 1:
                    in_dim = out_dim  # GAT with concat keeps out_dim
                else:
                    in_dim = out_dim
            else:
                layer = GCNLayer(in_dim, out_dim, dropout=self.dropout)
                in_dim = out_dim

            self.layers.append(layer)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through the GNN.

        Args:
            node_features: (N, F_in) node feature tensor.
            edge_index: (2, E) edge index tensor.
            edge_attr: Optional (E, F_edge) edge attributes.

        Returns:
            (N, hidden_dim) node embeddings.
        """
        x = node_features

        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < self.num_layers - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        return self.output_proj(x)

    def forward_from_numpy(
        self,
        graph: Dict[str, Any],
    ) -> torch.Tensor:
        """
        Convenience method to process a numpy graph dict directly.

        Args:
            graph: Dict from CrowdGraphBuilder.build_graph().

        Returns:
            (N, hidden_dim) node embeddings tensor.
        """
        import numpy as np

        node_features = torch.from_numpy(
            graph["node_features"].astype(np.float32)
        ).to(self.device)
        edge_index = torch.from_numpy(
            graph["edge_index"].astype(np.int64)
        ).to(self.device)

        edge_attr = None
        if "edge_attr" in graph and graph["edge_attr"].shape[0] > 0:
            edge_attr = torch.from_numpy(
                graph["edge_attr"].astype(np.float32)
            ).to(self.device)

        return self.forward(node_features, edge_index, edge_attr)
