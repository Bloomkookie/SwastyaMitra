"""
Crowd Graph Builder
====================
Constructs spatio-temporal graphs from crowd scene features.
Nodes represent spatial regions; edges encode proximity and flow.
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple, List
from loguru import logger


class CrowdGraphBuilder:
    """
    Builds graph representations of crowd scenes for GNN processing.

    Graph structure:
    - Nodes: spatial grid cells with features (density, velocity, DINOv2 embedding)
    - Edges: connections based on spatial adjacency and flow similarity
    - Edge weights: inverse distance + flow correlation
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        gs = cfg.get("grid_size", [8, 8])
        self.grid_h, self.grid_w = gs if isinstance(gs, (list, tuple)) else (gs, gs)
        self.node_feature_dim = cfg.get("node_features", 128)
        self.edge_threshold = cfg.get("edge_threshold", 0.1)
        self.include_diagonal = cfg.get("include_diagonal", True)

        logger.info(
            f"CrowdGraphBuilder: grid={self.grid_h}x{self.grid_w}, "
            f"node_dim={self.node_feature_dim}, edge_thresh={self.edge_threshold}"
        )

    def build_graph(
        self,
        density_grid: np.ndarray,
        velocity_grid: np.ndarray,
        direction_grid: np.ndarray,
        ssl_features: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Build a graph from per-region features.

        Args:
            density_grid: (H, W) normalized density per cell.
            velocity_grid: (H, W) mean velocity per cell.
            direction_grid: (H, W) mean direction per cell.
            ssl_features: Optional (H, W, D) DINOv2 patch features.

        Returns:
            Dict with 'node_features', 'edge_index', 'edge_attr',
            'num_nodes', 'grid_shape'.
        """
        H, W = density_grid.shape[:2]
        num_nodes = H * W

        # Build node features
        node_features = self._build_node_features(
            density_grid, velocity_grid, direction_grid, ssl_features
        )

        # Build edge index and attributes
        edge_index, edge_attr = self._build_edges(
            density_grid, velocity_grid, direction_grid, H, W
        )

        return {
            "node_features": node_features,  # (N, F)
            "edge_index": edge_index,  # (2, E)
            "edge_attr": edge_attr,  # (E, F_edge)
            "num_nodes": num_nodes,
            "grid_shape": (H, W),
        }

    def _build_node_features(
        self,
        density: np.ndarray,
        velocity: np.ndarray,
        direction: np.ndarray,
        ssl_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Concatenate per-cell features into node feature vectors."""
        H, W = density.shape
        features = []

        for i in range(H):
            for j in range(W):
                feat = [
                    density[i, j],
                    velocity[i, j],
                    np.sin(direction[i, j]),  # direction encoding
                    np.cos(direction[i, j]),
                    i / H,  # positional encoding (row)
                    j / W,  # positional encoding (col)
                ]
                if ssl_features is not None and ssl_features.ndim == 3:
                    feat.extend(ssl_features[i, j].tolist())

                features.append(feat)

        features = np.array(features, dtype=np.float32)

        # Pad or truncate to node_feature_dim
        if features.shape[1] < self.node_feature_dim:
            padding = np.zeros(
                (features.shape[0], self.node_feature_dim - features.shape[1]),
                dtype=np.float32,
            )
            features = np.concatenate([features, padding], axis=1)
        elif features.shape[1] > self.node_feature_dim:
            features = features[:, : self.node_feature_dim]

        return features

    def _build_edges(
        self,
        density: np.ndarray,
        velocity: np.ndarray,
        direction: np.ndarray,
        H: int,
        W: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build edge index with spatial adjacency and flow-based weights."""
        sources, targets = [], []
        edge_attrs = []

        for i in range(H):
            for j in range(W):
                node_id = i * W + j

                # 4-connected or 8-connected neighbors
                neighbors = self._get_neighbors(i, j, H, W)

                for ni, nj in neighbors:
                    neighbor_id = ni * W + nj

                    # Edge weight based on density difference and flow similarity
                    density_diff = abs(density[i, j] - density[ni, nj])
                    velocity_diff = abs(velocity[i, j] - velocity[ni, nj])
                    dir_diff = abs(direction[i, j] - direction[ni, nj])

                    # Spatial distance
                    spatial_dist = np.sqrt((i - ni) ** 2 + (j - nj) ** 2)

                    edge_weight = np.exp(-spatial_dist) * (1 + density_diff)

                    if edge_weight >= self.edge_threshold:
                        sources.append(node_id)
                        targets.append(neighbor_id)
                        edge_attrs.append([
                            edge_weight,
                            density_diff,
                            velocity_diff,
                            dir_diff,
                            1.0 / (spatial_dist + 1e-6),
                        ])

        if not sources:
            # Fallback: fully disconnected graph
            edge_index = np.zeros((2, 0), dtype=np.int64)
            edge_attr = np.zeros((0, 5), dtype=np.float32)
        else:
            edge_index = np.array([sources, targets], dtype=np.int64)
            edge_attr = np.array(edge_attrs, dtype=np.float32)

        return edge_index, edge_attr

    def _get_neighbors(
        self, i: int, j: int, H: int, W: int
    ) -> List[Tuple[int, int]]:
        """Get valid neighbor coordinates."""
        neighbors = []
        # 4-connected
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < H and 0 <= nj < W:
                neighbors.append((ni, nj))

        # Diagonal connections
        if self.include_diagonal:
            for di, dj in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < H and 0 <= nj < W:
                    neighbors.append((ni, nj))

        return neighbors

    def build_temporal_graph(
        self,
        graph_sequence: List[Dict[str, Any]],
        temporal_window: int = 5,
    ) -> Dict[str, Any]:
        """
        Build a spatio-temporal graph by linking same nodes across time steps.

        Args:
            graph_sequence: List of graph dicts from build_graph().
            temporal_window: Number of past frames to connect.

        Returns:
            Combined spatio-temporal graph dict.
        """
        if not graph_sequence:
            return {"node_features": np.empty((0, self.node_feature_dim))}

        all_nodes = []
        all_edges_src = []
        all_edges_tgt = []
        all_edge_attrs = []

        offset = 0
        for t, graph in enumerate(graph_sequence[-temporal_window:]):
            n = graph["num_nodes"]
            all_nodes.append(graph["node_features"])

            # Spatial edges (shifted by offset)
            if graph["edge_index"].shape[1] > 0:
                all_edges_src.extend((graph["edge_index"][0] + offset).tolist())
                all_edges_tgt.extend((graph["edge_index"][1] + offset).tolist())
                all_edge_attrs.extend(graph["edge_attr"].tolist())

            # Temporal edges: connect node i at time t to node i at time t-1
            if t > 0:
                prev_offset = offset - graph_sequence[max(0, t - 1)]["num_nodes"]
                for i in range(n):
                    all_edges_src.append(offset + i)
                    all_edges_tgt.append(prev_offset + i)
                    all_edge_attrs.append([1.0, 0.0, 0.0, 0.0, 1.0])

            offset += n

        node_features = np.concatenate(all_nodes, axis=0)
        if all_edges_src:
            edge_index = np.array([all_edges_src, all_edges_tgt], dtype=np.int64)
            edge_attr = np.array(all_edge_attrs, dtype=np.float32)
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)
            edge_attr = np.zeros((0, 5), dtype=np.float32)

        return {
            "node_features": node_features,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "num_nodes": node_features.shape[0],
            "num_timesteps": min(len(graph_sequence), temporal_window),
        }
