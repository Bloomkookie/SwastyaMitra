"""
Test Suite — Graph Builder
============================
Tests for spatio-temporal graph construction.
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestCrowdGraphBuilder:
    """Tests for graph construction from crowd features."""

    def setup_method(self):
        from graph_model.graph_builder import CrowdGraphBuilder
        self.builder = CrowdGraphBuilder({
            "grid_size": [4, 4],
            "node_features": 64,
            "edge_threshold": 0.05,
        })

    def test_graph_output_keys(self):
        """Graph dict contains all required keys."""
        density = np.random.rand(4, 4).astype(np.float32)
        velocity = np.random.rand(4, 4).astype(np.float32)
        direction = np.random.rand(4, 4).astype(np.float32)

        graph = self.builder.build_graph(density, velocity, direction)
        assert "node_features" in graph
        assert "edge_index" in graph
        assert "edge_attr" in graph
        assert "num_nodes" in graph

    def test_node_count(self):
        """Number of nodes equals grid_h * grid_w."""
        density = np.random.rand(4, 4).astype(np.float32)
        velocity = np.random.rand(4, 4).astype(np.float32)
        direction = np.random.rand(4, 4).astype(np.float32)

        graph = self.builder.build_graph(density, velocity, direction)
        assert graph["num_nodes"] == 16
        assert graph["node_features"].shape[0] == 16

    def test_node_feature_dim(self):
        """Node features have the configured dimensionality."""
        density = np.random.rand(4, 4).astype(np.float32)
        velocity = np.random.rand(4, 4).astype(np.float32)
        direction = np.random.rand(4, 4).astype(np.float32)

        graph = self.builder.build_graph(density, velocity, direction)
        assert graph["node_features"].shape[1] == 64

    def test_edge_index_shape(self):
        """Edge index has shape (2, E)."""
        density = np.random.rand(4, 4).astype(np.float32)
        velocity = np.random.rand(4, 4).astype(np.float32)
        direction = np.random.rand(4, 4).astype(np.float32)

        graph = self.builder.build_graph(density, velocity, direction)
        assert graph["edge_index"].shape[0] == 2
        assert graph["edge_index"].shape[1] > 0  # should have edges

    def test_edge_validity(self):
        """All edge indices are within valid node range."""
        density = np.random.rand(4, 4).astype(np.float32)
        velocity = np.random.rand(4, 4).astype(np.float32)
        direction = np.random.rand(4, 4).astype(np.float32)

        graph = self.builder.build_graph(density, velocity, direction)
        n = graph["num_nodes"]
        assert np.all(graph["edge_index"] >= 0)
        assert np.all(graph["edge_index"] < n)

    def test_temporal_graph(self):
        """Temporal graph links nodes across time steps."""
        density = np.random.rand(4, 4).astype(np.float32)
        velocity = np.random.rand(4, 4).astype(np.float32)
        direction = np.random.rand(4, 4).astype(np.float32)

        graphs = []
        for _ in range(3):
            g = self.builder.build_graph(density, velocity, direction)
            graphs.append(g)

        temporal = self.builder.build_temporal_graph(graphs, temporal_window=3)
        assert temporal["num_nodes"] == 16 * 3  # 3 timesteps
        assert temporal["num_timesteps"] == 3
