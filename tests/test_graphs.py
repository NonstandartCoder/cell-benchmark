import unittest

import numpy as np

from cellbench.data.ctc import _frame_edges
from cellbench.metrics.graphs import build_graph, knn_graph, radius_graph
from cellbench.models.features import FEATURE_DIM, knn_graph as facade_knn_graph
import pandas as pd


def _line_positions(count: int, spacing: float = 0.2) -> np.ndarray:
    return np.array([[0.5, 0.3 + index * spacing] for index in range(count)])


class RadiusGraphTest(unittest.TestCase):
    def test_radius_connects_only_close_pairs(self):
        positions = _line_positions(3, spacing=0.2)
        velocities = np.zeros_like(positions)
        far = radius_graph(positions, velocities, radius=0.05)
        near = radius_graph(positions, velocities, radius=0.25)
        self.assertEqual(far.edge_index.shape[1], 0)
        self.assertEqual(near.edge_index.shape[1], 4)  # 0-1 and 1-2, both directions

    def test_radius_graph_isolated_cell_has_no_neighbours(self):
        positions = np.array([[0.5, 0.3], [0.5, 0.32], [0.05, 0.05]])
        velocities = np.zeros_like(positions)
        graph = radius_graph(positions, velocities, radius=0.05)
        # The distant cell is isolated: last feature flags it.
        self.assertEqual(graph.features[2, -1], 1.0)
        self.assertEqual(graph.features[0, -1], 0.0)
        self.assertEqual(graph.features.shape, (3, FEATURE_DIM))

    def test_union_graph_contains_knn_edges_beyond_radius(self):
        positions = _line_positions(2, spacing=0.5)
        velocities = np.zeros_like(positions)
        union = build_graph(positions, velocities, "knn_or_radius", neighbors=1, radius=0.05)
        only_radius = build_graph(positions, velocities, "radius", neighbors=1, radius=0.05)
        self.assertEqual(union.edge_index.shape[1], 2)
        self.assertEqual(only_radius.edge_index.shape[1], 0)

    def test_build_graph_rejects_unknown_mode(self):
        positions = _line_positions(2)
        with self.assertRaises(ValueError):
            build_graph(positions, np.zeros_like(positions), "weird")

    def test_knn_graph_matches_facade(self):
        positions = _line_positions(4)
        velocities = np.zeros_like(positions)
        first = knn_graph(positions, velocities, 2)
        second = facade_knn_graph(positions, velocities, 2)
        np.testing.assert_allclose(first.features, second.features)
        np.testing.assert_array_equal(first.edge_index, second.edge_index)

    def test_conversion_edges_carry_mode_column(self):
        frame = pd.DataFrame({
            "track_id": [1, 2, 3],
            "centroid_y": [100.0, 101.0, 400.0],
            "centroid_x": [100.0, 100.0, 400.0],
        })
        edges = _frame_edges(frame, neighbors=1, radius_px=5.0, modes=("knn", "radius"))
        modes = {edge["edge_mode"] for edge in edges}
        self.assertEqual(modes, {"knn", "radius"})
        radius_pairs = {(edge["source_track_id"], edge["target_track_id"])
                        for edge in edges if edge["edge_mode"] == "radius"}
        self.assertEqual(radius_pairs, {(1, 2)})  # only the close pair is within radius
        knn_pairs = {(edge["source_track_id"], edge["target_track_id"])
                     for edge in edges if edge["edge_mode"] == "knn"}
        self.assertEqual(knn_pairs, {(1, 2), (2, 3)})  # nearest neighbours, including the far cell
        for edge in edges:
            if edge["edge_mode"] == "radius":
                self.assertLessEqual(edge["distance"], 5.0)


if __name__ == "__main__":
    unittest.main()
