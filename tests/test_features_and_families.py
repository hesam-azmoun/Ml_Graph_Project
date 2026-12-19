"""Unit tests for graph family generation, non-spectral features, and dataset sync."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

from build_dataset import build_datasets
from src.families import FAMILY_NAMES, generate_family_graph
from src.features import (
    FEATURE_COLUMNS,
    NODE_FEATURE_NAMES,
    extract_tabular_and_gnn,
    extract_tabular_features,
)
from src.spectral import compute_lambda2


class TestFamiliesAndFeatures(unittest.TestCase):
    """Verify domain constraints, non-NaN features, bounds, and CSV/PKL sync."""

    def test_all_nine_families_generate_valid_connected_graphs(self) -> None:
        rng = np.random.default_rng(123)
        for family in FAMILY_NAMES:
            for _ in range(3):
                g, _ = generate_family_graph(family, 20, 60, rng)
                self.assertTrue(nx.is_connected(g))
                self.assertFalse(g.is_directed())
                self.assertEqual(nx.number_of_selfloops(g), 0)
                self.assertGreaterEqual(g.number_of_nodes(), 20)
                self.assertLessEqual(g.number_of_nodes(), 60)

    def test_feature_values_no_nans_and_bounds_hold(self) -> None:
        graphs = [
            nx.random_regular_graph(4, 30, seed=42),
            nx.complete_graph(25),
            nx.barbell_graph(10, 5),
            nx.path_graph(30),
        ]
        for g in graphs:
            feats = extract_tabular_features(g, seed=42)
            self.assertEqual(set(feats.keys()), set(FEATURE_COLUMNS))
            for key, val in feats.items():
                self.assertTrue(np.isfinite(val), msg=f"{key} is not finite: {val}")

            lambda2 = compute_lambda2(g)
            self.assertLessEqual(lambda2, feats["bound_fiedler_upper"] + 1e-8)
            self.assertLessEqual(lambda2, feats["bound_avg_eigenvalue_upper"] + 1e-8)
            self.assertGreaterEqual(lambda2 + 1e-8, feats["bound_mohar_lower_safe"])

    def test_gnn_tensors_shape_and_bidirectional_edges(self) -> None:
        g = nx.barbell_graph(8, 3)
        out = extract_tabular_and_gnn(g, seed=42)
        n = g.number_of_nodes()
        m = g.number_of_edges()
        self.assertEqual(out["x"].shape, (n, len(NODE_FEATURE_NAMES)))
        self.assertEqual(out["edge_index"].shape, (2, 2 * m))
        self.assertTrue(np.all(np.isfinite(out["x"])))

    def test_build_datasets_smoke_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            df, payload = build_datasets(
                per_family_main=10,
                per_family_large=2,
                seed=7,
                output_dir=Path(tmp),
            )
            expected_total = len(FAMILY_NAMES) * (10 + 2)
            self.assertEqual(len(df), expected_total)
            self.assertEqual(len(payload["graphs"]), expected_total)
            self.assertEqual(df["wl_hash"].nunique(), expected_total)
            self.assertTrue((df["lambda2"] > 0).all())
            for idx, g_item in enumerate(payload["graphs"]):
                self.assertEqual(df.loc[idx, "graph_id"], g_item["graph_id"])
                self.assertEqual(df.loc[idx, "split"], g_item["split"])
                self.assertAlmostEqual(df.loc[idx, "lambda2"], g_item["lambda2"])


if __name__ == "__main__":
    unittest.main()
