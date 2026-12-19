"""Unit tests for algebraic connectivity (lambda2) and graph preparation."""

from __future__ import annotations

import unittest

import networkx as nx

from src.spectral import (
    analytical_lambda2,
    compute_lambda2,
    compute_lambda2_timed,
    prepare_simple_connected_graph,
)


class TestSpectralLambda2(unittest.TestCase):
    """Verify numerical solvers against closed-form graph spectra."""

    def test_analytical_families_all_methods(self) -> None:
        cases = [
            ("complete", n, nx.complete_graph(n)) for n in (2, 5, 15, 40)
        ] + [
            ("path", n, nx.path_graph(n)) for n in (2, 6, 25, 60)
        ] + [
            ("cycle", n, nx.cycle_graph(n)) for n in (3, 8, 25, 60)
        ] + [
            ("star", n, nx.star_graph(n - 1)) for n in (2, 4, 20, 50)
        ]

        for family, n, graph in cases:
            expected = analytical_lambda2(family, n)
            for method in ("eigvalsh", "eigsh", "tracemin_lu", "auto"):
                with self.subTest(family=family, n=n, method=method):
                    got = compute_lambda2(graph, method=method)
                    self.assertAlmostEqual(got, expected, places=7)

    def test_solvers_agree_on_large_and_bottleneck_graphs(self) -> None:
        graphs = [
            nx.barbell_graph(25, 10),
            nx.lollipop_graph(20, 15),
            nx.grid_2d_graph(12, 12),
            nx.erdos_renyi_graph(220, 0.05, seed=42),
            nx.path_graph(250),
        ]
        for idx, raw_graph in enumerate(graphs):
            graph = prepare_simple_connected_graph(raw_graph, relabel=True)
            dense_val = compute_lambda2(graph, method="eigvalsh", assume_connected=True)
            eigsh_val = compute_lambda2(graph, method="eigsh", assume_connected=True)
            tracemin_val = compute_lambda2(
                graph, method="tracemin_lu", assume_connected=True
            )
            auto_val = compute_lambda2(
                graph, method="auto", dense_threshold=200, assume_connected=True
            )
            with self.subTest(graph_index=idx, n=graph.number_of_nodes()):
                self.assertAlmostEqual(eigsh_val, dense_val, places=6)
                self.assertAlmostEqual(tracemin_val, dense_val, places=6)
                self.assertAlmostEqual(auto_val, dense_val, places=6)

    def test_prepare_simple_connected_strips_weights_selfloops_and_extracts_lcc(
        self,
    ) -> None:
        weighted_directed = nx.DiGraph()
        weighted_directed.add_edge("a", "b", weight=10.0)
        weighted_directed.add_edge("b", "c", weight=5.0)
        weighted_directed.add_edge("c", "a", weight=2.5)
        weighted_directed.add_edge("a", "a", weight=99.0)  # self-loop
        # Smaller disconnected component
        weighted_directed.add_edge("x", "y", weight=7.0)

        clean = prepare_simple_connected_graph(weighted_directed, relabel=True)
        self.assertFalse(clean.is_directed())
        self.assertEqual(clean.number_of_nodes(), 3)
        self.assertEqual(clean.number_of_edges(), 3)
        self.assertEqual(nx.number_of_selfloops(clean), 0)
        for _, _, data in clean.edges(data=True):
            self.assertEqual(data, {})
        # Unweighted C_3 == K_3 has lambda2 = 3.0
        self.assertAlmostEqual(compute_lambda2(clean), 3.0, places=8)

    def test_disconnected_handling(self) -> None:
        disconnected = nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(4))
        with self.assertRaises(ValueError):
            compute_lambda2(disconnected)
        self.assertEqual(compute_lambda2(disconnected, allow_disconnected=True), 0.0)

    def test_timed_wrapper(self) -> None:
        graph = nx.complete_graph(25)
        lambda2, elapsed = compute_lambda2_timed(graph)
        self.assertAlmostEqual(lambda2, 25.0, places=8)
        self.assertGreaterEqual(elapsed, 0.0)


if __name__ == "__main__":
    unittest.main()
