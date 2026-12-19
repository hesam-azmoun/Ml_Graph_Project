
"""Utilities for preparing simple connected graphs and computing exact lambda2.

Note: In this project, spectral computation is used ONLY to generate ground-truth
training/evaluation labels (`y`) and run timing benchmarks. Spectral quantities
must NEVER be passed as model input features.
"""

from __future__ import annotations

import math
import time
from typing import Literal

import networkx as nx
import numpy as np
from scipy.linalg import eigvalsh
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, eigsh

DEFAULT_SEED = 42
SpectralMethod = Literal["auto", "eigvalsh", "eigsh", "tracemin_lu"]


def prepare_simple_connected_graph(
    graph: nx.Graph,
    *,
    relabel: bool = False,
) -> nx.Graph:
    """Convert any graph into a simple, undirected, unweighted, connected graph.

    Extracts the largest connected component (LCC) and strips edge weights,
    parallel edges, directionality, and self-loops so that the combinatorial
    Laplacian ``L = D - A`` is strictly positive on ``lambda2``.
    """
    if graph.number_of_nodes() < 2:
        raise ValueError("Graph must contain at least 2 nodes.")

    simple = nx.Graph()
    simple.add_nodes_from(graph.nodes())
    for u, v in graph.edges():
        if u != v:
            simple.add_edge(u, v)

    components = list(nx.connected_components(simple))
    if not components:
        raise ValueError("Graph has no connected components.")

    lcc_nodes = max(components, key=len)
    if len(lcc_nodes) < 2:
        raise ValueError("Largest connected component must contain at least 2 nodes.")

    lcc = simple.subgraph(lcc_nodes).copy()
    if relabel:
        lcc = nx.convert_node_labels_to_integers(lcc, ordering="sorted")
    return lcc


def _validate_simple_connected(graph: nx.Graph, *, allow_disconnected: bool) -> bool:
    """Validate graph domain constraints and return whether graph is connected."""
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("Expected a simple undirected nx.Graph.")
    n = graph.number_of_nodes()
    if n < 2:
        raise ValueError("Graph must have at least 2 nodes.")
    if nx.number_of_selfloops(graph) > 0:
        raise ValueError("Graph must not contain self-loops.")

    connected = nx.is_connected(graph)
    if not connected and not allow_disconnected:
        raise ValueError(
            "Graph is disconnected; extract LCC first with "
            "prepare_simple_connected_graph()."
        )
    return connected


def _solve_dense_eigvalsh(graph: nx.Graph) -> float:
    laplacian = nx.laplacian_matrix(graph, weight=None).toarray().astype(float)
    eigenvalues = eigvalsh(laplacian)
    return float(max(0.0, eigenvalues[1]))


def _solve_sparse_eigsh(
    graph: nx.Graph,
    *,
    sigma: float = -1e-7,
    seed: int = DEFAULT_SEED,
) -> float:
    n = graph.number_of_nodes()
    if n <= 2:
        return _solve_dense_eigvalsh(graph)

    laplacian = nx.laplacian_matrix(graph, weight=None).astype(float)
    v0 = np.random.default_rng(seed).standard_normal(n)
    eigenvalues, _ = eigsh(laplacian, k=2, sigma=sigma, which="LM", v0=v0)
    eigenvalues = np.sort(np.real(eigenvalues))
    return float(max(0.0, eigenvalues[1]))


def _solve_tracemin_lu(graph: nx.Graph, *, seed: int = DEFAULT_SEED) -> float:
    value = nx.algebraic_connectivity(
        graph,
        weight=None,
        method="tracemin_lu",
        seed=seed,
    )
    return float(max(0.0, value))


def compute_lambda2(
    graph: nx.Graph,
    *,
    method: SpectralMethod = "auto",
    dense_threshold: int = 200,
    allow_disconnected: bool = False,
    assume_connected: bool = False,
    sigma: float = -1e-7,
    seed: int = DEFAULT_SEED,
) -> float:
    """Compute algebraic connectivity (Fiedler value, lambda2) of ``L = D - A``.

    Parameters
    ----------
    graph:
        Simple undirected NetworkX graph.
    method:
        ``"auto"`` uses ``eigvalsh`` for ``n <= dense_threshold`` and shift-invert
        ``eigsh`` (with ``tracemin_lu`` fallback) for larger graphs.
    dense_threshold:
        Maximum node count for dense ``eigvalsh`` when ``method="auto"``.
    allow_disconnected:
        If ``True``, return ``0.0`` for disconnected graphs instead of raising.
    assume_connected:
        Skip connectivity/domain checks when the caller already ran
        ``prepare_simple_connected_graph``.
    sigma:
        Small negative shift used by shift-invert ``eigsh`` so ``L - sigma*I``
        remains strictly positive definite.
    seed:
        Random seed for deterministic iterative solver initialization.
    """
    if not assume_connected:
        connected = _validate_simple_connected(
            graph, allow_disconnected=allow_disconnected
        )
        if not connected:
            return 0.0
    elif graph.number_of_nodes() < 2:
        raise ValueError("Graph must have at least 2 nodes.")

    n = graph.number_of_nodes()

    if method == "eigvalsh":
        return _solve_dense_eigvalsh(graph)
    if method == "eigsh":
        return _solve_sparse_eigsh(graph, sigma=sigma, seed=seed)
    if method == "tracemin_lu":
        return _solve_tracemin_lu(graph, seed=seed)
    if method != "auto":
        raise ValueError(f"Unknown spectral method: {method!r}")

    if n <= dense_threshold:
        return _solve_dense_eigvalsh(graph)

    try:
        return _solve_sparse_eigsh(graph, sigma=sigma, seed=seed)
    except (ArpackError, ArpackNoConvergence, RuntimeError):
        return _solve_tracemin_lu(graph, seed=seed)


def compute_lambda2_timed(
    graph: nx.Graph,
    *,
    method: SpectralMethod = "auto",
    dense_threshold: int = 200,
    allow_disconnected: bool = False,
    assume_connected: bool = False,
    sigma: float = -1e-7,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Compute ``(lambda2, elapsed_seconds)`` for ground-truth timing logs."""
    start = time.perf_counter()
    lambda2 = compute_lambda2(
        graph,
        method=method,
        dense_threshold=dense_threshold,
        allow_disconnected=allow_disconnected,
        assume_connected=assume_connected,
        sigma=sigma,
        seed=seed,
    )
    elapsed = time.perf_counter() - start
    return lambda2, elapsed


def analytical_lambda2(family: str, n: int) -> float:
    """Return exact closed-form lambda2 for canonical graph families on ``n`` nodes."""
    if n < 2:
        raise ValueError("n must be >= 2.")

    key = family.lower()
    if key == "complete":
        return float(n)
    if key == "path":
        return float(2.0 * (1.0 - math.cos(math.pi / n)))
    if key == "cycle":
        if n < 3:
            raise ValueError("Cycle graph requires n >= 3.")
        return float(2.0 * (1.0 - math.cos(2.0 * math.pi / n)))
    if key == "star":
        return 2.0 if n == 2 else 1.0
    raise ValueError(f"Unknown canonical family: {family!r}")
