"""Fast, strictly non-spectral feature extraction for tabular ML and GNN."""

from __future__ import annotations

from collections import Counter
import time
import warnings
from typing import Any

import networkx as nx
import numpy as np
from scipy.stats import skew

from src.spectral import DEFAULT_SEED

FEATURE_COLUMNS: tuple[str, ...] = (
    # Basic & degree statistics
    "n_nodes",
    "n_edges",
    "density",
    "deg_min",
    "deg_max",
    "deg_mean",
    "deg_std",
    "deg_q25",
    "deg_median",
    "deg_q75",
    "deg_skew",
    "deg_min_max_ratio",
    # Local structure & resilience
    "clustering_mean",
    "clustering_std",
    "transitivity",
    "assortativity",
    "kcore_min",
    "kcore_max",
    "kcore_mean",
    "kcore_std",
    "n_bridges",
    "bridge_ratio",
    "n_articulation_points",
    "articulation_ratio",
    # Bottleneck & approximate distance
    "approx_diameter",
    "approx_radius",
    "approx_avg_shortest_path",
    "approx_edge_betweenness_mean",
    "approx_edge_betweenness_max",
    "approx_edge_betweenness_std",
    "louvain_modularity",
    "louvain_n_communities",
    "louvain_min_conductance",
    "louvain_mean_conductance",
    "louvain_max_community_frac",
    # Classical graph-theoretic bounds
    "bound_fiedler_upper",
    "bound_mohar_lower_approx",
    "bound_mohar_lower_safe",
    "bound_avg_eigenvalue_upper",
)

NODE_FEATURE_NAMES: tuple[str, ...] = (
    "degree",
    "degree_norm",
    "clustering",
    "kcore",
    "is_articulation",
)


def compute_wl_hash(graph: nx.Graph) -> str:
    """Compute 1-WL graph hash for WL-equivalence deduplication (not exact isomorphism)."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            module=r"networkx\.algorithms\.graph_hashing",
        )
        return nx.weisfeiler_lehman_graph_hash(graph)


def _compute_clustering_and_transitivity(
    graph: nx.Graph,
    nodelist: list[Any],
    degrees: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Vectorized exact local clustering and transitivity via common-neighbor counts."""
    adj = nx.adjacency_matrix(graph, nodelist=nodelist, weight=None).astype(np.int64)
    two_triangles = np.asarray(adj.multiply(adj @ adj).sum(axis=1)).ravel().astype(float)
    wedges = degrees * (degrees - 1.0)
    clustering = np.divide(
        two_triangles,
        wedges,
        out=np.zeros_like(two_triangles, dtype=float),
        where=wedges > 0,
    )
    total_wedges = float(wedges.sum())
    transitivity = float(two_triangles.sum() / total_wedges) if total_wedges > 0 else 0.0
    return clustering, transitivity


def _compute_assortativity(
    graph: nx.Graph,
    node_to_idx: dict[Any, int],
    degrees: np.ndarray,
) -> float:
    """Fast degree assortativity coefficient; returns 0.0 on constant-degree graphs."""
    if graph.number_of_edges() == 0 or float(np.std(degrees)) <= 1e-12:
        return 0.0

    edge_indices = np.array(
        [(node_to_idx[u], node_to_idx[v]) for u, v in graph.edges()],
        dtype=np.int64,
    )
    du = degrees[edge_indices[:, 0]]
    dv = degrees[edge_indices[:, 1]]
    x = np.concatenate([du, dv])
    y = np.concatenate([dv, du])
    if float(np.std(x)) <= 1e-12:
        return 0.0
    corr = float(np.corrcoef(x, y)[0, 1])
    return 0.0 if np.isnan(corr) else corr


def _compute_bfs_distance_stats(
    graph: nx.Graph,
    nodelist: list[Any],
    degrees: np.ndarray,
    rng: np.random.Generator,
    *,
    n_random_sources: int = 12,
) -> tuple[float, float, float]:
    """Approximate diameter, radius, and avg shortest path via sampled BFS runs.

    Guarantees ``2 * approx_radius >= diameter(G)`` by the triangle inequality
    for any vertex eccentricity ``min_s ecc(s)``.
    """
    n = len(nodelist)
    if n <= 15:
        sources = nodelist
        dists_all: list[int] = []
        eccs: list[int] = []
        for s in sources:
            lengths = nx.single_source_shortest_path_length(graph, s)
            eccs.append(max(lengths.values()))
            dists_all.extend(d for target, d in lengths.items() if target != s)
        return float(max(eccs)), float(min(eccs)), float(np.mean(dists_all))

    rand_indices = rng.choice(n, size=min(n_random_sources, n), replace=False)
    rand_sources = [nodelist[int(i)] for i in rand_indices]

    min_deg_node = nodelist[int(np.argmin(degrees))]
    max_deg_node = nodelist[int(np.argmax(degrees))]
    min_lengths = nx.single_source_shortest_path_length(graph, min_deg_node)
    sweep_node = max(min_lengths.items(), key=lambda kv: kv[1])[0]

    ecc_map: dict[Any, int] = {min_deg_node: max(min_lengths.values())}
    rand_dists: list[int] = []

    for s in rand_sources:
        lengths = (
            min_lengths
            if s == min_deg_node
            else nx.single_source_shortest_path_length(graph, s)
        )
        ecc_map[s] = max(lengths.values())
        rand_dists.extend(d for target, d in lengths.items() if target != s)

    for extra_node in (max_deg_node, sweep_node):
        if extra_node not in ecc_map:
            lengths = nx.single_source_shortest_path_length(graph, extra_node)
            ecc_map[extra_node] = max(lengths.values())

    approx_diam = float(max(ecc_map.values()))
    approx_radius = float(min(ecc_map.values()))
    approx_avg_sp = float(np.mean(rand_dists))
    return approx_diam, approx_radius, approx_avg_sp


def _compute_louvain_stats(
    graph: nx.Graph,
    nodelist: list[Any],
    degrees: np.ndarray,
    seed: int,
) -> tuple[float, int, float, float, float]:
    """Compute Louvain modularity, community count, and community conductances."""
    n = len(nodelist)
    comms = nx.community.louvain_communities(graph, weight=None, seed=seed)
    modularity = float(nx.community.modularity(graph, comms, weight=None))
    n_comms = len(comms)
    max_comm_frac = float(max(len(c) for c in comms) / n)

    if n_comms > 1:
        conductances = [float(nx.conductance(graph, c, weight=None)) for c in comms]
        min_cond = float(min(conductances))
        mean_cond = float(np.mean(conductances))
    else:
        # UNUSED/DEAD FALLBACK ON CURRENT DATASET: across all 6,750 graphs in
        # data/features.csv, louvain_n_communities >= 2 (0 single-community graphs),
        # so this BFS-bisection branch is never executed in our experiments and is
        # retained only as an unverified defensive guard for degenerate inputs.
        start = nodelist[int(np.argmin(degrees))]
        bfs_nodes = list(nx.bfs_tree(graph, start).nodes())
        half = max(1, n // 2)
        s_nodes = bfs_nodes[:half]
        t_nodes = bfs_nodes[half:]
        cond = float(nx.conductance(graph, s_nodes, t_nodes, weight=None))
        min_cond = cond
        mean_cond = cond

    return modularity, n_comms, min_cond, mean_cond, max_comm_frac


def _extract_core_features(
    graph: nx.Graph,
    *,
    seed: int,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract tabular feature dictionary and reusable per-node arrays."""
    nodelist = list(graph.nodes())
    n = len(nodelist)
    if n < 2:
        raise ValueError("Graph must contain at least 2 nodes.")

    node_to_idx = {node: idx for idx, node in enumerate(nodelist)}
    m = graph.number_of_edges()
    degrees = np.array([graph.degree(u) for u in nodelist], dtype=float)
    rng = np.random.default_rng(seed)

    deg_min = float(np.min(degrees))
    deg_max = float(np.max(degrees))
    deg_mean = float(np.mean(degrees))
    deg_std = float(np.std(degrees))
    deg_q25, deg_median, deg_q75 = [
        float(v) for v in np.percentile(degrees, [25.0, 50.0, 75.0])
    ]
    deg_skew = float(skew(degrees)) if deg_std > 1e-12 else 0.0
    deg_min_max_ratio = float(deg_min / deg_max) if deg_max > 0 else 0.0
    density = float((2.0 * m) / (n * (n - 1)))

    clustering, transitivity = _compute_clustering_and_transitivity(
        graph, nodelist, degrees
    )
    assortativity = _compute_assortativity(graph, node_to_idx, degrees)

    core_map = nx.core_number(graph)
    kcores = np.array([core_map[u] for u in nodelist], dtype=float)

    biconn_comps = list(nx.biconnected_components(graph))
    n_bridges = float(sum(1 for comp in biconn_comps if len(comp) == 2))
    bridge_ratio = float(n_bridges / m) if m > 0 else 0.0

    node_comp_counts = Counter(u for comp in biconn_comps for u in comp)
    art_points = {u for u, count in node_comp_counts.items() if count >= 2}
    n_art = float(len(art_points))
    art_ratio = float(n_art / n)
    is_art = np.array(
        [1.0 if u in art_points else 0.0 for u in nodelist], dtype=np.float32
    )

    approx_diam, approx_radius, approx_avg_sp = _compute_bfs_distance_stats(
        graph, nodelist, degrees, rng
    )

    k_eb = min(15, n)
    eb_values = np.array(
        list(
            nx.edge_betweenness_centrality(
                graph, k=k_eb, normalized=True, seed=seed
            ).values()
        ),
        dtype=float,
    )
    if eb_values.size == 0:
        eb_mean = eb_max = eb_std = 0.0
    else:
        eb_mean = float(np.mean(eb_values))
        eb_max = float(np.max(eb_values))
        eb_std = float(np.std(eb_values))

    modularity, n_comms, min_cond, mean_cond, max_comm_frac = _compute_louvain_stats(
        graph, nodelist, degrees, seed
    )

    bound_fiedler_upper = float((n / (n - 1)) * deg_min)
    bound_mohar_lower_approx = (
        float(4.0 / (n * approx_diam)) if approx_diam > 0 else 0.0
    )
    bound_mohar_lower_safe = (
        float(4.0 / (n * 2.0 * approx_radius)) if approx_radius > 0 else 0.0
    )
    bound_avg_eigenvalue_upper = float((2.0 * m) / (n - 1))

    features: dict[str, float] = {
        "n_nodes": float(n),
        "n_edges": float(m),
        "density": density,
        "deg_min": deg_min,
        "deg_max": deg_max,
        "deg_mean": deg_mean,
        "deg_std": deg_std,
        "deg_q25": deg_q25,
        "deg_median": deg_median,
        "deg_q75": deg_q75,
        "deg_skew": deg_skew,
        "deg_min_max_ratio": deg_min_max_ratio,
        "clustering_mean": float(np.mean(clustering)),
        "clustering_std": float(np.std(clustering)),
        "transitivity": transitivity,
        "assortativity": assortativity,
        "kcore_min": float(np.min(kcores)),
        "kcore_max": float(np.max(kcores)),
        "kcore_mean": float(np.mean(kcores)),
        "kcore_std": float(np.std(kcores)),
        "n_bridges": n_bridges,
        "bridge_ratio": bridge_ratio,
        "n_articulation_points": n_art,
        "articulation_ratio": art_ratio,
        "approx_diameter": approx_diam,
        "approx_radius": approx_radius,
        "approx_avg_shortest_path": approx_avg_sp,
        "approx_edge_betweenness_mean": eb_mean,
        "approx_edge_betweenness_max": eb_max,
        "approx_edge_betweenness_std": eb_std,
        "louvain_modularity": modularity,
        "louvain_n_communities": float(n_comms),
        "louvain_min_conductance": min_cond,
        "louvain_mean_conductance": mean_cond,
        "louvain_max_community_frac": max_comm_frac,
        "bound_fiedler_upper": bound_fiedler_upper,
        "bound_mohar_lower_approx": bound_mohar_lower_approx,
        "bound_mohar_lower_safe": bound_mohar_lower_safe,
        "bound_avg_eigenvalue_upper": bound_avg_eigenvalue_upper,
    }
    return features, degrees, clustering, kcores, is_art


def extract_tabular_features(
    graph: nx.Graph,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Extract all non-spectral graph-theoretic features for tabular ML."""
    features, _, _, _, _ = _extract_core_features(graph, seed=seed)
    return features


def extract_tabular_features_timed(
    graph: nx.Graph,
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, float], float]:
    """Return ``(features_dict, elapsed_seconds)`` for inference timing."""
    start = time.perf_counter()
    features = extract_tabular_features(graph, seed=seed)
    elapsed = time.perf_counter() - start
    return features, elapsed


def build_gnn_tensors(
    graph: nx.Graph,
    degrees: np.ndarray,
    clustering: np.ndarray,
    kcores: np.ndarray,
    is_art: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build PyG-compatible ``(node_features, edge_index)`` from relabeled graph."""
    n = graph.number_of_nodes()
    nodelist = list(graph.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(nodelist)}

    deg_norm = degrees / float(n - 1)
    x = np.column_stack(
        [
            degrees.astype(np.float32),
            deg_norm.astype(np.float32),
            clustering.astype(np.float32),
            kcores.astype(np.float32),
            is_art.astype(np.float32),
        ]
    ).astype(np.float32)

    edges = [(node_to_idx[u], node_to_idx[v]) for u, v in graph.edges()]
    if edges:
        src = [u for u, _ in edges] + [v for _, v in edges]
        dst = [v for _, v in edges] + [u for u, _ in edges]
        edge_index = np.array([src, dst], dtype=np.int64)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
    return x, edge_index


def extract_tabular_and_gnn(
    graph: nx.Graph,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Extract timed tabular features and synchronized GNN arrays in one pass."""
    start = time.perf_counter()
    features, degrees, clustering, kcores, is_art = _extract_core_features(
        graph, seed=seed
    )
    feature_time_sec = time.perf_counter() - start
    x, edge_index = build_gnn_tensors(graph, degrees, clustering, kcores, is_art)
    return {
        "tabular_features": features,
        "feature_time_sec": feature_time_sec,
        "x": x,
        "edge_index": edge_index,
    }
