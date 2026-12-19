"""Generators for the 9 diverse graph families used in dataset construction."""

from __future__ import annotations

import math
from typing import Callable

import networkx as nx
import numpy as np

from src.spectral import prepare_simple_connected_graph

FAMILY_NAMES: tuple[str, ...] = (
    "ER",
    "BA",
    "WS",
    "Random_Regular",
    "SBM",
    "RGG",
    "Tree",
    "Grid",
    "Bottleneck",
)


def _nx_seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


def _sample_er(n_min: int, n_max: int, rng: np.random.Generator) -> tuple[nx.Graph, str]:
    n = int(rng.integers(n_min, n_max + 1))
    p_thresh = math.log(n) / n
    if rng.random() < 0.5:
        c = float(rng.uniform(1.1, 3.2))
        p = min(0.75, max(p_thresh * c, 2.0 / n))
        sub = "er_sparse"
    else:
        low = min(0.12, max(0.03, 3.0 * p_thresh))
        high = 0.60 if n <= 160 else 0.35
        p = float(np.exp(rng.uniform(math.log(low), math.log(max(low + 1e-4, high)))))
        sub = "er_dense_log"
    return nx.fast_gnp_random_graph(n, p, seed=_nx_seed(rng)), sub


def _sample_ba(n_min: int, n_max: int, rng: np.random.Generator) -> tuple[nx.Graph, str]:
    n = int(rng.integers(n_min, n_max + 1))
    max_m = max(2, min(14, n // 4))
    if rng.random() < 0.55:
        m = int(rng.integers(1, min(5, max_m + 1)))
    else:
        m = int(rng.integers(2, max_m + 1))
    return nx.barabasi_albert_graph(n, m, seed=_nx_seed(rng)), f"ba_m{m}"


def _sample_ws(n_min: int, n_max: int, rng: np.random.Generator) -> tuple[nx.Graph, str]:
    n = int(rng.integers(n_min, n_max + 1))
    k_choices = [k for k in (2, 4, 6, 8, 10, 12, 16) if k < n]
    k = int(rng.choice(k_choices))
    p = float(np.exp(rng.uniform(math.log(0.005), math.log(0.80))))
    try:
        graph = nx.connected_watts_strogatz_graph(n, k, p, tries=40, seed=_nx_seed(rng))
    except nx.NetworkXError:
        graph = nx.watts_strogatz_graph(n, k, p, seed=_nx_seed(rng))
    return graph, f"ws_k{k}"


def _sample_random_regular(
    n_min: int, n_max: int, rng: np.random.Generator
) -> tuple[nx.Graph, str]:
    n = int(rng.integers(n_min, n_max + 1))
    max_d = min(18, n - 1)
    if rng.random() < 0.6:
        d = int(rng.integers(3, min(8, max_d + 1)))
    else:
        d = int(rng.integers(3, max_d + 1))
    if (d * n) % 2 == 1:
        if n + 1 <= n_max:
            n += 1
        elif n - 1 >= n_min:
            n -= 1
        else:
            d = d - 1 if d > 3 else d + 1
    return nx.random_regular_graph(d, n, seed=_nx_seed(rng)), f"reg_d{d}"


def _sample_sbm(n_min: int, n_max: int, rng: np.random.Generator) -> tuple[nx.Graph, str]:
    n = int(rng.integers(n_min, n_max + 1))
    max_blocks = min(5, max(2, n // 6))
    n_blocks = int(rng.integers(2, max_blocks + 1))
    min_block_size = 4
    remainder = n - n_blocks * min_block_size
    cuts = np.sort(rng.integers(0, remainder + 1, size=n_blocks - 1)) if remainder > 0 else np.zeros(n_blocks - 1, dtype=int)
    parts = np.diff(np.concatenate(([0], cuts, [remainder])))
    sizes = [int(min_block_size + p) for p in parts]

    p_in = float(rng.uniform(0.25, 0.85))
    p_out = float(np.exp(rng.uniform(math.log(0.002), math.log(min(0.12, 0.35 * p_in)))))
    probs = np.full((n_blocks, n_blocks), p_out, dtype=float)
    np.fill_diagonal(probs, p_in)
    graph = nx.stochastic_block_model(sizes, probs.tolist(), seed=_nx_seed(rng))
    return graph, f"sbm_b{n_blocks}"


def _sample_rgg(n_min: int, n_max: int, rng: np.random.Generator) -> tuple[nx.Graph, str]:
    n = int(rng.integers(n_min, n_max + 1))
    r_crit = math.sqrt(math.log(n) / (math.pi * n))
    mult = float(rng.uniform(1.12, 3.0))
    radius = min(0.55, mult * r_crit)
    return nx.random_geometric_graph(n, radius, seed=_nx_seed(rng)), "rgg_2d"


def _random_spanning_tree(base_graph: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    """Build a random spanning tree via randomized DFS/BFS traversal."""
    nodes = list(base_graph.nodes())
    start = nodes[int(rng.integers(0, len(nodes)))]
    visited = {start}
    tree = nx.Graph()
    tree.add_nodes_from(nodes)
    frontier = [start]
    while frontier:
        if rng.random() < 0.7:
            idx = len(frontier) - 1
        else:
            idx = int(rng.integers(0, len(frontier)))
        u = frontier[idx]
        neighbors = [v for v in base_graph.neighbors(u) if v not in visited]
        if neighbors:
            v = neighbors[int(rng.integers(0, len(neighbors)))]
            visited.add(v)
            tree.add_edge(u, v)
            frontier.append(v)
        else:
            frontier.pop(idx)
    return tree


def _sample_tree(n_min: int, n_max: int, rng: np.random.Generator) -> tuple[nx.Graph, str]:
    n = int(rng.integers(n_min, n_max + 1))
    u = rng.random()
    if u < 0.35:
        return nx.random_labeled_tree(n, seed=_nx_seed(rng)), "tree_uniform"
    if u < 0.60:
        gamma = float(rng.uniform(2.0, 3.2))
        try:
            g = nx.random_powerlaw_tree(n, gamma=gamma, tries=400, seed=_nx_seed(rng))
            return g, "tree_powerlaw"
        except nx.NetworkXError:
            return nx.barabasi_albert_graph(n, 1, seed=_nx_seed(rng)), "tree_ba1"
    if u < 0.85:
        spine_len = int(rng.integers(max(3, n // 3), max(4, (4 * n) // 5 + 1)))
        spine_len = min(spine_len, n)
        g = nx.path_graph(spine_len)
        for node in range(spine_len, n):
            attach_to = int(rng.integers(0, node))
            g.add_edge(node, attach_to)
        return g, "tree_caterpillar"

    base = nx.fast_gnp_random_graph(n, min(0.4, 3.0 * math.log(n) / n), seed=_nx_seed(rng))
    base = prepare_simple_connected_graph(base, relabel=True)
    return _random_spanning_tree(base, rng), "tree_spanning"


def _dilute_lattice(
    graph: nx.Graph,
    target_n: int,
    rng: np.random.Generator,
    *,
    edge_drop_prob: float,
) -> nx.Graph:
    """Relabel lattice, optionally trim peripheral nodes and drop random edges."""
    g = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    if g.number_of_nodes() > target_n:
        start = int(rng.integers(0, g.number_of_nodes()))
        bfs_order = list(nx.bfs_tree(g, start).nodes())
        g = g.subgraph(bfs_order[:target_n]).copy()
    if edge_drop_prob > 0.0 and g.number_of_edges() > g.number_of_nodes():
        edges = list(g.edges())
        keep_mask = rng.random(len(edges)) >= edge_drop_prob
        for edge, keep in zip(edges, keep_mask):
            if not keep:
                g.remove_edge(*edge)
    return g


def _sample_grid(n_min: int, n_max: int, rng: np.random.Generator) -> tuple[nx.Graph, str]:
    target_n = int(rng.integers(n_min, n_max + 1))
    u = rng.random()

    if u < 0.55:
        aspect = float(rng.uniform(0.35, 1.0))
        r = max(2, int(round(math.sqrt(target_n * aspect))))
        c = max(2, int(math.ceil(target_n / r)))
        if r * c < n_min:
            c = max(c, math.ceil(n_min / r))
        periodic = bool(rng.random() < 0.25)
        raw = nx.grid_2d_graph(r, c, periodic=periodic)
        drop_p = 0.0 if rng.random() < 0.15 else float(rng.uniform(0.01, 0.12))
        sub = "grid_torus" if periodic else "grid_2d"
        return _dilute_lattice(raw, target_n, rng, edge_drop_prob=drop_p), sub

    if u < 0.78:
        a = max(2, int(round(target_n ** (1.0 / 3.0))))
        b = max(2, a)
        c = max(2, int(math.ceil(target_n / (a * b))))
        periodic = bool(rng.random() < 0.20)
        raw = nx.grid_graph(dim=[a, b, c], periodic=periodic)
        drop_p = 0.0 if rng.random() < 0.20 else float(rng.uniform(0.01, 0.12))
        return _dilute_lattice(raw, target_n, rng, edge_drop_prob=drop_p), "grid_3d"

    if u < 0.90:
        side = max(3, int(round(math.sqrt(target_n))))
        raw = nx.triangular_lattice_graph(side, side + 1)
        drop_p = 0.0 if rng.random() < 0.20 else float(rng.uniform(0.01, 0.10))
        return _dilute_lattice(raw, target_n, rng, edge_drop_prob=drop_p), "grid_triangular"

    side = max(2, int(round(math.sqrt(target_n / 2.0))))
    raw = nx.hexagonal_lattice_graph(side, side)
    drop_p = 0.0 if rng.random() < 0.20 else float(rng.uniform(0.01, 0.08))
    return _dilute_lattice(raw, target_n, rng, edge_drop_prob=drop_p), "grid_hexagonal"


def _build_asymmetric_barbell(
    m1: int, m2: int, bridge_len: int
) -> nx.Graph:
    """Create two cliques of sizes m1, m2 joined by a path of bridge_len nodes."""
    g1 = nx.complete_graph(m1)
    g2 = nx.relabel_nodes(nx.complete_graph(m2), {i: m1 + bridge_len + i for i in range(m2)})
    g = nx.compose(g1, g2)
    if bridge_len == 0:
        g.add_edge(m1 - 1, m1)
    else:
        prev = m1 - 1
        for offset in range(bridge_len):
            curr = m1 + offset
            g.add_edge(prev, curr)
            prev = curr
        g.add_edge(prev, m1 + bridge_len)
    return g


def _sample_bottleneck(
    n_min: int, n_max: int, rng: np.random.Generator
) -> tuple[nx.Graph, str]:
    target_n = int(rng.integers(n_min, n_max + 1))
    u = rng.random()

    if u < 0.34:
        # Barbell (symmetric & asymmetric)
        if rng.random() < 0.4:
            m1 = int(rng.integers(4, max(5, target_n // 2)))
            m2 = target_n - 2 * m1
            if m2 < 0:
                m1 = max(4, (target_n - 1) // 2)
                m2 = target_n - 2 * m1
            return nx.barbell_graph(m1, m2), "barbell_sym"

        bridge_len = int(rng.integers(0, max(2, target_n // 2)))
        rem = target_n - bridge_len
        m1 = int(rng.integers(4, max(5, rem - 3)))
        m2 = rem - m1
        if m2 < 4:
            m1 = max(4, rem // 2)
            m2 = rem - m1
        return _build_asymmetric_barbell(m1, m2, bridge_len), "barbell_asym"

    if u < 0.67:
        # Lollipop
        m = int(rng.integers(4, max(5, target_n - 2)))
        path_len = target_n - m
        return nx.lollipop_graph(m, path_len), "lollipop"

    # Relaxed Caveman
    k = int(rng.integers(4, min(20, max(5, target_n // 3))))
    l = max(2, target_n // k)
    p = float(rng.uniform(0.02, 0.25))
    raw = nx.relaxed_caveman_graph(l, k, p, seed=_nx_seed(rng))
    return raw, "relaxed_caveman"


_FAMILY_SAMPLERS: dict[str, Callable[[int, int, np.random.Generator], tuple[nx.Graph, str]]] = {
    "ER": _sample_er,
    "BA": _sample_ba,
    "WS": _sample_ws,
    "Random_Regular": _sample_random_regular,
    "SBM": _sample_sbm,
    "RGG": _sample_rgg,
    "Tree": _sample_tree,
    "Grid": _sample_grid,
    "Bottleneck": _sample_bottleneck,
}


def generate_family_graph(
    family: str,
    n_min: int,
    n_max: int,
    rng: np.random.Generator,
    *,
    max_attempts: int = 80,
) -> tuple[nx.Graph, str]:
    """Sample a simple connected graph from ``family`` with ``n_min <= n <= n_max``."""
    sampler = _FAMILY_SAMPLERS.get(family)
    if sampler is None:
        raise ValueError(f"Unknown graph family: {family!r}")

    for _ in range(max_attempts):
        raw, subfamily = sampler(n_min, n_max, rng)
        try:
            clean = prepare_simple_connected_graph(raw, relabel=True)
        except ValueError:
            continue
        n = clean.number_of_nodes()
        if n_min <= n <= n_max:
            return clean, subfamily

    raise RuntimeError(
        f"Failed to sample connected graph in [{n_min}, {n_max}] for family={family!r} "
        f"after {max_attempts} attempts."
    )
