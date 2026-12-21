"""Diagnose Louvain community structure on worst-error Lollipop graphs (Item 3).

Loads graphs from ``data/graphs_gnn.pkl``, reconstructs each NetworkX graph, runs
Louvain with the exact dataset seed (``seed + graph_id``), reports community sizes,
per-community conductances, where tail/bridge/articulation nodes land, and the
conductance of the true structural cut (tail vs. dense cluster).  Also verifies
whether the single-community fallback branch in ``src/features.py`` is ever triggered
in ``data/features.csv``.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src.spectral import DEFAULT_SEED

DEFAULT_TARGET_IDS: tuple[int, ...] = (6143, 6084, 5898)


def count_single_community_graphs(features_csv: Path) -> tuple[int, int]:
    """Return ``(n_single_community, n_total)`` from a features CSV."""
    df = pd.read_csv(features_csv, usecols=["louvain_n_communities"])
    n_single = int((df["louvain_n_communities"] == 1).sum())
    return n_single, int(len(df))


def reconstruct_graph_from_gnn_entry(entry: dict[str, Any]) -> nx.Graph:
    """Reconstruct an undirected simple nx.Graph from a ``graphs_gnn.pkl`` record."""
    g = nx.Graph()
    n = int(entry["n_nodes"])
    g.add_nodes_from(range(n))
    edge_index = np.asarray(entry["edge_index"], dtype=np.int64)
    if edge_index.size > 0:
        for u, v in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            if u < v:
                g.add_edge(u, v)
    return g


def identify_lollipop_tail(graph: nx.Graph) -> tuple[set[int], set[int], set[int]]:
    """Identify bridge edges' tail nodes vs dense clique nodes in a Lollipop graph.

    Returns ``(tail_nodes, bridge_nodes, dense_nodes)`` where ``tail_nodes`` are the
    nodes belonging to the path tail (excluding the clique attachment hub if it sits
    in a 2-connected block of size > 2), ``bridge_nodes`` are endpoints of bridge edges,
    and ``dense_nodes`` are the remaining nodes (the dense cluster).
    """
    biconn_comps = list(nx.biconnected_components(graph))
    bridge_comps = [set(c) for c in biconn_comps if len(c) == 2]
    non_bridge_comps = [set(c) for c in biconn_comps if len(c) > 2]

    bridge_nodes: set[int] = set().union(*bridge_comps) if bridge_comps else set()
    if non_bridge_comps:
        dense_nodes = max(non_bridge_comps, key=len)
        tail_nodes = set(graph.nodes()) - dense_nodes
    else:
        dense_nodes = set()
        tail_nodes = set(graph.nodes())
    return tail_nodes, bridge_nodes, dense_nodes


def diagnose_graph_louvain(
    graph: nx.Graph,
    *,
    graph_id: int,
    seed: int = DEFAULT_SEED,
    lambda2_true: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Louvain and compare against the structural tail-vs-dense cut."""
    n = graph.number_of_nodes()
    m = graph.number_of_edges()
    graph_seed = int(seed + graph_id)

    comms = nx.community.louvain_communities(graph, weight=None, seed=graph_seed)
    comms_sorted = sorted(comms, key=len, reverse=True)
    modularity = float(nx.community.modularity(graph, comms_sorted, weight=None))
    n_comms = len(comms_sorted)

    tail_nodes, bridge_nodes, dense_nodes = identify_lollipop_tail(graph)
    true_tail_cond = (
        float(nx.conductance(graph, tail_nodes, dense_nodes, weight=None))
        if tail_nodes and dense_nodes
        else float("nan")
    )

    # Also compute exact path-tail volume/cut details
    tail_cut_edges = (
        int(nx.cut_size(graph, tail_nodes, dense_nodes))
        if tail_nodes and dense_nodes
        else 0
    )
    tail_vol = int(sum(graph.degree(u) for u in tail_nodes)) if tail_nodes else 0
    dense_vol = int(sum(graph.degree(u) for u in dense_nodes)) if dense_nodes else 0

    comm_rows: list[dict[str, Any]] = []
    conds: list[float] = []
    for idx, comm in enumerate(comms_sorted):
        c_set = set(comm)
        c_cond = (
            float(nx.conductance(graph, c_set, weight=None)) if n_comms > 1 else float("nan")
        )
        if np.isfinite(c_cond):
            conds.append(c_cond)
        c_vol = int(sum(graph.degree(u) for u in c_set))
        c_cut = int(nx.cut_size(graph, c_set))
        comm_rows.append(
            {
                "graph_id": graph_id,
                "comm_idx": idx,
                "comm_size": len(c_set),
                "comm_frac": len(c_set) / n,
                "comm_volume": c_vol,
                "comm_cut_edges": c_cut,
                "conductance": c_cond,
                "n_tail_nodes": len(c_set & tail_nodes),
                "n_bridge_nodes": len(c_set & bridge_nodes),
                "n_dense_nodes": len(c_set & dense_nodes),
                "deg_min_in_comm": int(min(graph.degree(u) for u in c_set)),
                "deg_max_in_comm": int(max(graph.degree(u) for u in c_set)),
            }
        )

    # Compare against minimum conductance across all tail prefix cuts along BFS from degree-1 node
    deg1_nodes = [u for u in graph.nodes() if graph.degree(u) == 1]
    best_sweep_cond = float("nan")
    best_sweep_size = -1
    if deg1_nodes:
        bfs_order = list(nx.bfs_tree(graph, deg1_nodes[0]).nodes())
        best_c = float("inf")
        for k in range(1, n):
            s = bfs_order[:k]
            c_val = float(nx.conductance(graph, s, weight=None))
            if c_val < best_c:
                best_c = c_val
                best_sweep_size = k
        best_sweep_cond = best_c

    summary = {
        "graph_id": graph_id,
        "graph_seed": graph_seed,
        "n_nodes": n,
        "n_edges": m,
        "lambda2_true": float(lambda2_true) if lambda2_true is not None else float("nan"),
        "tail_size": len(tail_nodes),
        "dense_size": len(dense_nodes),
        "n_bridge_nodes": len(bridge_nodes),
        "tail_volume": tail_vol,
        "dense_volume": dense_vol,
        "tail_cut_edges": tail_cut_edges,
        "true_tail_conductance": true_tail_cond,
        "bfs_sweep_best_cond": best_sweep_cond,
        "bfs_sweep_best_size": best_sweep_size,
        "louvain_n_communities": n_comms,
        "louvain_modularity": modularity,
        "louvain_comm_sizes": ";".join(str(len(c)) for c in comms_sorted),
        "louvain_comm_conductances": ";".join(
            f"{r['conductance']:.6f}" for r in comm_rows
        ),
        "louvain_min_conductance": float(min(conds)) if conds else float("nan"),
        "tail_split_across_comms": sum(1 for r in comm_rows if r["n_tail_nodes"] > 0),
        "dense_split_across_comms": sum(1 for r in comm_rows if r["n_dense_nodes"] > 0),
        "fallback_triggered": n_comms == 1,
    }
    return summary, comm_rows


def run_diagnostic(
    *,
    pkl_path: Path = Path("data/graphs_gnn.pkl"),
    features_csv: Path = Path("data/features.csv"),
    target_ids: tuple[int, ...] = DEFAULT_TARGET_IDS,
    results_dir: Path = Path("results"),
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Run Louvain diagnosis on target Lollipop graphs and check fallback usage."""
    n_single, n_total = count_single_community_graphs(features_csv)
    feat_df = pd.read_csv(features_csv)
    feat_lookup = feat_df.set_index("graph_id")

    with pkl_path.open("rb") as f:
        payload = pickle.load(f)
    gnn_lookup = {int(g["graph_id"]): g for g in payload["graphs"]}

    summaries: list[dict[str, Any]] = []
    comm_details: list[dict[str, Any]] = []

    for gid in target_ids:
        entry = gnn_lookup[gid]
        g = reconstruct_graph_from_gnn_entry(entry)
        s_row, c_rows = diagnose_graph_louvain(
            g,
            graph_id=gid,
            seed=seed,
            lambda2_true=float(entry["lambda2"]),
        )
        # Verify reproduction matches features.csv
        if gid in feat_lookup.index:
            s_row["csv_louvain_n_communities"] = int(feat_lookup.loc[gid, "louvain_n_communities"])
            s_row["csv_louvain_min_conductance"] = float(feat_lookup.loc[gid, "louvain_min_conductance"])
            s_row["csv_louvain_modularity"] = float(feat_lookup.loc[gid, "louvain_modularity"])
            s_row["matches_csv"] = (
                s_row["louvain_n_communities"] == s_row["csv_louvain_n_communities"]
                and abs(s_row["louvain_min_conductance"] - s_row["csv_louvain_min_conductance"]) < 1e-9
            )
            s_row["subfamily"] = str(feat_lookup.loc[gid, "subfamily"])
            s_row["n_bridges"] = int(feat_lookup.loc[gid, "n_bridges"])
        summaries.append(s_row)
        comm_details.extend(c_rows)

    summary_df = pd.DataFrame(summaries)
    comm_df = pd.DataFrame(comm_details)
    # Also check how many Lollipop graphs overall have louvain_n_communities == 1 or high conductance
    lollipop_df = feat_df[feat_df["subfamily"] == "lollipop"]
    stats = {
        "n_total_graphs": n_total,
        "n_single_community_all": n_single,
        "n_lollipop_total": int(len(lollipop_df)),
        "n_lollipop_single_community": int((lollipop_df["louvain_n_communities"] == 1).sum()),
        "n_lollipop_cond_gt_05": int((lollipop_df["louvain_min_conductance"] > 0.5).sum()),
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(results_dir / "diag_lollipop_louvain_summary.csv", index=False)
    comm_df.to_csv(results_dir / "diag_lollipop_louvain_communities.csv", index=False)
    pd.DataFrame([stats]).to_csv(results_dir / "diag_lollipop_dataset_stats.csv", index=False)
    return summary_df, comm_df, stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diagnose Louvain failure mode on Lollipop graphs.")
    p.add_argument("--pkl-path", type=Path, default=Path("data/graphs_gnn.pkl"))
    p.add_argument("--features-csv", type=Path, default=Path("data/features.csv"))
    p.add_argument("--graph-ids", type=int, nargs="+", default=list(DEFAULT_TARGET_IDS))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    summary_df, comm_df, stats = run_diagnostic(
        pkl_path=args.pkl_path,
        features_csv=args.features_csv,
        target_ids=tuple(args.graph_ids),
        results_dir=args.results_dir,
        seed=args.seed,
    )
    print("=== Dataset-wide Louvain Single-Community Check ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print("\n=== Target Lollipop Summary ===")
    cols = [
        "graph_id",
        "n_nodes",
        "tail_size",
        "dense_size",
        "n_bridges",
        "lambda2_true",
        "true_tail_conductance",
        "bfs_sweep_best_cond",
        "bfs_sweep_best_size",
        "louvain_n_communities",
        "louvain_modularity",
        "louvain_comm_sizes",
        "louvain_min_conductance",
        "csv_louvain_min_conductance",
        "tail_split_across_comms",
        "dense_split_across_comms",
        "matches_csv",
    ]
    print(summary_df[cols].round(6).to_string(index=False))

    print("\n=== Per-Community Breakdown ===")
    print(comm_df.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
