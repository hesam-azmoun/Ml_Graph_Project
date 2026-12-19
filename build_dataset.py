"""Build synchronized tabular (features.csv) and GNN (graphs_gnn.pkl) datasets."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.families import FAMILY_NAMES, generate_family_graph
from src.features import (
    FEATURE_COLUMNS,
    NODE_FEATURE_NAMES,
    compute_wl_hash,
    extract_tabular_and_gnn,
)
from src.spectral import DEFAULT_SEED, compute_lambda2_timed


def _assign_splits(n_items: int, rng: np.random.Generator) -> list[str]:
    """Assign exact 70% train / 15% val / 15% test labels in shuffled order."""
    n_train = int(round(0.70 * n_items))
    n_val = int(round(0.15 * n_items))
    n_test = n_items - n_train - n_val
    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    perm = rng.permutation(n_items)
    return [labels[i] for i in perm]


def _collect_family_samples(
    family: str,
    count: int,
    n_min: int,
    n_max: int,
    seen_hashes: set[str],
    rng: np.random.Generator,
    *,
    split_mode: str,
    max_collision_multiplier: int = 30,
) -> list[dict[str, Any]]:
    """Sample ``count`` WL-unique connected graphs for a single family."""
    collected: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = max(count * max_collision_multiplier, count + 200)

    while len(collected) < count and attempts < max_attempts:
        attempts += 1
        graph, subfamily = generate_family_graph(family, n_min, n_max, rng)
        wl_hash = compute_wl_hash(graph)
        if wl_hash in seen_hashes:
            continue
        seen_hashes.add(wl_hash)
        collected.append(
            {
                "graph": graph,
                "family": family,
                "subfamily": subfamily,
                "wl_hash": wl_hash,
            }
        )

    if len(collected) < count:
        raise RuntimeError(
            f"Only collected {len(collected)}/{count} unique WL-non-isomorphic graphs "
            f"for family={family!r} ({split_mode}, n in [{n_min}, {n_max}])."
        )

    splits = (
        ["test_large"] * count
        if split_mode == "test_large"
        else _assign_splits(count, rng)
    )
    for item, split in zip(collected, splits):
        item["split"] = split
    return collected


def build_datasets(
    *,
    per_family_main: int = 700,
    per_family_large: int = 50,
    main_n_range: tuple[int, int] = (20, 150),
    large_n_range: tuple[int, int] = (200, 350),
    seed: int = DEFAULT_SEED,
    output_dir: Path = Path("data"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate main and test_large graphs, extract features, and save outputs."""
    rng = np.random.default_rng(seed)
    seen_hashes: set[str] = set()
    raw_records: list[dict[str, Any]] = []

    for family in FAMILY_NAMES:
        raw_records.extend(
            _collect_family_samples(
                family,
                per_family_main,
                main_n_range[0],
                main_n_range[1],
                seen_hashes,
                rng,
                split_mode="main",
            )
        )

    for family in FAMILY_NAMES:
        raw_records.extend(
            _collect_family_samples(
                family,
                per_family_large,
                large_n_range[0],
                large_n_range[1],
                seen_hashes,
                rng,
                split_mode="test_large",
            )
        )

    csv_rows: list[dict[str, Any]] = []
    gnn_graphs: list[dict[str, Any]] = []

    for graph_id, rec in enumerate(tqdm(raw_records, desc="Extracting features & labels")):
        graph = rec["graph"]
        graph_seed = int(seed + graph_id)

        lambda2, spectral_time_sec = compute_lambda2_timed(
            graph,
            method="auto",
            dense_threshold=200,
            assume_connected=True,
            seed=graph_seed,
        )
        extracted = extract_tabular_and_gnn(graph, seed=graph_seed)
        tab_feats = extracted["tabular_features"]

        row: dict[str, Any] = {
            "graph_id": graph_id,
            "split": rec["split"],
            "family": rec["family"],
            "subfamily": rec["subfamily"],
            "wl_hash": rec["wl_hash"],
            "lambda2": lambda2,
            "spectral_time_sec": spectral_time_sec,
            "feature_time_sec": extracted["feature_time_sec"],
        }
        row.update(tab_feats)
        csv_rows.append(row)

        gnn_graphs.append(
            {
                "graph_id": graph_id,
                "split": rec["split"],
                "family": rec["family"],
                "subfamily": rec["subfamily"],
                "n_nodes": int(tab_feats["n_nodes"]),
                "n_edges": int(tab_feats["n_edges"]),
                "deg_min": float(tab_feats["deg_min"]),
                "bound_fiedler_upper": float(tab_feats["bound_fiedler_upper"]),
                "bound_mohar_lower_safe": float(tab_feats["bound_mohar_lower_safe"]),
                "lambda2": float(lambda2),
                "x": extracted["x"],
                "edge_index": extracted["edge_index"],
            }
        )

    ordered_cols = [
        "graph_id",
        "split",
        "family",
        "subfamily",
        "wl_hash",
        "lambda2",
        "spectral_time_sec",
        "feature_time_sec",
        *FEATURE_COLUMNS,
    ]
    df = pd.DataFrame(csv_rows)[ordered_cols]

    gnn_payload: dict[str, Any] = {
        "seed": seed,
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "graphs": gnn_graphs,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "features.csv"
    pkl_path = output_dir / "graphs_gnn.pkl"

    df.to_csv(csv_path, index=False)
    with pkl_path.open("wb") as f:
        pickle.dump(gnn_payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    return df, gnn_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build graph ML & GNN datasets.")
    parser.add_argument("--per-family-main", type=int, default=700)
    parser.add_argument("--per-family-large", type=int, default=50)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, payload = build_datasets(
        per_family_main=args.per_family_main,
        per_family_large=args.per_family_large,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print("\nDataset build complete!")
    print(f"Total graphs: {len(df)} (GNN entries: {len(payload['graphs'])})")
    print("Split counts:\n", df["split"].value_counts().to_string())
    print("\nFamily x Split counts:\n", pd.crosstab(df["family"], df["split"]).to_string())


if __name__ == "__main__":
    main()
