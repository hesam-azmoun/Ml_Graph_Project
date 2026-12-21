"""Diagnose WL hash collision behavior on regular graphs (Item 10)."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd

from src.features import compute_wl_hash
from src.spectral import compute_lambda2


def run_wl_diagnostic(
    *,
    features_csv: Path = Path("data/features.csv"),
    results_dir: Path = Path("results"),
    n_samples: int = 5,
    degree: int = 4,
    n_nodes: int = 40,
    base_seed: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Demonstrate WL hash collapse on non-isomorphic d-regular graphs."""
    df = pd.read_csv(features_csv)
    rr = df[df["family"] == "Random_Regular"]

    demo_rows = []
    for idx in range(n_samples):
        seed = base_seed + idx
        g = nx.random_regular_graph(degree, n_nodes, seed=seed)
        demo_rows.append(
            {
                "sample_idx": idx,
                "seed": seed,
                "n_nodes": n_nodes,
                "degree": degree,
                "wl_hash": compute_wl_hash(g),
                "lambda2": compute_lambda2(g),
            }
        )
    demo_df = pd.DataFrame(demo_rows)

    summary_df = pd.DataFrame(
        [
            {
                "total_graphs": int(len(df)),
                "unique_wl_hashes": int(df["wl_hash"].nunique()),
                "random_regular_total": int(len(rr)),
                "random_regular_distinct_n_d": int(
                    rr[["n_nodes", "deg_min"]].drop_duplicates().shape[0]
                ),
                "demo_n_samples": n_samples,
                "demo_degree": degree,
                "demo_n_nodes": n_nodes,
                "demo_unique_wl_hashes": int(demo_df["wl_hash"].nunique()),
                "demo_lambda2_min": float(demo_df["lambda2"].min()),
                "demo_lambda2_max": float(demo_df["lambda2"].max()),
            }
        ]
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    demo_df.to_csv(results_dir / "diag_wl_regular_demo.csv", index=False)
    summary_df.to_csv(results_dir / "diag_wl_summary.csv", index=False)
    return demo_df, summary_df


def main() -> None:
    demo_df, summary_df = run_wl_diagnostic()
    print("=== WL Hash Summary ===")
    print(summary_df.to_string(index=False))
    print("\n=== 5 Random 4-Regular Graphs (n=40) ===")
    print(demo_df.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
