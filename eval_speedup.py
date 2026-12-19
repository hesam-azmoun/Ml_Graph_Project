"""Step 5b: Runtime speedup benchmark comparing ML inference vs. exact spectral solvers."""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.bounds import clip_predictions_to_bounds
from src.features import FEATURE_COLUMNS, extract_tabular_features_timed
from src.models import inverse_transform_target
from src.spectral import DEFAULT_SEED, compute_lambda2_timed, prepare_simple_connected_graph


def _build_benchmark_graphs(n: int, seed: int) -> list[tuple[str, nx.Graph]]:
    """Construct 3 sparse-to-moderate connected topologies of size ~n."""
    er_p = min(0.25, max(0.01, (2.2 * np.log(n)) / n))
    raw_cases = [
        ("BA_m4", nx.barabasi_albert_graph(n, 4, seed=seed)),
        ("WS_k8", nx.connected_watts_strogatz_graph(n, 8, 0.15, tries=40, seed=seed)),
        ("ER_sparse", nx.fast_gnp_random_graph(n, er_p, seed=seed)),
    ]
    return [(label, prepare_simple_connected_graph(g, relabel=True)) for label, g in raw_cases]


def _predict_single_timed(
    bundle: dict[str, Any],
    model_name: str,
    feats: dict[str, float],
) -> tuple[float, float]:
    """Time tabular vector assembly, model prediction, and bound clipping."""
    entry = bundle["models"][model_name]
    est = entry["estimator"]
    target_mode = entry["target_mode"]
    row_df = pd.DataFrame([feats])
    X = row_df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)

    t0 = time.perf_counter()
    y_trans = est.predict(X)
    y_raw = inverse_transform_target(
        y_trans, np.array([feats["deg_min"]], dtype=float), target_mode
    )
    y_clip = clip_predictions_to_bounds(y_raw, row_df)
    elapsed = time.perf_counter() - t0
    return float(y_clip[0]), elapsed


def run_speedup_benchmark(
    *,
    sizes: tuple[int, ...] = (100, 300, 600, 1000, 2000, 3000),
    bundle_path: Path = Path("models/tabular_models_bundle.pkl"),
    results_dir: Path = Path("results"),
    figures_dir: Path = Path("figures"),
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run timing benchmark over graph sizes and compare ML vs spectral solvers."""
    with bundle_path.open("rb") as f:
        bundle = pickle.load(f)

    # Warm up predictors & feature extractor once to avoid cold-start overhead bias
    warm_g = prepare_simple_connected_graph(nx.barabasi_albert_graph(60, 4, seed=seed), relabel=True)
    warm_feats, _ = extract_tabular_features_timed(warm_g, seed=seed)
    _predict_single_timed(bundle, "XGBoost", warm_feats)
    _predict_single_timed(bundle, "MLP", warm_feats)
    compute_lambda2_timed(warm_g, method="eigvalsh", assume_connected=True, seed=seed)
    compute_lambda2_timed(warm_g, method="eigsh", assume_connected=True, seed=seed)

    raw_rows: list[dict[str, Any]] = []
    for idx, n in enumerate(sizes):
        for topo_idx, (topo, g) in enumerate(_build_benchmark_graphs(n, seed + idx * 10)):
            feats, feat_t = extract_tabular_features_timed(g, seed=seed + topo_idx)
            pred_xgb, xgb_t = _predict_single_timed(bundle, "XGBoost", feats)
            pred_mlp, mlp_t = _predict_single_timed(bundle, "MLP", feats)

            l2_ev, ev_t = compute_lambda2_timed(
                g, method="eigvalsh", assume_connected=True, seed=seed
            )
            _, es_t = compute_lambda2_timed(
                g, method="eigsh", assume_connected=True, seed=seed
            )
            _, tm_t = compute_lambda2_timed(
                g, method="tracemin_lu", assume_connected=True, seed=seed
            )

            ml_xgb_t = feat_t + xgb_t
            ml_mlp_t = feat_t + mlp_t
            raw_rows.append(
                {
                    "target_n": n,
                    "actual_n": g.number_of_nodes(),
                    "n_edges": g.number_of_edges(),
                    "topology": topo,
                    "lambda2": l2_ev,
                    "pred_xgb": pred_xgb,
                    "pred_mlp": pred_mlp,
                    "feature_time_sec": feat_t,
                    "xgb_predict_time_sec": xgb_t,
                    "mlp_predict_time_sec": mlp_t,
                    "ml_xgb_total_sec": ml_xgb_t,
                    "ml_mlp_total_sec": ml_mlp_t,
                    "eigvalsh_sec": ev_t,
                    "eigsh_sec": es_t,
                    "tracemin_lu_sec": tm_t,
                    "speedup_vs_eigvalsh": ev_t / ml_xgb_t,
                    "speedup_vs_eigsh": es_t / ml_xgb_t,
                    "speedup_vs_tracemin": tm_t / ml_xgb_t,
                }
            )

    raw_df = pd.DataFrame(raw_rows)
    agg_cols = [
        "actual_n",
        "n_edges",
        "feature_time_sec",
        "xgb_predict_time_sec",
        "ml_xgb_total_sec",
        "ml_mlp_total_sec",
        "eigvalsh_sec",
        "eigsh_sec",
        "tracemin_lu_sec",
        "speedup_vs_eigvalsh",
        "speedup_vs_eigsh",
        "speedup_vs_tracemin",
    ]
    summary_df = raw_df.groupby("target_n", as_index=False)[agg_cols].mean()

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(results_dir / "step5_speedup_raw.csv", index=False)
    summary_df.to_csv(results_dir / "step5_speedup_summary.csv", index=False)
    plot_speedup(summary_df, figures_dir / "step5_speedup_benchmark.png")
    return raw_df, summary_df


def plot_speedup(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot log-scale runtime curves and speedup factor vs graph size."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    n_vals = summary_df["target_n"].to_numpy()

    ax = axes[0]
    ax.plot(n_vals, summary_df["eigvalsh_sec"], "o-", linewidth=2, color="#c53030", label="Dense `eigvalsh` ($O(n^3)$)")
    ax.plot(n_vals, summary_df["eigsh_sec"], "s-", linewidth=2, color="#dd6b20", label="Sparse Shift-Invert `eigsh`")
    ax.plot(n_vals, summary_df["tracemin_lu_sec"], "^-", linewidth=2, color="#805ad5", label="NetworkX `tracemin_lu`")
    ax.plot(n_vals, summary_df["ml_xgb_total_sec"], "D-", linewidth=2.3, color="#2b6cb0", label="Ours: Features + XGBoost Predict")
    ax.plot(n_vals, summary_df["xgb_predict_time_sec"], "x--", linewidth=1.5, color="#2f855a", label="XGBoost Predict Only (post-features)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n_vals)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Number of Nodes $n$ (log scale)", fontsize=10.5)
    ax.set_ylabel("Wall-Clock Runtime in Seconds (log scale)", fontsize=10.5)
    ax.set_title("Runtime Scaling: Spectral Solvers vs. Spectral-Free ML Pipeline", fontsize=11)
    ax.legend(frameon=True, fontsize=8.8)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    ax2.plot(n_vals, summary_df["speedup_vs_eigvalsh"], "o-", linewidth=2, color="#c53030", label="Speedup vs. `eigvalsh`")
    ax2.plot(n_vals, summary_df["speedup_vs_eigsh"], "s-", linewidth=2, color="#dd6b20", label="Speedup vs. `eigsh`")
    ax2.plot(n_vals, summary_df["speedup_vs_tracemin"], "^-", linewidth=2, color="#805ad5", label="Speedup vs. `tracemin_lu`")
    ax2.axhline(1.0, color="#111111", linestyle="--", linewidth=1.2, label="Break-even ($1.0\\times$)")
    ax2.set_xscale("log")
    ax2.set_xticks(n_vals)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Number of Nodes $n$ (log scale)", fontsize=10.5)
    ax2.set_ylabel("Speedup Factor ($t_{\\mathrm{spectral}} / t_{\\mathrm{ML}}$)", fontsize=10.5)
    ax2.set_title("End-to-End Speedup Ratio (Features + Prediction)", fontsize=11)
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 5 runtime speedup benchmark.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 300, 600, 1000, 2000, 3000])
    parser.add_argument("--bundle-path", type=Path, default=Path("models/tabular_models_bundle.pkl"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, summary_df = run_speedup_benchmark(
        sizes=tuple(args.sizes),
        bundle_path=args.bundle_path,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        seed=args.seed,
    )
    print("=== Runtime Speedup Benchmark (Mean across BA, WS, ER) ===")
    cols = [
        "target_n",
        "n_edges",
        "feature_time_sec",
        "xgb_predict_time_sec",
        "ml_xgb_total_sec",
        "eigvalsh_sec",
        "eigsh_sec",
        "tracemin_lu_sec",
        "speedup_vs_eigvalsh",
        "speedup_vs_eigsh",
        "speedup_vs_tracemin",
    ]
    print(summary_df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
