"""Generate side-by-side comparison tables and plot for Approach 2 (GIN+VN) vs Approach 1."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_comparisons(
    *,
    results_dir: Path = Path("results"),
    figures_dir: Path = Path("figures"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    gnn_df = pd.read_csv(results_dir / "step7_gnn_metrics.csv")
    gnn_fam_df = pd.read_csv(results_dir / "step7_gnn_per_family.csv")
    tab_df = pd.read_csv(results_dir / "step4_clipping_and_test_summary.csv")
    tab_fam_df = pd.read_csv(results_dir / "step5_per_family_metrics.csv")

    overall_rows = []
    for sp in ("val", "test", "test_large"):
        g_row = gnn_df[gnn_df["split"] == sp].iloc[0]
        overall_rows.append(
            {
                "split": sp,
                "model": str(g_row["model"]),
                "mae": float(g_row["mae"]),
                "rmse": float(g_row["rmse"]),
                "r2": float(g_row["r2"]),
                "mape_pct": float(g_row["mape_pct"]),
                "mdape_pct": float(g_row["mdape_pct"]),
                "spearman": float(g_row["spearman"]),
                "log_rmse": float(g_row["log_rmse"]),
                "inference_ms_per_graph": float(g_row["inference_ms_per_graph"]),
            }
        )
        for m_name in ("XGBoost", "RandomForest", "MLP"):
            t_sub = tab_df[(tab_df["split"] == sp) & (tab_df["model"] == m_name)]
            if t_sub.empty:
                continue
            t_row = t_sub.iloc[0]
            overall_rows.append(
                {
                    "split": sp,
                    "model": f"{m_name} ({t_row['selected_target']})",
                    "mae": float(t_row["mae_clipped"]),
                    "rmse": float(t_row["rmse_clipped"]),
                    "r2": float(t_row["r2_clipped"]),
                    "mape_pct": float(t_row["mape_clipped_pct"]),
                    "mdape_pct": float(t_row["mdape_clipped_pct"]),
                    "spearman": float(t_row["spearman_clipped"]),
                    "log_rmse": float(t_row["log_rmse_clipped"]),
                    "inference_ms_per_graph": np.nan,
                }
            )

    overall_comp = pd.DataFrame(overall_rows)

    # Family-level comparison on test and test_large: GIN+VN vs XGBoost
    xgb_fam = tab_fam_df[tab_fam_df["model"] == "XGBoost"].copy()
    gnn_sub = gnn_fam_df[gnn_fam_df["split"].isin(["test", "test_large"])].copy()
    fam_comp = gnn_sub.merge(
        xgb_fam,
        on=["split", "family", "n_graphs"],
        suffixes=("_gnn", "_xgb"),
    )
    fam_comp["mape_diff_gnn_minus_xgb"] = (
        fam_comp["mape_pct_gnn"] - fam_comp["mape_pct_xgb"]
    )
    fam_comp = fam_comp.sort_values(["split", "mape_pct_xgb"]).reset_index(drop=True)

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    overall_comp.to_csv(results_dir / "step7_gnn_vs_xgboost.csv", index=False)
    fam_comp.to_csv(results_dir / "step7_gnn_vs_xgboost_by_family.csv", index=False)

    # Render 2-panel comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    ax = axes[0]
    splits = ["val", "test", "test_large"]
    plot_models = [
        ("GIN+VN (log_lambda2)", "#805ad5"),
        ("XGBoost (log_lambda2)", "#2b6cb0"),
        ("RandomForest (log_lambda2)", "#2f855a"),
        ("MLP (log_lambda2)", "#dd6b20"),
    ]
    x = np.arange(len(splits))
    w = 0.19
    for idx, (m_label, color) in enumerate(plot_models):
        vals = [
            overall_comp[(overall_comp["split"] == sp) & (overall_comp["model"] == m_label)]["mape_pct"].iloc[0]
            for sp in splits
        ]
        offset = (idx - 1.5) * w
        ax.bar(x + offset, vals, width=w, label=m_label, color=color, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel("MAPE % (lower is better)", fontsize=10.5)
    ax.set_title("Approach 2 (GNN) vs. Approach 1 (Tabular ML)", fontsize=11.5)
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    test_fam = fam_comp[fam_comp["split"] == "test"].sort_values("mape_pct_xgb").reset_index(drop=True)
    xf = np.arange(len(test_fam))
    wf = 0.36
    ax2.bar(xf - wf / 2, test_fam["mape_pct_xgb"], width=wf, label="XGBoost (log_lambda2)", color="#2b6cb0", alpha=0.9)
    ax2.bar(xf + wf / 2, test_fam["mape_pct_gnn"], width=wf, label="GIN+VN (log_lambda2)", color="#805ad5", alpha=0.9)
    ax2.set_xticks(xf)
    ax2.set_xticklabels(test_fam["family"], rotation=26, ha="right")
    ax2.set_ylabel("Test MAPE % (lower is better)", fontsize=10.5)
    ax2.set_title("Per-Family Test MAPE: XGBoost vs. GIN+VirtualNode", fontsize=11.5)
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(figures_dir / "step7_gnn_vs_xgboost.png", dpi=200)
    plt.close(fig)

    return overall_comp, fam_comp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Step 7 GNN vs Approach 1 tabular models.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overall_comp, fam_comp = build_comparisons(
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
    )
    print("=== Approach 2 (GIN+VN) vs Approach 1 Overall ===")
    print(overall_comp.round(4).to_string(index=False))
    print("\n=== Per-Family Comparison on Test Split (GIN+VN vs XGBoost) ===")
    cols = [
        "family",
        "mape_pct_xgb",
        "mape_pct_gnn",
        "mape_diff_gnn_minus_xgb",
        "spearman_xgb",
        "spearman_gnn",
        "log_rmse_xgb",
        "log_rmse_gnn",
    ]
    print(fam_comp[fam_comp["split"] == "test"][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
