"""Step 6: SHAP Interpretability, Bottleneck Feature Ablation, and Error Analysis."""

from __future__ import annotations

import argparse
import ast
import pickle
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from src.families import FAMILY_NAMES
from src.features import FEATURE_COLUMNS
from src.metrics import compute_regression_metrics
from src.models import evaluate_predictions_with_clipping, fit_tabular_model, predict_lambda2
from src.spectral import DEFAULT_SEED

FEATURE_GROUPS: dict[str, str] = {
    "n_nodes": "Basic & Degree",
    "n_edges": "Basic & Degree",
    "density": "Basic & Degree",
    "deg_min": "Basic & Degree",
    "deg_max": "Basic & Degree",
    "deg_mean": "Basic & Degree",
    "deg_std": "Basic & Degree",
    "deg_q25": "Basic & Degree",
    "deg_median": "Basic & Degree",
    "deg_q75": "Basic & Degree",
    "deg_skew": "Basic & Degree",
    "deg_min_max_ratio": "Basic & Degree",
    "clustering_mean": "Local & Resilience",
    "clustering_std": "Local & Resilience",
    "transitivity": "Local & Resilience",
    "assortativity": "Local & Resilience",
    "kcore_min": "Local & Resilience",
    "kcore_max": "Local & Resilience",
    "kcore_mean": "Local & Resilience",
    "kcore_std": "Local & Resilience",
    "n_bridges": "Local & Resilience",
    "bridge_ratio": "Local & Resilience",
    "n_articulation_points": "Local & Resilience",
    "articulation_ratio": "Local & Resilience",
    "approx_diameter": "BFS Distance",
    "approx_radius": "BFS Distance",
    "approx_avg_shortest_path": "BFS Distance",
    "approx_edge_betweenness_mean": "Approx Betweenness",
    "approx_edge_betweenness_max": "Approx Betweenness",
    "approx_edge_betweenness_std": "Approx Betweenness",
    "louvain_modularity": "Louvain Community",
    "louvain_n_communities": "Louvain Community",
    "louvain_min_conductance": "Louvain Community",
    "louvain_mean_conductance": "Louvain Community",
    "louvain_max_community_frac": "Louvain Community",
    "bound_fiedler_upper": "Classical Bounds",
    "bound_mohar_lower_approx": "Classical Bounds",
    "bound_mohar_lower_safe": "Classical Bounds",
    "bound_avg_eigenvalue_upper": "Classical Bounds",
}

GROUP_COLORS: dict[str, str] = {
    "Basic & Degree": "#2b6cb0",
    "Local & Resilience": "#2f855a",
    "BFS Distance": "#d69e2e",
    "Approx Betweenness": "#dd6b20",
    "Louvain Community": "#805ad5",
    "Classical Bounds": "#c53030",
}


def run_shap_analysis(
    xgb_estimator: Any,
    test_df: pd.DataFrame,
    results_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    """Compute TreeSHAP explanations on ``test_df`` and render summary figures."""
    X_test = test_df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    explainer = shap.TreeExplainer(xgb_estimator)
    shap_values = np.asarray(explainer.shap_values(X_test), dtype=float)

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    rows: list[dict[str, Any]] = []
    for idx, feat in enumerate(FEATURE_COLUMNS):
        vals = X_test[:, idx]
        sv = shap_values[:, idx]
        if float(np.std(vals)) > 1e-12 and float(np.std(sv)) > 1e-12:
            direction_corr = float(spearmanr(vals, sv).statistic)
            if np.isnan(direction_corr):
                direction_corr = 0.0
        else:
            direction_corr = 0.0
        rows.append(
            {
                "feature": feat,
                "group": FEATURE_GROUPS[feat],
                "mean_abs_shap": float(mean_abs[idx]),
                "shap_share_pct": 0.0,
                "spearman_feat_vs_shap": direction_corr,
            }
        )

    shap_df = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    total_shap = float(shap_df["mean_abs_shap"].sum())
    shap_df["shap_share_pct"] = shap_df["mean_abs_shap"] / total_shap * 100.0
    shap_df.to_csv(results_dir / "step6_shap_importance.csv", index=False)

    # 1) Custom grouped bar plot of top 15 features + group share inset
    top15 = shap_df.head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    ax = axes[0]
    colors = [GROUP_COLORS[g] for g in top15["group"]]
    ax.barh(top15["feature"], top15["mean_abs_shap"], color=colors, alpha=0.9)
    ax.set_xlabel("Mean |SHAP value| (Impact on $\\log(\\lambda_2)$)", fontsize=10.5)
    ax.set_title("Top 15 Most Important Features (XGBoost TreeSHAP)", fontsize=11.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color, alpha=0.9, label=grp)
        for grp, color in GROUP_COLORS.items()
    ]
    ax.legend(handles=handles, title="Feature Group", fontsize=8.5, title_fontsize=9, loc="lower right")

    ax2 = axes[1]
    grp_df = (
        shap_df.groupby("group", as_index=False)["shap_share_pct"]
        .sum()
        .sort_values("shap_share_pct", ascending=True)
    )
    ax2.barh(
        grp_df["group"],
        grp_df["shap_share_pct"],
        color=[GROUP_COLORS[g] for g in grp_df["group"]],
        alpha=0.9,
    )
    for y_i, pct in enumerate(grp_df["shap_share_pct"]):
        ax2.text(pct + 0.6, y_i, f"{pct:.1f}%", va="center", fontsize=9.5)
    ax2.set_xlim(0, max(grp_df["shap_share_pct"]) * 1.18)
    ax2.set_xlabel("Share of Total |SHAP| Attribution (%)", fontsize=10.5)
    ax2.set_title("Attribution Share by Graph-Theory Feature Group", fontsize=11.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(figures_dir / "step6_shap_importance.png", dpi=200)
    plt.close(fig)

    # 2) Standard SHAP beeswarm plot
    plt.figure(figsize=(10.5, 6.4))
    shap.summary_plot(
        shap_values,
        features=X_test,
        feature_names=list(FEATURE_COLUMNS),
        max_display=15,
        show=False,
    )
    plt.title("SHAP Beeswarm Summary (XGBoost log_lambda2 on Test Split)", fontsize=12)
    plt.tight_layout()
    plt.savefig(figures_dir / "step6_shap_beeswarm.png", dpi=200)
    plt.close()

    return shap_df


def run_ablation_study(
    df: pd.DataFrame,
    tuning_df: pd.DataFrame,
    results_dir: Path,
    figures_dir: Path,
    *,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure degradation over multiple seeds when removing bottleneck/other feature groups."""
    xgb_row = tuning_df[
        (tuning_df["model"] == "XGBoost") & (tuning_df["target_mode"] == "log_lambda2")
    ].iloc[0]
    xgb_params = ast.literal_eval(str(xgb_row["params"]))
    xgb_params.pop("best_iteration", None)

    louvain_cols = {f for f in FEATURE_COLUMNS if f.startswith("louvain_")}
    eb_cols = {f for f in FEATURE_COLUMNS if f.startswith("approx_edge_betweenness_")}
    dist_cols = {f for f in FEATURE_COLUMNS if f.startswith("approx_") and f not in eb_cols}
    bound_cols = {f for f in FEATURE_COLUMNS if f.startswith("bound_")}
    basic_cols = [f for f, g in FEATURE_GROUPS.items() if g == "Basic & Degree"]

    ablation_specs: list[tuple[str, list[str]]] = [
        ("Full (All 39 features)", list(FEATURE_COLUMNS)),
        ("No Bottleneck (Drop Louvain + EdgeBetw)", [f for f in FEATURE_COLUMNS if f not in (louvain_cols | eb_cols)]),
        ("No Louvain Only", [f for f in FEATURE_COLUMNS if f not in louvain_cols]),
        ("No Edge Betweenness Only", [f for f in FEATURE_COLUMNS if f not in eb_cols]),
        ("No BFS Dist & No Bound Inputs", [f for f in FEATURE_COLUMNS if f not in (dist_cols | bound_cols)]),
        ("Basic & Degree Stats Only (12)", basic_cols),
    ]

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    overall_run_rows: list[dict[str, Any]] = []
    family_run_rows: list[dict[str, Any]] = []

    for variant_name, cols in ablation_specs:
        for seed in seeds:
            est = fit_tabular_model(
                "XGBoost",
                xgb_params,
                train_df,
                target_mode="log_lambda2",
                feature_cols=cols,
                val_df=val_df,
                seed=seed,
            )
            _, m_clip, _, y_pred_clip = evaluate_predictions_with_clipping(
                est,
                test_df,
                target_mode="log_lambda2",
                feature_cols=cols,
            )
            overall_run_rows.append(
                {
                    "ablation": variant_name,
                    "n_features": len(cols),
                    "seed": seed,
                    **m_clip,
                }
            )

            test_with_pred = test_df.copy()
            test_with_pred["y_pred"] = y_pred_clip
            for fam in FAMILY_NAMES:
                sub = test_with_pred[test_with_pred["family"] == fam]
                m_fam = compute_regression_metrics(
                    sub["lambda2"].to_numpy(dtype=float),
                    sub["y_pred"].to_numpy(dtype=float),
                )
                family_run_rows.append(
                    {
                        "ablation": variant_name,
                        "n_features": len(cols),
                        "family": fam,
                        "seed": seed,
                        **m_fam,
                    }
                )
        print(f"[done] ablation {variant_name} ({len(seeds)} seeds)", flush=True)

    overall_runs_df = pd.DataFrame(overall_run_rows)
    family_runs_df = pd.DataFrame(family_run_rows)

    metric_cols = ["mae", "rmse", "r2", "mape_pct", "mdape_pct", "spearman", "log_rmse"]
    agg_spec = {c: ["mean", "std"] for c in metric_cols}

    overall_ms = overall_runs_df.groupby(["ablation", "n_features"], as_index=False, sort=False).agg(agg_spec)
    overall_ms.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in overall_ms.columns.to_flat_index()]

    family_ms = family_runs_df.groupby(["ablation", "n_features", "family"], as_index=False, sort=False).agg(agg_spec)
    family_ms.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in family_ms.columns.to_flat_index()]

    # Single-seed slice (seed == seeds[0]) for backward compatibility with step6_ablation_*.csv
    overall_single = overall_runs_df[overall_runs_df["seed"] == seeds[0]].drop(columns=["seed"]).reset_index(drop=True)
    family_single = family_runs_df[family_runs_df["seed"] == seeds[0]].drop(columns=["seed"]).reset_index(drop=True)

    overall_single.to_csv(results_dir / "step6_ablation_overall.csv", index=False)
    family_single.to_csv(results_dir / "step6_ablation_by_family.csv", index=False)
    overall_runs_df.to_csv(results_dir / "step6_ablation_multiseed_runs.csv", index=False)
    overall_ms.to_csv(results_dir / "step6_ablation_multiseed_summary.csv", index=False)
    family_runs_df.to_csv(results_dir / "step6_ablation_multiseed_by_family_runs.csv", index=False)
    family_ms.to_csv(results_dir / "step6_ablation_multiseed_by_family_summary.csv", index=False)

    # Plot 5-seed mean +/- std ablation impact on Overall, SBM, and Bottleneck MAPE
    fig, ax = plt.subplots(figsize=(12.2, 5.5))
    variants = [spec[0] for spec in ablation_specs]
    x = np.arange(len(variants))
    w = 0.25

    def _series(df_src: pd.DataFrame, fam: str | None) -> tuple[list[float], list[float]]:
        means, stds = [], []
        for v in variants:
            sub = df_src[df_src["ablation"] == v] if fam is None else df_src[(df_src["ablation"] == v) & (df_src["family"] == fam)]
            means.append(float(sub["mape_pct_mean"].iloc[0]))
            stds.append(float(sub["mape_pct_std"].iloc[0]) if len(seeds) > 1 else 0.0)
        return means, stds

    om, os_ = _series(overall_ms, None)
    sm, ss = _series(family_ms, "SBM")
    bm, bs = _series(family_ms, "Bottleneck")

    ax.bar(x - w, om, yerr=os_, capsize=2.5, width=w, label="Overall Test (All 9 Families)", color="#2b6cb0", alpha=0.9)
    ax.bar(x, sm, yerr=ss, capsize=2.5, width=w, label="SBM Family", color="#805ad5", alpha=0.9)
    ax.bar(x + w, bm, yerr=bs, capsize=2.5, width=w, label="Bottleneck Family", color="#c53030", alpha=0.9)

    for offset, means, stds in ((-w, om, os_), (0.0, sm, ss), (w, bm, bs)):
        for i, (val, sd) in enumerate(zip(means, stds)):
            ax.text(i + offset, val + sd + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=18, ha="right", fontsize=9.2)
    ax.set_ylabel("Test MAPE % (mean ± std, 5 seeds)", fontsize=10.5)
    ax.set_title("Ablation Study (5 Seeds): Impact of Dropping Feature Groups (XGBoost)", fontsize=11.5)
    ax.legend(frameon=True, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, max(om + sm + bm) * 1.18)

    fig.tight_layout()
    fig.savefig(figures_dir / "step6_ablation_impact.png", dpi=200)
    plt.close(fig)

    return overall_ms, family_ms


def run_error_analysis(
    df: pd.DataFrame,
    bundle: dict[str, Any],
    results_dir: Path,
    figures_dir: Path,
    *,
    top_k: int = 5,
) -> pd.DataFrame:
    """Plot log-log scatter by family, error vs n across splits, and inspect worst cases."""
    xgb_entry = bundle["models"]["XGBoost"]
    mlp_entry = bundle["models"]["MLP"]

    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    large_df = df[df["split"] == "test_large"].copy().reset_index(drop=True)

    for sub in (test_df, large_df):
        sub["pred_xgb"] = predict_lambda2(
            xgb_entry["estimator"],
            sub,
            target_mode=xgb_entry["target_mode"],
            feature_cols=FEATURE_COLUMNS,
            clip_bounds=True,
        )
        sub["pred_mlp"] = predict_lambda2(
            mlp_entry["estimator"],
            sub,
            target_mode=mlp_entry["target_mode"],
            feature_cols=FEATURE_COLUMNS,
            clip_bounds=True,
        )
        sub["rel_err_xgb_pct"] = (
            np.abs(sub["lambda2"] - sub["pred_xgb"]) / sub["lambda2"] * 100.0
        )
        sub["rel_err_mlp_pct"] = (
            np.abs(sub["lambda2"] - sub["pred_mlp"]) / sub["lambda2"] * 100.0
        )

    worst_df = (
        test_df.sort_values("rel_err_xgb_pct", ascending=False)
        .head(top_k)
        .copy()
        .reset_index(drop=True)
    )
    inspect_cols = [
        "graph_id",
        "family",
        "subfamily",
        "n_nodes",
        "n_edges",
        "deg_min",
        "deg_max",
        "n_bridges",
        "n_articulation_points",
        "approx_diameter",
        "louvain_n_communities",
        "louvain_min_conductance",
        "approx_edge_betweenness_max",
        "bound_mohar_lower_safe",
        "bound_fiedler_upper",
        "lambda2",
        "pred_xgb",
        "rel_err_xgb_pct",
        "pred_mlp",
        "rel_err_mlp_pct",
    ]
    worst_df[inspect_cols].to_csv(results_dir / "step6_worst_errors_test.csv", index=False)

    # Also save worst 5 on test_large for completeness
    worst_large = (
        large_df.sort_values("rel_err_xgb_pct", ascending=False)
        .head(top_k)
        .copy()
        .reset_index(drop=True)
    )
    worst_large[inspect_cols].to_csv(results_dir / "step6_worst_errors_test_large.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

    # Left: log-log predicted vs true colored by family on test
    ax = axes[0]
    cmap = plt.get_cmap("tab10")
    for idx, fam in enumerate(FAMILY_NAMES):
        sub = test_df[test_df["family"] == fam]
        ax.scatter(
            sub["lambda2"],
            sub["pred_xgb"],
            s=18,
            alpha=0.68,
            color=cmap(idx % 10),
            label=fam,
        )
    ax.scatter(
        worst_df["lambda2"],
        worst_df["pred_xgb"],
        s=75,
        facecolors="none",
        edgecolors="#111111",
        linewidths=1.3,
        label="Top-5 Relative Errors",
        zorder=5,
    )

    lims = [
        min(test_df["lambda2"].min(), test_df["pred_xgb"].min()) * 0.65,
        max(test_df["lambda2"].max(), test_df["pred_xgb"].max()) * 1.45,
    ]
    ax.plot(lims, lims, "k--", linewidth=1.3, label="Exact ($y=x$)")
    ax.plot(lims, [v * 1.5 for v in lims], ":", color="#666666", linewidth=1.0, label="$\\pm 50\\%$ / $1.5\\times$ band")
    ax.plot(lims, [v / 1.5 for v in lims], ":", color="#666666", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("True $\\lambda_2$ (log scale)", fontsize=10.5)
    ax.set_ylabel("Predicted $\\lambda_2$ (XGBoost, log scale)", fontsize=10.5)
    ax.set_title("Log-Log Predicted vs. True $\\lambda_2$ by Family (Test Split)", fontsize=11.5)
    ax.legend(frameon=True, fontsize=8, ncol=2, loc="upper left")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)

    # Right: Relative error vs n_nodes across test and test_large (checking size memorization)
    ax2 = axes[1]
    ax2.scatter(
        test_df["n_nodes"],
        test_df["rel_err_xgb_pct"],
        s=14,
        alpha=0.45,
        color="#2b6cb0",
        label="test ($n \\in [20, 150]$)",
    )
    ax2.scatter(
        large_df["n_nodes"],
        large_df["rel_err_xgb_pct"],
        s=18,
        alpha=0.55,
        color="#dd6b20",
        label="test_large ($n \\in [200, 350]$)",
    )

    # Binned median curve across n_nodes
    combined = pd.concat([test_df, large_df], ignore_index=True)
    bins = [20, 45, 70, 95, 120, 151, 230, 270, 310, 351]
    combined["n_bin"] = pd.cut(combined["n_nodes"], bins=bins, right=False)
    med_curve = combined.groupby("n_bin", observed=True).agg(
        n_mid=("n_nodes", "median"),
        err_med=("rel_err_xgb_pct", "median"),
    )
    ax2.plot(
        med_curve["n_mid"],
        med_curve["err_med"],
        "k-o",
        linewidth=2.0,
        markersize=5,
        label="Median Rel. Error by $n$ Bin",
        zorder=5,
    )
    ax2.axvline(150.5, color="#c53030", linestyle="--", linewidth=1.2, label="Max Training $n=150$")
    ax2.set_yscale("log")
    ax2.set_xlabel("Number of Nodes $n$", fontsize=10.5)
    ax2.set_ylabel("Relative Error % (log scale)", fontsize=10.5)
    ax2.set_title("Relative Error vs. Graph Size $n$ (Test & Test Large)", fontsize=11.5)
    ax2.legend(frameon=True, fontsize=8.8)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(figures_dir / "step6_error_analysis_loglog.png", dpi=200)
    plt.close(fig)

    return worst_df[inspect_cols]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 6 interpretability, ablation, and error analysis.")
    parser.add_argument("--data-path", type=Path, default=Path("data/features.csv"))
    parser.add_argument("--bundle-path", type=Path, default=Path("models/tabular_models_bundle.pkl"))
    parser.add_argument("--tuning-path", type=Path, default=Path("results/step4_val_tuning_summary.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--ablation-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_path)
    tuning_df = pd.read_csv(args.tuning_path)
    with args.bundle_path.open("rb") as f:
        bundle = pickle.load(f)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    test_df = df[df["split"] == "test"].reset_index(drop=True)
    xgb_est = bundle["models"]["XGBoost"]["estimator"]

    shap_df = run_shap_analysis(xgb_est, test_df, args.results_dir, args.figures_dir)
    ablation_overall, ablation_fam = run_ablation_study(
        df, tuning_df, args.results_dir, args.figures_dir, seeds=tuple(args.ablation_seeds)
    )
    worst_df = run_error_analysis(df, bundle, args.results_dir, args.figures_dir, top_k=5)

    print("=== Top 15 Features by Mean |SHAP| (XGBoost log_lambda2) ===")
    print(shap_df.head(15).round(4).to_string(index=False))

    print("\n=== Attribution Share by Graph-Theory Group ===")
    print(
        shap_df.groupby("group", as_index=False)["shap_share_pct"]
        .sum()
        .sort_values("shap_share_pct", ascending=False)
        .round(2)
        .to_string(index=False)
    )

    print("\n=== Ablation Study Overall 5-Seed Summary (Test Split) ===")
    print(
        ablation_overall[
            [
                "ablation",
                "n_features",
                "mae_mean",
                "mae_std",
                "r2_mean",
                "r2_std",
                "mape_pct_mean",
                "mape_pct_std",
                "mdape_pct_mean",
                "mdape_pct_std",
                "log_rmse_mean",
                "log_rmse_std",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== Ablation Impact on SBM & Bottleneck 5-Seed (Test MAPE % & log_rmse) ===")
    focus_fam = ablation_fam[ablation_fam["family"].isin(["SBM", "Bottleneck"])]
    piv = focus_fam.pivot(index="ablation", columns="family", values=["mape_pct_mean", "mape_pct_std", "log_rmse_mean", "log_rmse_std"])
    print(piv.round(4).to_string())

    print("\n=== Top 5 Worst Relative Errors on Test Split (XGBoost log_lambda2) ===")
    print(
        worst_df[
            [
                "graph_id",
                "family",
                "subfamily",
                "n_nodes",
                "n_edges",
                "deg_min",
                "n_bridges",
                "louvain_min_conductance",
                "lambda2",
                "pred_xgb",
                "rel_err_xgb_pct",
                "pred_mlp",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
