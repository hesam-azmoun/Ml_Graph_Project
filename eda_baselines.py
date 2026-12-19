"""Step 3: Exploratory Data Analysis and Non-ML Classical Graph-Theory Baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bounds import (
    predict_bounds_geometric_midpoint,
    predict_fiedler_upper,
    predict_mohar_lower_approx,
    predict_mohar_lower_safe,
    predict_regular_alon_boppana,
)
from src.metrics import compute_regression_metrics


def evaluate_non_ml_baselines(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate classical graph-theory bounds on ``test`` and ``test_large``."""
    overall_rows: list[dict[str, object]] = []
    family_rows: list[dict[str, object]] = []

    baselines = [
        ("Fiedler Upper Bound: n/(n-1)*delta", predict_fiedler_upper),
        ("Mohar Lower Bound (approx diam): 4/(n*diam)", predict_mohar_lower_approx),
        ("Mohar Lower Bound (safe radius): 4/(2n*rad)", predict_mohar_lower_safe),
        ("Geometric Midpoint (Safe Mohar & Fiedler)", predict_bounds_geometric_midpoint),
    ]

    for split_name in ("test", "test_large"):
        sub = df[df["split"] == split_name].copy()
        y_true = sub["lambda2"].to_numpy(dtype=float)

        for name, fn in baselines:
            y_pred = fn(sub)
            metrics = compute_regression_metrics(y_true, y_pred)
            overall_rows.append(
                {
                    "split": split_name,
                    "subset": "all_families",
                    "n_graphs": len(sub),
                    "baseline": name,
                    **metrics,
                }
            )

        reg_sub = sub[sub["family"] == "Random_Regular"].copy()
        if not reg_sub.empty:
            y_reg = reg_sub["lambda2"].to_numpy(dtype=float)
            reg_baselines = [
                ("Alon-Boppana Regular Approx: d - 2*sqrt(d-1)", predict_regular_alon_boppana),
                ("Fiedler Upper Bound (Random_Regular)", predict_fiedler_upper),
                ("Mohar Lower Bound (Random_Regular)", predict_mohar_lower_approx),
            ]
            for name, fn in reg_baselines:
                y_pred_reg = fn(reg_sub)
                metrics_reg = compute_regression_metrics(y_reg, y_pred_reg)
                overall_rows.append(
                    {
                        "split": split_name,
                        "subset": "Random_Regular_only",
                        "n_graphs": len(reg_sub),
                        "baseline": name,
                        **metrics_reg,
                    }
                )

    test_df = df[df["split"] == "test"].copy()
    for family, grp in test_df.groupby("family"):
        y_fam = grp["lambda2"].to_numpy(dtype=float)
        fiedler = predict_fiedler_upper(grp)
        mohar_approx = predict_mohar_lower_approx(grp)
        mohar_safe = predict_mohar_lower_safe(grp)

        m_f = compute_regression_metrics(y_fam, fiedler)
        m_m = compute_regression_metrics(y_fam, mohar_approx)
        family_rows.append(
            {
                "family": family,
                "n_graphs": len(grp),
                "lambda2_median": float(np.median(y_fam)),
                "fiedler_mae": m_f["mae"],
                "fiedler_mape_pct": m_f["mape_pct"],
                "fiedler_mdape_pct": m_f["mdape_pct"],
                "fiedler_spearman": m_f["spearman"],
                "fiedler_median_tightness_ratio": float(np.median(fiedler / y_fam)),
                "fiedler_max_tightness_ratio": float(np.max(fiedler / y_fam)),
                "mohar_mae": m_m["mae"],
                "mohar_mape_pct": m_m["mape_pct"],
                "mohar_mdape_pct": m_m["mdape_pct"],
                "mohar_spearman": m_m["spearman"],
                "mohar_safe_median_looseness": float(np.median(y_fam / mohar_safe)),
                "mohar_safe_max_looseness": float(np.max(y_fam / mohar_safe)),
            }
        )

    overall_df = pd.DataFrame(overall_rows)
    family_df = pd.DataFrame(family_rows).sort_values("lambda2_median").reset_index(drop=True)
    return overall_df, family_df


def summarize_eda(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize lambda2 and structural descriptors per family on main dataset."""
    main_df = df[df["split"] != "test_large"]
    rows = []
    for family, grp in main_df.groupby("family"):
        y = grp["lambda2"].to_numpy(dtype=float)
        rows.append(
            {
                "family": family,
                "n_graphs": len(grp),
                "lambda2_min": float(np.min(y)),
                "lambda2_q25": float(np.percentile(y, 25)),
                "lambda2_median": float(np.median(y)),
                "lambda2_q75": float(np.percentile(y, 75)),
                "lambda2_max": float(np.max(y)),
                "lambda2_mean": float(np.mean(y)),
                "lambda2_std": float(np.std(y)),
                "deg_min_median": float(grp["deg_min"].median()),
                "approx_diam_median": float(grp["approx_diameter"].median()),
                "min_cond_median": float(grp["louvain_min_conductance"].median()),
                "bridge_ratio_median": float(grp["bridge_ratio"].median()),
            }
        )
    return pd.DataFrame(rows).sort_values("lambda2_median").reset_index(drop=True)


def plot_lambda2_distribution(df: pd.DataFrame, out_path: Path) -> None:
    """Plot log-scale distribution of lambda2 across all 9 graph families."""
    main_df = df[df["split"] != "test_large"].copy()
    order = (
        main_df.groupby("family")["lambda2"]
        .median()
        .sort_values()
        .index.tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.45, 1.0]})

    ax = axes[0]
    data_by_fam = [main_df[main_df["family"] == fam]["lambda2"].to_numpy() for fam in order]
    bp = ax.boxplot(
        data_by_fam,
        tick_labels=order,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.8},
    )
    cmap = plt.get_cmap("tab10")
    for idx, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(cmap(idx % 10))
        patch.set_alpha(0.65)

    rng = np.random.default_rng(42)
    for idx, vals in enumerate(data_by_fam, start=1):
        sample_idx = rng.choice(len(vals), size=min(120, len(vals)), replace=False)
        jitter = rng.normal(loc=idx, scale=0.09, size=len(sample_idx))
        ax.scatter(jitter, vals[sample_idx], s=7, alpha=0.28, color="#222222", zorder=3)

    ax.set_yscale("log")
    ax.set_ylabel("Algebraic Connectivity $\\lambda_2$ (log scale)", fontsize=11)
    ax.set_title("Distribution of $\\lambda_2$ Across 9 Families (Main Set, n=6,300)", fontsize=11.5)
    ax.tick_params(axis="x", rotation=28)
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    large_df = df[df["split"] == "test_large"]
    main_medians = [main_df[main_df["family"] == f]["lambda2"].median() for f in order]
    large_medians = [large_df[large_df["family"] == f]["lambda2"].median() for f in order]
    y_pos = np.arange(len(order))
    height = 0.36
    ax2.barh(y_pos - height / 2, main_medians, height=height, label="Main ($n \\in [20, 150]$)", color="#2b6cb0", alpha=0.85)
    ax2.barh(y_pos + height / 2, large_medians, height=height, label="test_large ($n \\in [200, 350]$)", color="#dd6b20", alpha=0.85)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(order)
    ax2.set_xlabel("Median $\\lambda_2$ (log scale)", fontsize=11)
    ax2.set_title("Scale Shift: Main vs. test_large Medians", fontsize=11.5)
    ax2.legend(frameon=True, fontsize=9.5)
    ax2.grid(axis="x", which="both", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_classical_bounds_analysis(
    df: pd.DataFrame,
    family_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Visualize looseness of Fiedler upper and Mohar lower bounds on test split."""
    test_df = df[df["split"] == "test"].copy()
    y_true = test_df["lambda2"].to_numpy(dtype=float)
    fiedler = predict_fiedler_upper(test_df)
    mohar = predict_mohar_lower_approx(test_df)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    ax.scatter(y_true, fiedler, s=14, alpha=0.42, label="Fiedler Upper: $\\frac{n}{n-1}\\delta$", color="#c53030")
    ax.scatter(y_true, mohar, s=14, alpha=0.42, label="Mohar Lower: $\\frac{4}{n \\cdot \\widehat{\\mathrm{diam}}}$", color="#2b6cb0")

    bottleneck = test_df["family"] == "Bottleneck"
    ax.scatter(
        y_true[bottleneck],
        fiedler[bottleneck],
        s=24,
        facecolors="none",
        edgecolors="#111111",
        linewidths=0.8,
        label="Bottleneck (Fiedler gap)",
    )

    lims = [min(y_true.min(), mohar.min()) * 0.7, max(y_true.max(), fiedler.max()) * 1.4]
    ax.plot(lims, lims, "k--", linewidth=1.3, label="Exact Prediction ($y = x$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("True $\\lambda_2$ (log scale)", fontsize=11)
    ax.set_ylabel("Classical Bound Estimate (log scale)", fontsize=11)
    ax.set_title("Classical Bounds vs. True $\\lambda_2$ on Test Split (n=945)", fontsize=11.5)
    ax.legend(frameon=True, fontsize=9)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)

    ax2 = axes[1]
    x = np.arange(len(family_df))
    w = 0.38
    ax2.bar(x - w / 2, family_df["fiedler_mape_pct"], width=w, label="Fiedler Upper MAPE (%)", color="#c53030", alpha=0.85)
    ax2.bar(x + w / 2, family_df["mohar_mape_pct"], width=w, label="Mohar Lower MAPE (%)", color="#2b6cb0", alpha=0.85)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(family_df["family"], rotation=28)
    ax2.set_ylabel("MAPE % (log scale)", fontsize=11)
    ax2.set_title("Relative Error (MAPE %) of Classical Bounds by Family", fontsize=11.5)
    ax2.legend(frameon=True, fontsize=9.5)
    ax2.grid(axis="y", which="both", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 3 EDA and non-ML baselines.")
    parser.add_argument("--data-path", type=Path, default=Path("data/features.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_path)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    eda_df = summarize_eda(df)
    overall_df, family_df = evaluate_non_ml_baselines(df)

    eda_df.to_csv(args.results_dir / "step3_eda_family_summary.csv", index=False)
    overall_df.to_csv(args.results_dir / "step3_nonml_baselines_overall.csv", index=False)
    family_df.to_csv(args.results_dir / "step3_nonml_baselines_by_family.csv", index=False)

    plot_lambda2_distribution(df, args.figures_dir / "step3_lambda2_distribution.png")
    plot_classical_bounds_analysis(
        df,
        family_df,
        args.figures_dir / "step3_classical_bounds_looseness.png",
    )

    print("=== EDA Summary (Main Set, n=6,300) ===")
    print(eda_df[["family", "lambda2_min", "lambda2_median", "lambda2_max", "deg_min_median", "approx_diam_median", "min_cond_median"]].to_string(index=False))

    print("\n=== Non-ML Classical Baselines (Test & Test Large) ===")
    cols = ["split", "subset", "baseline", "mae", "rmse", "r2", "mape_pct", "mdape_pct", "spearman"]
    print(overall_df[cols].round(4).to_string(index=False))

    print("\n=== Classical Bounds Error by Family (Test Split) ===")
    fcols = [
        "family",
        "lambda2_median",
        "fiedler_mape_pct",
        "fiedler_median_tightness_ratio",
        "mohar_mape_pct",
        "mohar_safe_median_looseness",
    ]
    print(family_df[fcols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
