"""Step 5a: Multi-seed, per-family, Leave-One-Family-Out, and real-world graph evaluation."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.bounds import predict_fiedler_upper, predict_mohar_lower_approx
from src.families import FAMILY_NAMES
from src.features import FEATURE_COLUMNS, extract_tabular_features_timed
from src.metrics import compute_regression_metrics
from src.models import (
    ModelName,
    TargetMode,
    evaluate_predictions_with_clipping,
    fit_tabular_model,
    predict_lambda2,
)
from src.spectral import DEFAULT_SEED, compute_lambda2_timed, prepare_simple_connected_graph
from train_tabular import _select_best_config_for_pair

REAL_GML_FILES: tuple[tuple[str, str, str], ...] = (
    ("Football", "football.gml", "label"),
    ("Dolphins", "dolphins.gml", "label"),
    ("Political_Books", "polbooks.gml", "label"),
    ("Adjnoun", "adjnoun.gml", "label"),
    ("C_elegans_Neural", "celegansneural.gml", "id"),
    ("NetScience_LCC", "netscience.gml", "label"),
)


def _load_real_world_graphs(real_dir: Path) -> list[tuple[str, str, nx.Graph]]:
    """Load 10 connected real-world networks (NetworkX built-ins + local GMLs)."""
    graphs: list[tuple[str, str, nx.Graph]] = [
        ("Florentine_Families", "social", nx.florentine_families_graph()),
        ("Davis_Southern_Women", "bipartite_social", nx.davis_southern_women_graph()),
        ("Karate_Club", "social", nx.karate_club_graph()),
        ("Les_Miserables", "cooccurrence", nx.les_miserables_graph()),
    ]
    for name, filename, label_attr in REAL_GML_FILES:
        path = real_dir / filename
        if not path.exists():
            continue
        raw = nx.read_gml(path, label=label_attr)
        domain = {
            "Football": "sports_league",
            "Dolphins": "animal_social",
            "Political_Books": "copurchasing",
            "Adjnoun": "linguistic",
            "C_elegans_Neural": "biological",
            "NetScience_LCC": "collaboration",
        }[name]
        graphs.append((name, domain, raw))

    prepared: list[tuple[str, str, nx.Graph]] = []
    for name, domain, raw in graphs:
        prepared.append((name, domain, prepare_simple_connected_graph(raw, relabel=True)))
    return prepared


def run_multiseed_evaluation(
    df: pd.DataFrame,
    tuning_df: pd.DataFrame,
    seeds: tuple[int, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate tuned models across multiple seeds on ``test`` and ``test_large``."""
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    large_df = df[df["split"] == "test_large"].reset_index(drop=True)

    configs_to_eval: list[tuple[ModelName, TargetMode]] = [
        ("Ridge", "log_lambda2"),
        ("RandomForest", "log_lambda2"),
        ("RandomForest", "ratio_delta"),
        ("XGBoost", "log_lambda2"),
        ("XGBoost", "ratio_delta"),
        ("MLP", "log_lambda2"),
    ]

    # Parse val-tuned params cleanly
    import ast

    param_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _, row in tuning_df.iterrows():
        params = ast.literal_eval(str(row["params"]))
        params.pop("best_iteration", None)
        param_lookup[(str(row["model"]), str(row["target_mode"]))] = params

    raw_rows: list[dict[str, Any]] = []
    for model_name, target_mode in configs_to_eval:
        params = param_lookup[(model_name, target_mode)]
        for seed in seeds:
            est = fit_tabular_model(
                model_name,
                params,
                train_df,
                target_mode=target_mode,
                feature_cols=FEATURE_COLUMNS,
                val_df=val_df if model_name == "XGBoost" else None,
                seed=seed,
            )
            for sp_name, sp_df in (("test", test_df), ("test_large", large_df)):
                _, m_clip, _, _ = evaluate_predictions_with_clipping(
                    est, sp_df, target_mode=target_mode, feature_cols=FEATURE_COLUMNS
                )
                raw_rows.append(
                    {
                        "split": sp_name,
                        "model": model_name,
                        "target_mode": target_mode,
                        "seed": seed,
                        **m_clip,
                    }
                )

    raw_df = pd.DataFrame(raw_rows)
    metric_cols = ["mae", "rmse", "r2", "mape_pct", "mdape_pct", "spearman", "log_rmse"]
    agg_spec = {col: ["mean", "std"] for col in metric_cols}
    summary = raw_df.groupby(["split", "model", "target_mode"], as_index=False).agg(agg_spec)
    summary.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in summary.columns.to_flat_index()
    ]
    return raw_df, summary


def run_per_family_evaluation(
    df: pd.DataFrame,
    bundle: dict[str, Any],
) -> pd.DataFrame:
    """Compute per-family metrics on ``test`` and ``test_large`` using saved models."""
    rows: list[dict[str, Any]] = []
    models_map = bundle["models"]
    eval_models: list[ModelName] = ["Ridge", "RandomForest", "XGBoost", "MLP"]

    for sp_name in ("test", "test_large"):
        sp_df = df[df["split"] == sp_name]
        for fam in FAMILY_NAMES:
            fam_df = sp_df[sp_df["family"] == fam].reset_index(drop=True)
            y_true = fam_df["lambda2"].to_numpy(dtype=float)
            for m_name in eval_models:
                entry = models_map[m_name]
                y_pred = predict_lambda2(
                    entry["estimator"],
                    fam_df,
                    target_mode=entry["target_mode"],
                    feature_cols=FEATURE_COLUMNS,
                    clip_bounds=True,
                )
                metrics = compute_regression_metrics(y_true, y_pred)
                rows.append(
                    {
                        "split": sp_name,
                        "family": fam,
                        "n_graphs": len(fam_df),
                        "model": m_name,
                        "target_mode": entry["target_mode"],
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def run_lofo_evaluation(
    df: pd.DataFrame,
    *,
    seed: int = DEFAULT_SEED,
    families: tuple[str, ...] = FAMILY_NAMES,
    lofo_models: tuple[ModelName, ...] = ("Ridge", "RandomForest", "XGBoost", "MLP"),
) -> pd.DataFrame:
    """Leak-free Leave-One-Family-Out evaluation.

    For every ``(held_out, model)`` pair, hyperparameters are tuned exclusively on the
    ``train`` and ``val`` splits of the remaining families using the exact same search
    space and selection criterion as ``train_tabular.py`` (``_select_best_config_for_pair``).
    The held-out family never appears in ``train``, ``val``, or hyperparameter tuning,
    and is used solely for final evaluation on its ``test`` split.
    """
    rows: list[dict[str, Any]] = []

    for held_out in families:
        train_sub = df[(df["split"] == "train") & (df["family"] != held_out)].reset_index(drop=True)
        val_sub = df[(df["split"] == "val") & (df["family"] != held_out)].reset_index(drop=True)
        test_sub = df[(df["split"] == "test") & (df["family"] == held_out)].reset_index(drop=True)

        if held_out in set(train_sub["family"]) or held_out in set(val_sub["family"]):
            raise RuntimeError(f"LOFO leakage detected: {held_out!r} appeared in train/val.")
        if set(test_sub["family"]) != {held_out}:
            raise RuntimeError(f"LOFO test split must contain only {held_out!r}.")

        y_true = test_sub["lambda2"].to_numpy(dtype=float)

        for m_name in lofo_models:
            target_mode: TargetMode = "log_lambda2"
            best_rec = _select_best_config_for_pair(
                m_name,
                target_mode,
                train_sub,
                val_sub,
                seed=seed,
            )
            est = best_rec["estimator"]
            y_pred = predict_lambda2(
                est,
                test_sub,
                target_mode=target_mode,
                feature_cols=FEATURE_COLUMNS,
                clip_bounds=True,
            )
            metrics = compute_regression_metrics(y_true, y_pred)
            rows.append(
                {
                    "held_out_family": held_out,
                    "n_graphs": len(test_sub),
                    "model": m_name,
                    "target_mode": target_mode,
                    **metrics,
                    "tuned_without_heldout": True,
                    "best_params": str(best_rec["params"]),
                }
            )
            print(
                f"[LOFO done] held_out={held_out:14s} model={m_name:12s} "
                f"mape={metrics['mape_pct']:.2f}% r2={metrics['r2']:.4f} "
                f"log_rmse={metrics['log_rmse']:.4f}",
                flush=True,
            )
    return pd.DataFrame(rows)


def run_real_world_evaluation(
    bundle: dict[str, Any],
    real_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate trained models and classical bounds on real connected networks."""
    graphs = _load_real_world_graphs(real_dir)
    feat_rows: list[dict[str, Any]] = []
    for name, domain, g in graphs:
        lambda2, spec_t = compute_lambda2_timed(g, assume_connected=True, seed=seed)
        feats, feat_t = extract_tabular_features_timed(g, seed=seed)
        row: dict[str, Any] = {
            "name": name,
            "domain": domain,
            "lambda2": lambda2,
            "spectral_time_sec": spec_t,
            "feature_time_sec": feat_t,
            **feats,
        }
        feat_rows.append(row)

    real_df = pd.DataFrame(feat_rows)
    y_true = real_df["lambda2"].to_numpy(dtype=float)

    pred_table = real_df[
        ["name", "domain", "n_nodes", "n_edges", "deg_min", "louvain_min_conductance", "lambda2"]
    ].copy()
    pred_table["fiedler_upper"] = predict_fiedler_upper(real_df)
    pred_table["mohar_lower"] = predict_mohar_lower_approx(real_df)

    summary_rows: list[dict[str, Any]] = []
    for base_name, pred_arr in (
        ("Fiedler_Upper", pred_table["fiedler_upper"].to_numpy()),
        ("Mohar_Lower", pred_table["mohar_lower"].to_numpy()),
    ):
        summary_rows.append(
            {
                "predictor": base_name,
                "n_graphs": len(real_df),
                **compute_regression_metrics(y_true, pred_arr),
            }
        )

    models_map = bundle["models"]
    for m_name in ("Ridge", "RandomForest", "XGBoost", "MLP"):
        entry = models_map[m_name]
        yp = predict_lambda2(
            entry["estimator"],
            real_df,
            target_mode=entry["target_mode"],
            feature_cols=FEATURE_COLUMNS,
            clip_bounds=True,
        )
        col = f"pred_{m_name}"
        pred_table[col] = yp
        pred_table[f"rel_err_{m_name}_pct"] = np.abs(y_true - yp) / y_true * 100.0
        summary_rows.append(
            {
                "predictor": f"{m_name} ({entry['target_mode']})",
                "n_graphs": len(real_df),
                **compute_regression_metrics(y_true, yp),
            }
        )

    return pred_table, pd.DataFrame(summary_rows)


def plot_step5_generalization(
    per_family_df: pd.DataFrame,
    lofo_df: pd.DataFrame,
    real_pred_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot in-distribution vs LOFO vs test_large MAPE and real-world scatter."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

    ax = axes[0]
    xgb_test = per_family_df[
        (per_family_df["split"] == "test") & (per_family_df["model"] == "XGBoost")
    ].set_index("family")
    xgb_large = per_family_df[
        (per_family_df["split"] == "test_large") & (per_family_df["model"] == "XGBoost")
    ].set_index("family")
    xgb_lofo = lofo_df[lofo_df["model"] == "XGBoost"].set_index("held_out_family")

    order = xgb_test["mape_pct"].sort_values().index.tolist()
    x = np.arange(len(order))
    w = 0.27
    ax.bar(x - w, [xgb_test.loc[f, "mape_pct"] for f in order], width=w, label="Standard Test ($n \\leq 150$)", color="#2b6cb0", alpha=0.9)
    ax.bar(x, [xgb_large.loc[f, "mape_pct"] for f in order], width=w, label="test_large ($n \\in [200, 350]$)", color="#dd6b20", alpha=0.9)
    ax.bar(x + w, [xgb_lofo.loc[f, "mape_pct"] for f in order], width=w, label="LOFO (Unseen Family)", color="#805ad5", alpha=0.9)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=28)
    ax.set_ylabel("XGBoost MAPE % (log scale)", fontsize=10.5)
    ax.set_title("XGBoost Generalization Across Families: Test vs. Size vs. LOFO", fontsize=11)
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    yt = real_pred_df["lambda2"].to_numpy(dtype=float)
    y_xgb = real_pred_df["pred_XGBoost"].to_numpy(dtype=float)
    y_mlp = real_pred_df["pred_MLP"].to_numpy(dtype=float)
    ax2.scatter(yt, y_xgb, s=65, color="#2b6cb0", marker="o", label="XGBoost (log_lambda2)", zorder=4)
    ax2.scatter(yt, y_mlp, s=65, color="#2f855a", marker="^", alpha=0.85, label="MLP (log_lambda2)", zorder=4)

    offsets = {
        "NetScience_LCC": (6, 4),
        "Dolphins": (6, -10),
        "Les_Miserables": (-45, 8),
        "Political_Books": (-85, 7),
        "Florentine_Families": (6, -11),
        "Karate_Club": (-22, 10),
        "Adjnoun": (6, -3),
        "C_elegans_Neural": (6, -12),
        "Davis_Southern_Women": (-118, 6),
        "Football": (-65, -14),
    }
    for _, r in real_pred_df.iterrows():
        dx, dy = offsets.get(str(r["name"]), (5, 4))
        ax2.annotate(
            f"{r['name']} (n={int(r['n_nodes'])})",
            (r["lambda2"], r["pred_XGBoost"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            alpha=0.92,
        )

    lims = [min(yt.min(), y_xgb.min(), y_mlp.min()) * 0.6, max(yt.max(), y_xgb.max(), y_mlp.max()) * 1.6]
    ax2.plot(lims, lims, "k--", linewidth=1.2, label="Exact ($y=x$)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("True $\\lambda_2$ (log scale)", fontsize=10.5)
    ax2.set_ylabel("Predicted $\\lambda_2$ (log scale)", fontsize=10.5)
    ax2.set_title("Generalization to 10 Real-World Connected Networks", fontsize=11)
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 5 multi-dimensional evaluation.")
    parser.add_argument("--data-path", type=Path, default=Path("data/features.csv"))
    parser.add_argument("--bundle-path", type=Path, default=Path("models/tabular_models_bundle.pkl"))
    parser.add_argument("--tuning-path", type=Path, default=Path("results/step4_val_tuning_summary.csv"))
    parser.add_argument("--real-dir", type=Path, default=Path("data/real_graphs"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument(
        "--from-results",
        action="store_true",
        help="Reuse existing step5_*.csv tables to regenerate plots and print summaries.",
    )
    parser.add_argument(
        "--lofo-only",
        action="store_true",
        help="Re-run only leak-free LOFO evaluation and update step5_lofo_metrics.csv and plot.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    if args.from_results:
        multiseed_summary = pd.read_csv(args.results_dir / "step5_multiseed_summary.csv")
        per_fam_df = pd.read_csv(args.results_dir / "step5_per_family_metrics.csv")
        lofo_df = pd.read_csv(args.results_dir / "step5_lofo_metrics.csv")
        real_pred_df = pd.read_csv(args.results_dir / "step5_real_world_predictions.csv")
        real_summary_df = pd.read_csv(args.results_dir / "step5_real_world_summary.csv")
    elif args.lofo_only:
        df = pd.read_csv(args.data_path)
        lofo_df = run_lofo_evaluation(df, seed=DEFAULT_SEED)
        lofo_df.to_csv(args.results_dir / "step5_lofo_metrics.csv", index=False)
        multiseed_summary = pd.read_csv(args.results_dir / "step5_multiseed_summary.csv")
        per_fam_df = pd.read_csv(args.results_dir / "step5_per_family_metrics.csv")
        real_pred_df = pd.read_csv(args.results_dir / "step5_real_world_predictions.csv")
        real_summary_df = pd.read_csv(args.results_dir / "step5_real_world_summary.csv")
    else:
        df = pd.read_csv(args.data_path)
        tuning_df = pd.read_csv(args.tuning_path)
        with args.bundle_path.open("rb") as f:
            bundle = pickle.load(f)

        raw_seed_df, multiseed_summary = run_multiseed_evaluation(
            df, tuning_df, tuple(args.seeds)
        )
        per_fam_df = run_per_family_evaluation(df, bundle)
        lofo_df = run_lofo_evaluation(df, seed=DEFAULT_SEED)
        real_pred_df, real_summary_df = run_real_world_evaluation(
            bundle, args.real_dir, seed=DEFAULT_SEED
        )

        raw_seed_df.to_csv(args.results_dir / "step5_multiseed_runs.csv", index=False)
        multiseed_summary.to_csv(args.results_dir / "step5_multiseed_summary.csv", index=False)
        per_fam_df.to_csv(args.results_dir / "step5_per_family_metrics.csv", index=False)
        lofo_df.to_csv(args.results_dir / "step5_lofo_metrics.csv", index=False)
        real_pred_df.to_csv(args.results_dir / "step5_real_world_predictions.csv", index=False)
        real_summary_df.to_csv(args.results_dir / "step5_real_world_summary.csv", index=False)

    plot_step5_generalization(
        per_fam_df,
        lofo_df,
        real_pred_df,
        args.figures_dir / "step5_generalization_summary.png",
    )

    print("=== 5-Seed Summary (mean +/- std) ===")
    cols = [
        "split",
        "model",
        "target_mode",
        "mae_mean",
        "mae_std",
        "r2_mean",
        "r2_std",
        "mape_pct_mean",
        "mape_pct_std",
        "spearman_mean",
        "spearman_std",
    ]
    print(multiseed_summary[cols].round(4).to_string(index=False))

    print("\n=== Leave-One-Family-Out (XGBoost log_lambda2 vs Standard Test) ===")
    xgb_lofo = lofo_df[lofo_df["model"] == "XGBoost"].merge(
        per_fam_df[(per_fam_df["split"] == "test") & (per_fam_df["model"] == "XGBoost")],
        left_on="held_out_family",
        right_on="family",
        suffixes=("_lofo", "_in_dist"),
    )
    print(
        xgb_lofo[
            [
                "held_out_family",
                "mae_in_dist",
                "mae_lofo",
                "mape_pct_in_dist",
                "mape_pct_lofo",
                "spearman_in_dist",
                "spearman_lofo",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== Real-World Graphs Summary ===")
    print(real_summary_df.round(4).to_string(index=False))
    print("\n=== Real-World Predictions Detail ===")
    print(
        real_pred_df[
            [
                "name",
                "n_nodes",
                "n_edges",
                "lambda2",
                "pred_XGBoost",
                "rel_err_XGBoost_pct",
                "pred_MLP",
                "rel_err_MLP_pct",
                "fiedler_upper",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
