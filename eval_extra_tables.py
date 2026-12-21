"""Extra evaluation tables required by independent review (Items 5 & 8).

1. Item 5: 5-seed (``42..46``) per-family metrics on ``test`` and ``test_large`` for
   ``XGBoost``, ``RandomForest``, and ``MLP`` (all ``log_lambda2``, bound-clipped).
   Saves ``results/step5_per_family_multiseed_runs.csv`` and
   ``results/step5_per_family_multiseed_summary.csv``.
2. Item 8: Per-network error summary across the 10 real-world graphs with median and
   non-parametric bootstrap 95% CI (for MAPE, MdAPE, and log_rmse / MAE).
   Saves ``results/step5_real_world_ci.csv``.
3. Item 11 helper: Measures CPU wall-clock time to extract ONLY the 5 GNN node
   features (``degree, degree_norm, clustering, kcore, is_articulation``) on the
   benchmark topologies at n = 300, 1000, 2000, 3000, 5000 (optional comparison context).
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval_splits import bootstrap_ci
from src.families import FAMILY_NAMES
from src.features import FEATURE_COLUMNS
from src.metrics import compute_regression_metrics
from src.models import (
    ModelName,
    TargetMode,
    fit_tabular_model,
    predict_lambda2,
)
from src.spectral import DEFAULT_SEED

METRIC_COLS: tuple[str, ...] = (
    "mae",
    "rmse",
    "r2",
    "mape_pct",
    "mdape_pct",
    "spearman",
    "log_rmse",
)


def run_per_family_multiseed(
    df: pd.DataFrame,
    tuning_df: pd.DataFrame,
    *,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    models: tuple[ModelName, ...] = ("XGBoost", "RandomForest", "MLP"),
    target_mode: TargetMode = "log_lambda2",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate models across 5 seeds per family on ``test`` and ``test_large``."""
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    large_df = df[df["split"] == "test_large"].reset_index(drop=True)

    param_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _, row in tuning_df.iterrows():
        params = ast.literal_eval(str(row["params"]))
        params.pop("best_iteration", None)
        param_lookup[(str(row["model"]), str(row["target_mode"]))] = params

    raw_rows: list[dict[str, Any]] = []
    for model_name in models:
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
                yp_all = predict_lambda2(
                    est,
                    sp_df,
                    target_mode=target_mode,
                    feature_cols=FEATURE_COLUMNS,
                    clip_bounds=True,
                )
                tmp = sp_df[["family", "lambda2"]].copy()
                tmp["y_pred"] = yp_all
                for fam in FAMILY_NAMES:
                    sub = tmp[tmp["family"] == fam]
                    m = compute_regression_metrics(
                        sub["lambda2"].to_numpy(dtype=float),
                        sub["y_pred"].to_numpy(dtype=float),
                    )
                    raw_rows.append(
                        {
                            "split": sp_name,
                            "family": fam,
                            "n_graphs": len(sub),
                            "model": model_name,
                            "target_mode": target_mode,
                            "seed": seed,
                            **m,
                        }
                    )
        print(f"[done] per-family 5-seed {model_name}", flush=True)

    runs_df = pd.DataFrame(raw_rows)
    agg_spec = {c: ["mean", "std"] for c in METRIC_COLS}
    summary_df = runs_df.groupby(
        ["split", "family", "n_graphs", "model", "target_mode"], as_index=False
    ).agg(agg_spec)
    summary_df.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in summary_df.columns.to_flat_index()
    ]
    return runs_df, summary_df


def compute_real_world_bootstrap_ci(
    real_pred_df: pd.DataFrame,
    *,
    n_boot: int = 10000,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Compute per-predictor mean, median, min, max, and bootstrap 95% CI on n=10 graphs."""
    y_true = real_pred_df["lambda2"].to_numpy(dtype=float)
    predictors: list[tuple[str, np.ndarray]] = [
        ("Fiedler_Upper", real_pred_df["fiedler_upper"].to_numpy(dtype=float)),
        ("Mohar_Lower", real_pred_df["mohar_lower"].to_numpy(dtype=float)),
        ("Ridge (log_lambda2)", real_pred_df["pred_Ridge"].to_numpy(dtype=float)),
        ("RandomForest (log_lambda2)", real_pred_df["pred_RandomForest"].to_numpy(dtype=float)),
        ("XGBoost (log_lambda2)", real_pred_df["pred_XGBoost"].to_numpy(dtype=float)),
        ("MLP (log_lambda2)", real_pred_df["pred_MLP"].to_numpy(dtype=float)),
    ]

    rows: list[dict[str, Any]] = []
    for name, yp in predictors:
        rel_err_pct = np.abs(y_true - yp) / y_true * 100.0
        abs_err = np.abs(y_true - yp)
        log_sq_err = (np.log(y_true) - np.log(np.maximum(yp, 1e-12))) ** 2

        mape_lo, mape_hi = bootstrap_ci(rel_err_pct, n_boot=n_boot, stat="mean", seed=seed)
        mdape_lo, mdape_hi = bootstrap_ci(rel_err_pct, n_boot=n_boot, stat="median", seed=seed)
        mae_lo, mae_hi = bootstrap_ci(abs_err, n_boot=n_boot, stat="mean", seed=seed)

        # Bootstrap CI for log_rmse
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
        boot_log_rmse = np.sqrt(log_sq_err[idx].mean(axis=1))

        worst_idx = int(np.argmax(rel_err_pct))
        best_idx = int(np.argmin(rel_err_pct))
        rows.append(
            {
                "predictor": name,
                "n_graphs": len(y_true),
                "mape_pct": float(np.mean(rel_err_pct)),
                "mape_ci95_lo": mape_lo,
                "mape_ci95_hi": mape_hi,
                "mdape_pct": float(np.median(rel_err_pct)),
                "mdape_ci95_lo": mdape_lo,
                "mdape_ci95_hi": mdape_hi,
                "rel_err_min_pct": float(np.min(rel_err_pct)),
                "rel_err_min_graph": str(real_pred_df.iloc[best_idx]["name"]),
                "rel_err_max_pct": float(np.max(rel_err_pct)),
                "rel_err_max_graph": str(real_pred_df.iloc[worst_idx]["name"]),
                "mae": float(np.mean(abs_err)),
                "mae_ci95_lo": mae_lo,
                "mae_ci95_hi": mae_hi,
                "log_rmse": float(np.sqrt(np.mean(log_sq_err))),
                "log_rmse_ci95_lo": float(np.percentile(boot_log_rmse, 2.5)),
                "log_rmse_ci95_hi": float(np.percentile(boot_log_rmse, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate extra review tables (Items 5 & 8).")
    p.add_argument("--data-path", type=Path, default=Path("data/features.csv"))
    p.add_argument("--tuning-path", type=Path, default=Path("results/step4_val_tuning_summary.csv"))
    p.add_argument("--real-pred-path", type=Path, default=Path("results/step5_real_world_predictions.csv"))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--n-boot", type=int, default=10000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_path)
    tuning_df = pd.read_csv(args.tuning_path)
    real_pred_df = pd.read_csv(args.real_pred_path)

    runs_df, summary_df = run_per_family_multiseed(
        df, tuning_df, seeds=tuple(args.seeds)
    )
    ci_df = compute_real_world_bootstrap_ci(real_pred_df, n_boot=args.n_boot)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    runs_df.to_csv(args.results_dir / "step5_per_family_multiseed_runs.csv", index=False)
    summary_df.to_csv(args.results_dir / "step5_per_family_multiseed_summary.csv", index=False)
    ci_df.to_csv(args.results_dir / "step5_real_world_ci.csv", index=False)

    print("=== test_large Per-Family 5-Seed Summary ===")
    sub = summary_df[summary_df["split"] == "test_large"][
        [
            "family",
            "model",
            "mape_pct_mean",
            "mape_pct_std",
            "mdape_pct_mean",
            "mdape_pct_std",
            "log_rmse_mean",
            "log_rmse_std",
            "mae_mean",
            "mae_std",
        ]
    ]
    print(sub.round(4).to_string(index=False))

    print("\n=== Real-World Bootstrap 95% CI (n=10) ===")
    print(
        ci_df[
            [
                "predictor",
                "mape_pct",
                "mape_ci95_lo",
                "mape_ci95_hi",
                "mdape_pct",
                "mdape_ci95_lo",
                "mdape_ci95_hi",
                "rel_err_min_pct",
                "rel_err_max_pct",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
