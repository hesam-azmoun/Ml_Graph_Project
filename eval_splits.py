"""Evaluate stability across 5 different stratified random splits (Item 7).

Re-splits the 6,300 main graphs (keeping ``test_large`` untouched) into
70% train / 15% val / 15% test stratified by ``family`` using 5 distinct split
seeds, fits RF, XGBoost, and MLP (plus Ridge reference) with the *same* tuned
hyperparameters from ``results/step4_val_tuning_summary.csv``, evaluates on each
split's ``test`` set, and computes mean +/- std and bootstrap 95% CI.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS
from src.models import (
    ModelName,
    TargetMode,
    evaluate_predictions_with_clipping,
    fit_tabular_model,
)
from src.spectral import DEFAULT_SEED

DEFAULT_SPLIT_SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)
METRIC_COLS: tuple[str, ...] = (
    "mae",
    "rmse",
    "r2",
    "mape_pct",
    "mdape_pct",
    "spearman",
    "log_rmse",
)


def make_stratified_split(
    main_df: pd.DataFrame,
    seed: int,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> pd.DataFrame:
    """Assign exact family-stratified train/val/test labels deterministically."""
    rng = np.random.default_rng(seed)
    out = main_df.copy()
    split_col = np.empty(len(out), dtype=object)

    for _, group in out.groupby("family", sort=True):
        idx = group.index.to_numpy()
        n_items = len(idx)
        n_train = int(round(train_frac * n_items))
        n_val = int(round(val_frac * n_items))
        n_test = n_items - n_train - n_val
        labels = np.array(["train"] * n_train + ["val"] * n_val + ["test"] * n_test, dtype=object)
        perm = rng.permutation(n_items)
        split_col[out.index.get_indexer(idx)] = labels[perm]

    out["split"] = split_col
    return out


def bootstrap_ci(
    values: np.ndarray,
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    stat: str = "mean",
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Non-parametric percentile bootstrap CI for ``mean`` or ``median``."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        v = float(arr[0])
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    samples = arr[idx]
    if stat == "mean":
        stats = samples.mean(axis=1)
    elif stat == "median":
        stats = np.median(samples, axis=1)
    else:
        raise ValueError(f"Unsupported bootstrap stat: {stat!r}")
    lo = float(np.percentile(stats, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(stats, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def run_multisplit_evaluation(
    df: pd.DataFrame,
    tuning_df: pd.DataFrame,
    *,
    split_seeds: tuple[int, ...] = DEFAULT_SPLIT_SEEDS,
    model_seed: int = DEFAULT_SEED,
    configs: tuple[tuple[ModelName, TargetMode], ...] = (
        ("Ridge", "log_lambda2"),
        ("RandomForest", "log_lambda2"),
        ("XGBoost", "log_lambda2"),
        ("MLP", "log_lambda2"),
    ),
    n_boot: int = 10000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run models over multiple stratified splits and summarize with bootstrap 95% CI."""
    main_df = df[df["split"] != "test_large"].copy().reset_index(drop=True)

    param_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _, row in tuning_df.iterrows():
        params = ast.literal_eval(str(row["params"]))
        params.pop("best_iteration", None)
        param_lookup[(str(row["model"]), str(row["target_mode"]))] = params

    raw_rows: list[dict[str, Any]] = []
    for sp_seed in split_seeds:
        split_df = make_stratified_split(main_df, seed=sp_seed)
        train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
        val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
        test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

        for model_name, target_mode in configs:
            params = param_lookup[(model_name, target_mode)]
            est = fit_tabular_model(
                model_name,
                params,
                train_df,
                target_mode=target_mode,
                feature_cols=FEATURE_COLUMNS,
                val_df=val_df if model_name == "XGBoost" else None,
                seed=model_seed,
            )
            _, m_clip, _, _ = evaluate_predictions_with_clipping(
                est, test_df, target_mode=target_mode, feature_cols=FEATURE_COLUMNS
            )
            raw_rows.append(
                {
                    "split_seed": sp_seed,
                    "model_seed": model_seed,
                    "model": model_name,
                    "target_mode": target_mode,
                    "n_train": len(train_df),
                    "n_val": len(val_df),
                    "n_test": len(test_df),
                    **m_clip,
                }
            )
        print(f"[done] split_seed={sp_seed}", flush=True)

    runs_df = pd.DataFrame(raw_rows)
    summary_rows: list[dict[str, Any]] = []
    for (model_name, target_mode), grp in runs_df.groupby(
        ["model", "target_mode"], sort=False
    ):
        row: dict[str, Any] = {
            "model": model_name,
            "target_mode": target_mode,
            "n_splits": len(grp),
            "split_seeds": ",".join(str(s) for s in split_seeds),
        }
        for m in METRIC_COLS:
            vals = grp[m].to_numpy(dtype=float)
            row[f"{m}_mean"] = float(np.mean(vals))
            row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ci_lo, ci_hi = bootstrap_ci(vals, n_boot=n_boot, stat="mean", seed=model_seed)
            row[f"{m}_ci95_lo"] = ci_lo
            row[f"{m}_ci95_hi"] = ci_hi
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    return runs_df, summary_df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-split stratified stability evaluation.")
    p.add_argument("--data-path", type=Path, default=Path("data/features.csv"))
    p.add_argument("--tuning-path", type=Path, default=Path("results/step4_val_tuning_summary.csv"))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--split-seeds", type=int, nargs="+", default=list(DEFAULT_SPLIT_SEEDS))
    p.add_argument("--model-seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n-boot", type=int, default=10000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_path)
    tuning_df = pd.read_csv(args.tuning_path)
    runs_df, summary_df = run_multisplit_evaluation(
        df,
        tuning_df,
        split_seeds=tuple(args.split_seeds),
        model_seed=args.model_seed,
        n_boot=args.n_boot,
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    runs_df.to_csv(args.results_dir / "step5_multisplit_runs.csv", index=False)
    summary_df.to_csv(args.results_dir / "step5_multisplit_summary.csv", index=False)
    cols = [
        "model",
        "target_mode",
        "mae_mean",
        "mae_std",
        "r2_mean",
        "r2_std",
        "mape_pct_mean",
        "mape_pct_std",
        "mape_pct_ci95_lo",
        "mape_pct_ci95_hi",
        "log_rmse_mean",
        "log_rmse_std",
        "log_rmse_ci95_lo",
        "log_rmse_ci95_hi",
    ]
    print("=== 5-Split Stratified Stability Summary (fixed model seed) ===")
    print(summary_df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
