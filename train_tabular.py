"""Step 4: Train tabular ML models, compare target transforms, and evaluate bound clipping."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

MODEL_PARAM_GRIDS: dict[ModelName, list[dict[str, Any]]] = {
    "DummyMean": [{}],
    "Ridge": [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0, 50.0, 200.0)],
    "RandomForest": [
        {"n_estimators": 350, "max_depth": 14, "min_samples_leaf": 2, "max_features": 0.6},
        {"n_estimators": 350, "max_depth": 22, "min_samples_leaf": 1, "max_features": 0.6},
        {"n_estimators": 350, "max_depth": None, "min_samples_leaf": 1, "max_features": 0.5},
        {"n_estimators": 350, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.8},
        {"n_estimators": 350, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
    ],
    "XGBoost": [
        {"n_estimators": 3000, "max_depth": 5, "learning_rate": 0.03, "subsample": 0.85, "colsample_bytree": 0.8, "reg_lambda": 1.0},
        {"n_estimators": 3000, "max_depth": 6, "learning_rate": 0.03, "subsample": 0.85, "colsample_bytree": 0.8, "reg_lambda": 2.0},
        {"n_estimators": 3000, "max_depth": 7, "learning_rate": 0.03, "subsample": 0.85, "colsample_bytree": 0.75, "reg_lambda": 2.0},
        {"n_estimators": 3000, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 0.85, "reg_lambda": 5.0},
        {"n_estimators": 3000, "max_depth": 8, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 5.0},
    ],
    "MLP": [
        {"hidden_layer_sizes": (128, 64), "alpha": 1e-4, "learning_rate_init": 1e-3},
        {"hidden_layer_sizes": (128, 64), "alpha": 1e-3, "learning_rate_init": 1e-3},
        {"hidden_layer_sizes": (128, 64, 32), "alpha": 1e-3, "learning_rate_init": 1e-3},
        {"hidden_layer_sizes": (64, 32), "alpha": 1e-2, "learning_rate_init": 1e-3},
    ],
}

MODEL_ORDER: tuple[ModelName, ...] = (
    "DummyMean",
    "Ridge",
    "RandomForest",
    "XGBoost",
    "MLP",
)
TARGET_MODES: tuple[TargetMode, ...] = ("log_lambda2", "ratio_delta")


def _selection_score(val_metrics_clipped: dict[str, float]) -> tuple[float, float]:
    """Composite validation selection criterion prioritizing multi-scale accuracy.

    Minimizes ``log_rmse`` first (primary across 6 orders of magnitude), with
    ``mape_pct`` as tiebreaker.
    """
    return (val_metrics_clipped["log_rmse"], val_metrics_clipped["mape_pct"])


def _select_best_config_for_pair(
    model_name: ModelName,
    target_mode: TargetMode,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    seed: int,
) -> dict[str, Any]:
    """Tune hyperparameters on ``val_df`` for one (model, target_mode) pair."""
    best_record: dict[str, Any] | None = None
    best_score = (float("inf"), float("inf"))

    for params in MODEL_PARAM_GRIDS[model_name]:
        estimator = fit_tabular_model(
            model_name,
            params,
            train_df,
            target_mode=target_mode,
            feature_cols=FEATURE_COLUMNS,
            val_df=val_df if model_name == "XGBoost" else None,
            seed=seed,
        )
        m_val_raw, m_val_clip, _, _ = evaluate_predictions_with_clipping(
            estimator,
            val_df,
            target_mode=target_mode,
            feature_cols=FEATURE_COLUMNS,
        )
        score = _selection_score(m_val_clip)
        if score < best_score:
            best_score = score
            effective_params = dict(params)
            if model_name == "XGBoost" and getattr(estimator, "best_iteration", None) is not None:
                effective_params["best_iteration"] = int(estimator.best_iteration) + 1
            best_record = {
                "model_name": model_name,
                "target_mode": target_mode,
                "params": effective_params,
                "estimator": estimator,
                "val_raw": m_val_raw,
                "val_clipped": m_val_clip,
            }

    assert best_record is not None
    return best_record


def plot_step4_comparisons(
    target_cmp_df: pd.DataFrame,
    clipping_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot target-transform comparison and bound-clipping improvement on test split."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Panel 1: Target Transform comparison (log_lambda2 vs ratio_delta) on clipped test MAPE & log-RMSE
    ax = axes[0]
    models = [m for m in MODEL_ORDER if m != "DummyMean"]
    x = np.arange(len(models))
    w = 0.36
    log_mape = [
        target_cmp_df[(target_cmp_df["model"] == m) & (target_cmp_df["target_mode"] == "log_lambda2")]["mape_pct"].iloc[0]
        for m in models
    ]
    ratio_mape = [
        target_cmp_df[(target_cmp_df["model"] == m) & (target_cmp_df["target_mode"] == "ratio_delta")]["mape_pct"].iloc[0]
        for m in models
    ]
    ax.bar(x - w / 2, log_mape, width=w, label="Target: $\\log(\\lambda_2)$", color="#2b6cb0", alpha=0.88)
    ax.bar(x + w / 2, ratio_mape, width=w, label="Target: $r = \\lambda_2 / \\delta$", color="#dd6b20", alpha=0.88)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Test MAPE % (log scale, lower is better)", fontsize=10.5)
    ax.set_title("Target Transform Comparison (Test Split, Bound-Clipped)", fontsize=11.5)
    ax.legend(frameon=True, fontsize=9.5)
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.35)

    # Panel 2: Before vs After Bound Clipping (best target per model on test)
    ax2 = axes[1]
    best_rows = clipping_df[clipping_df["split"] == "test"].copy()
    x2 = np.arange(len(best_rows))
    ax2.bar(x2 - w / 2, best_rows["mape_raw_pct"], width=w, label="Before Bound Clipping", color="#a0aec0", alpha=0.9)
    ax2.bar(x2 + w / 2, best_rows["mape_clipped_pct"], width=w, label="After Bound Clipping", color="#2f855a", alpha=0.9)
    ax2.set_yscale("log")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(best_rows["model"], rotation=15)
    ax2.set_ylabel("Test MAPE % (log scale, lower is better)", fontsize=10.5)
    ax2.set_title("Effect of Mathematical Bound Clipping (Test Split)", fontsize=11.5)
    ax2.legend(frameon=True, fontsize=9.5)
    ax2.grid(axis="y", which="both", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_step4_training(
    *,
    data_path: Path = Path("data/features.csv"),
    results_dir: Path = Path("results"),
    models_dir: Path = Path("models"),
    figures_dir: Path = Path("figures"),
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Train, tune, compare targets, apply bound clipping, and persist artifacts."""
    df = pd.read_csv(data_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    large_df = df[df["split"] == "test_large"].reset_index(drop=True)

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    val_rows: list[dict[str, Any]] = []
    target_eval_rows: list[dict[str, Any]] = []
    clipping_rows: list[dict[str, Any]] = []
    best_per_model: dict[ModelName, dict[str, Any]] = {}

    # Also evaluate raw DummyMean once as baseline reference
    dummy_raw = fit_tabular_model("DummyMean", {}, train_df, target_mode="raw", seed=seed)
    for sp_name, sp_df in (("val", val_df), ("test", test_df), ("test_large", large_df)):
        m_raw, m_clip, _, _ = evaluate_predictions_with_clipping(
            dummy_raw, sp_df, target_mode="raw"
        )
        if sp_name == "val":
            val_rows.append(
                {
                    "model": "DummyMean",
                    "target_mode": "raw",
                    "params": "{}",
                    **{f"val_{k}": v for k, v in m_clip.items()},
                    "val_mape_raw_pct": m_raw["mape_pct"],
                    "val_rmse_raw": m_raw["rmse"],
                }
            )
        target_eval_rows.append(
            {
                "split": sp_name,
                "model": "DummyMean",
                "target_mode": "raw",
                **m_clip,
            }
        )

    for model_name in MODEL_ORDER:
        best_overall_for_model: dict[str, Any] | None = None
        best_model_score = (float("inf"), float("inf"))

        for target_mode in TARGET_MODES:
            rec = _select_best_config_for_pair(
                model_name, target_mode, train_df, val_df, seed=seed
            )
            m_val_raw = rec["val_raw"]
            m_val_clip = rec["val_clipped"]
            val_rows.append(
                {
                    "model": model_name,
                    "target_mode": target_mode,
                    "params": str(rec["params"]),
                    **{f"val_{k}": v for k, v in m_val_clip.items()},
                    "val_mape_raw_pct": m_val_raw["mape_pct"],
                    "val_rmse_raw": m_val_raw["rmse"],
                }
            )

            # Evaluate every (model, target_mode) on test and test_large (reporting only, never used for selection!)
            for sp_name, sp_df in (("val", val_df), ("test", test_df), ("test_large", large_df)):
                m_raw, m_clip, _, _ = evaluate_predictions_with_clipping(
                    rec["estimator"], sp_df, target_mode=target_mode
                )
                target_eval_rows.append(
                    {
                        "split": sp_name,
                        "model": model_name,
                        "target_mode": target_mode,
                        **m_clip,
                    }
                )

            score = _selection_score(m_val_clip)
            if score < best_model_score:
                best_model_score = score
                best_overall_for_model = rec

        assert best_overall_for_model is not None
        best_per_model[model_name] = best_overall_for_model

        # Record before vs after bound clipping for the val-selected target of each model
        sel_target = best_overall_for_model["target_mode"]
        sel_est = best_overall_for_model["estimator"]
        for sp_name, sp_df in (("val", val_df), ("test", test_df), ("test_large", large_df)):
            m_raw, m_clip, _, _ = evaluate_predictions_with_clipping(
                sel_est, sp_df, target_mode=sel_target
            )
            clipping_rows.append(
                {
                    "split": sp_name,
                    "model": model_name,
                    "selected_target": sel_target,
                    "mae_raw": m_raw["mae"],
                    "mae_clipped": m_clip["mae"],
                    "rmse_raw": m_raw["rmse"],
                    "rmse_clipped": m_clip["rmse"],
                    "r2_raw": m_raw["r2"],
                    "r2_clipped": m_clip["r2"],
                    "mape_raw_pct": m_raw["mape_pct"],
                    "mape_clipped_pct": m_clip["mape_pct"],
                    "mdape_raw_pct": m_raw["mdape_pct"],
                    "mdape_clipped_pct": m_clip["mdape_pct"],
                    "spearman_raw": m_raw["spearman"],
                    "spearman_clipped": m_clip["spearman"],
                    "log_rmse_raw": m_raw["log_rmse"],
                    "log_rmse_clipped": m_clip["log_rmse"],
                }
            )

    val_df_out = pd.DataFrame(val_rows)
    target_df_out = pd.DataFrame(target_eval_rows)
    clipping_df_out = pd.DataFrame(clipping_rows)

    val_df_out.to_csv(results_dir / "step4_val_tuning_summary.csv", index=False)
    target_df_out.to_csv(results_dir / "step4_target_comparison.csv", index=False)
    clipping_df_out.to_csv(results_dir / "step4_clipping_and_test_summary.csv", index=False)

    test_target_df = target_df_out[target_df_out["split"] == "test"]
    plot_step4_comparisons(
        test_target_df,
        clipping_df_out,
        figures_dir / "step4_target_and_clipping.png",
    )

    # Identify overall champion strictly from val performance (excluding DummyMean)
    candidates = [best_per_model[m] for m in MODEL_ORDER if m != "DummyMean"]
    champion = min(candidates, key=lambda rec: _selection_score(rec["val_clipped"]))

    bundle = {
        "seed": seed,
        "feature_columns": list(FEATURE_COLUMNS),
        "champion_model": champion["model_name"],
        "champion_target": champion["target_mode"],
        "models": {
            m: {
                "target_mode": rec["target_mode"],
                "params": rec["params"],
                "estimator": rec["estimator"],
                "val_clipped": rec["val_clipped"],
            }
            for m, rec in best_per_model.items()
        },
    }
    with (models_dir / "tabular_models_bundle.pkl").open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    return {
        "val_summary": val_df_out,
        "target_comparison": target_df_out,
        "clipping_summary": clipping_df_out,
        "bundle": bundle,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Step 4 tabular models.")
    parser.add_argument("--data-path", type=Path, default=Path("data/features.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = run_step4_training(
        data_path=args.data_path,
        results_dir=args.results_dir,
        models_dir=args.models_dir,
        figures_dir=args.figures_dir,
        seed=args.seed,
    )
    bundle = out["bundle"]
    clip_df = out["clipping_summary"]
    target_df = out["target_comparison"]

    print(f"Champion selected on val: {bundle['champion_model']} (target={bundle['champion_target']})")
    print("\n=== Target Transform Comparison (Test Split, Bound-Clipped) ===")
    t_test = target_df[target_df["split"] == "test"][
        ["model", "target_mode", "mae", "rmse", "r2", "mape_pct", "mdape_pct", "spearman", "log_rmse"]
    ]
    print(t_test.round(4).to_string(index=False))

    print("\n=== Test & Test Large Before vs After Bound Clipping (Selected Targets) ===")
    c_cols = [
        "split",
        "model",
        "selected_target",
        "mae_raw",
        "mae_clipped",
        "r2_raw",
        "r2_clipped",
        "mape_raw_pct",
        "mape_clipped_pct",
        "spearman_clipped",
        "log_rmse_clipped",
    ]
    print(clip_df[clip_df["split"] != "val"][c_cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
