"""Tabular ML models, target transformations, and bound-clipped prediction helpers."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.bounds import clip_predictions_to_bounds
from src.features import FEATURE_COLUMNS
from src.metrics import compute_regression_metrics
from src.spectral import DEFAULT_SEED

TargetMode = Literal["raw", "log_lambda2", "ratio_delta"]
ModelName = Literal["DummyMean", "Ridge", "RandomForest", "XGBoost", "MLP"]

FORBIDDEN_INPUT_COLUMNS = frozenset(
    {
        "graph_id",
        "split",
        "family",
        "subfamily",
        "wl_hash",
        "lambda2",
        "spectral_time_sec",
        "feature_time_sec",
    }
)


def extract_feature_matrix(
    df: pd.DataFrame,
    feature_cols: list[str] | tuple[str, ...] = FEATURE_COLUMNS,
) -> np.ndarray:
    """Extract ordered feature array after verifying no label/metadata leakage."""
    leakage = FORBIDDEN_INPUT_COLUMNS.intersection(feature_cols)
    if leakage:
        raise ValueError(f"Forbidden metadata/target columns in features: {sorted(leakage)}")
    return df[list(feature_cols)].to_numpy(dtype=float)


def transform_target(
    lambda2: np.ndarray,
    deg_min: np.ndarray,
    target_mode: TargetMode,
) -> np.ndarray:
    """Transform ground-truth lambda2 into the chosen training target space."""
    y = np.asarray(lambda2, dtype=float)
    delta = np.asarray(deg_min, dtype=float)
    if np.any(y <= 0):
        raise ValueError("All lambda2 targets must be > 0.")
    if target_mode == "raw":
        return y
    if target_mode == "log_lambda2":
        return np.log(y)
    if target_mode == "ratio_delta":
        if np.any(delta <= 0):
            raise ValueError("deg_min must be > 0 for connected graphs.")
        return y / delta
    raise ValueError(f"Unknown target_mode: {target_mode!r}")


def inverse_transform_target(
    y_pred_transformed: np.ndarray,
    deg_min: np.ndarray,
    target_mode: TargetMode,
) -> np.ndarray:
    """Map model output back to the lambda2 scale."""
    yp = np.asarray(y_pred_transformed, dtype=float)
    delta = np.asarray(deg_min, dtype=float)
    if target_mode == "raw":
        return yp
    if target_mode == "log_lambda2":
        # Guard against exp overflow on extreme mispredictions
        return np.exp(np.clip(yp, -30.0, 20.0))
    if target_mode == "ratio_delta":
        return yp * delta
    raise ValueError(f"Unknown target_mode: {target_mode!r}")


def build_estimator(
    model_name: ModelName,
    params: dict[str, Any] | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> Any:
    """Instantiate a tabular regressor with reproducible random seed."""
    cfg = dict(params or {})

    if model_name == "DummyMean":
        return DummyRegressor(strategy="mean")

    if model_name == "Ridge":
        alpha = float(cfg.get("alpha", 1.0))
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=alpha)),
            ]
        )

    if model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=int(cfg.get("n_estimators", 300)),
            max_depth=cfg.get("max_depth", 20),
            min_samples_leaf=int(cfg.get("min_samples_leaf", 2)),
            max_features=cfg.get("max_features", 0.6),
            n_jobs=-1,
            random_state=seed,
        )

    if model_name == "XGBoost":
        return XGBRegressor(
            n_estimators=int(cfg.get("n_estimators", 1200)),
            max_depth=int(cfg.get("max_depth", 6)),
            learning_rate=float(cfg.get("learning_rate", 0.04)),
            subsample=float(cfg.get("subsample", 0.85)),
            colsample_bytree=float(cfg.get("colsample_bytree", 0.85)),
            reg_lambda=float(cfg.get("reg_lambda", 1.0)),
            reg_alpha=float(cfg.get("reg_alpha", 0.0)),
            min_child_weight=float(cfg.get("min_child_weight", 2.0)),
            early_stopping_rounds=cfg.get("early_stopping_rounds", None),
            eval_metric="rmse",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )

    if model_name == "MLP":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    MLPRegressor(
                        hidden_layer_sizes=tuple(cfg.get("hidden_layer_sizes", (128, 64))),
                        alpha=float(cfg.get("alpha", 1e-3)),
                        learning_rate_init=float(cfg.get("learning_rate_init", 1e-3)),
                        max_iter=int(cfg.get("max_iter", 500)),
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=20,
                        random_state=seed,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unknown model_name: {model_name!r}")


def fit_tabular_model(
    model_name: ModelName,
    params: dict[str, Any] | None,
    train_df: pd.DataFrame,
    *,
    target_mode: TargetMode,
    feature_cols: list[str] | tuple[str, ...] = FEATURE_COLUMNS,
    val_df: pd.DataFrame | None = None,
    seed: int = DEFAULT_SEED,
) -> Any:
    """Fit a tabular model on ``train_df`` with optional XGBoost early stopping."""
    X_train = extract_feature_matrix(train_df, feature_cols)
    y_train = transform_target(
        train_df["lambda2"].to_numpy(dtype=float),
        train_df["deg_min"].to_numpy(dtype=float),
        target_mode,
    )

    fit_params = dict(params or {})
    if model_name == "XGBoost" and val_df is not None:
        fit_params.setdefault("early_stopping_rounds", 50)
        estimator = build_estimator(model_name, fit_params, seed=seed)
        X_val = extract_feature_matrix(val_df, feature_cols)
        y_val = transform_target(
            val_df["lambda2"].to_numpy(dtype=float),
            val_df["deg_min"].to_numpy(dtype=float),
            target_mode,
        )
        estimator.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        return estimator

    if model_name == "XGBoost":
        fit_params.pop("early_stopping_rounds", None)
    estimator = build_estimator(model_name, fit_params, seed=seed)
    estimator.fit(X_train, y_train)
    return estimator


def predict_lambda2(
    estimator: Any,
    df: pd.DataFrame,
    *,
    target_mode: TargetMode,
    feature_cols: list[str] | tuple[str, ...] = FEATURE_COLUMNS,
    clip_bounds: bool = True,
) -> np.ndarray:
    """Predict lambda2 in original scale, with optional mathematical bound clipping."""
    X = extract_feature_matrix(df, feature_cols)
    y_trans = estimator.predict(X)
    y_raw = inverse_transform_target(
        y_trans,
        df["deg_min"].to_numpy(dtype=float),
        target_mode,
    )
    if clip_bounds:
        return clip_predictions_to_bounds(y_raw, df)
    return y_raw


def evaluate_predictions_with_clipping(
    estimator: Any,
    df: pd.DataFrame,
    *,
    target_mode: TargetMode,
    feature_cols: list[str] | tuple[str, ...] = FEATURE_COLUMNS,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    """Return ``(metrics_raw, metrics_clipped, pred_raw, pred_clipped)``."""
    y_true = df["lambda2"].to_numpy(dtype=float)
    pred_raw = predict_lambda2(
        estimator,
        df,
        target_mode=target_mode,
        feature_cols=feature_cols,
        clip_bounds=False,
    )
    pred_clipped = clip_predictions_to_bounds(pred_raw, df)
    return (
        compute_regression_metrics(y_true, pred_raw),
        compute_regression_metrics(y_true, pred_clipped),
        pred_raw,
        pred_clipped,
    )
