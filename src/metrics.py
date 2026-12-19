"""Shared regression evaluation metrics for algebraic connectivity prediction."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, R2, MAPE (%), MdAPE (%), Spearman, and ln-RMSE."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}")
    if yt.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if np.any(yt <= 0):
        raise ValueError("All ground-truth lambda2 values must be strictly positive.")

    abs_rel_err = np.abs(yt - yp) / yt
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if yt.size >= 2 else float("nan")
    mape_pct = float(np.mean(abs_rel_err) * 100.0)
    mdape_pct = float(np.median(abs_rel_err) * 100.0)

    if yt.size >= 2 and float(np.std(yp)) > 1e-12 and float(np.std(yt)) > 1e-12:
        spearman = float(spearmanr(yt, yp).statistic)
        if np.isnan(spearman):
            spearman = 0.0
    else:
        spearman = 0.0

    yp_safe = np.maximum(yp, 1e-12)
    log_rmse = float(np.sqrt(np.mean((np.log(yt) - np.log(yp_safe)) ** 2)))

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape_pct": mape_pct,
        "mdape_pct": mdape_pct,
        "spearman": spearman,
        "log_rmse": log_rmse,
    }
