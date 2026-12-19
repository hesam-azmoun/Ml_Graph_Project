"""Classical graph-theoretic bounds baselines and safe prediction bound clipping."""

from __future__ import annotations

import numpy as np
import pandas as pd


def predict_fiedler_upper(df: pd.DataFrame) -> np.ndarray:
    """Fiedler upper bound: (n / (n - 1)) * delta(G)."""
    if "bound_fiedler_upper" in df.columns:
        return df["bound_fiedler_upper"].to_numpy(dtype=float)
    n = df["n_nodes"].to_numpy(dtype=float)
    delta = df["deg_min"].to_numpy(dtype=float)
    return (n / (n - 1.0)) * delta


def predict_mohar_lower_approx(df: pd.DataFrame) -> np.ndarray:
    """Mohar lower bound using BFS-approximated diameter: 4 / (n * approx_diam)."""
    if "bound_mohar_lower_approx" in df.columns:
        return df["bound_mohar_lower_approx"].to_numpy(dtype=float)
    n = df["n_nodes"].to_numpy(dtype=float)
    diam = df["approx_diameter"].to_numpy(dtype=float)
    return 4.0 / (n * np.maximum(diam, 1.0))


def predict_mohar_lower_safe(df: pd.DataFrame) -> np.ndarray:
    """Guaranteed Mohar lower bound using 2 * approx_radius >= diameter(G)."""
    if "bound_mohar_lower_safe" in df.columns:
        return df["bound_mohar_lower_safe"].to_numpy(dtype=float)
    n = df["n_nodes"].to_numpy(dtype=float)
    rad = df["approx_radius"].to_numpy(dtype=float)
    return 4.0 / (n * 2.0 * np.maximum(rad, 1.0))


def predict_bounds_geometric_midpoint(df: pd.DataFrame) -> np.ndarray:
    """Non-ML geometric mean of safe Mohar lower and Fiedler upper bounds."""
    lower = np.maximum(predict_mohar_lower_safe(df), 1e-12)
    upper = np.maximum(predict_fiedler_upper(df), lower)
    return np.sqrt(lower * upper)


def predict_regular_alon_boppana(df: pd.DataFrame) -> np.ndarray:
    """Theoretical approximation d - 2*sqrt(d - 1) for d-regular graphs."""
    d = df["deg_min"].to_numpy(dtype=float)
    return np.maximum(0.0, d - 2.0 * np.sqrt(np.maximum(0.0, d - 1.0)))


def clip_predictions_to_bounds(
    y_pred: np.ndarray,
    df: pd.DataFrame,
) -> np.ndarray:
    """Clip predicted lambda2 to [safe Mohar lower, Fiedler upper]."""
    lower = predict_mohar_lower_safe(df)
    upper = predict_fiedler_upper(df)
    # Guard against numerical inversion if upper < lower (impossible on connected graphs)
    upper = np.maximum(upper, lower)
    return np.clip(np.asarray(y_pred, dtype=float), lower, upper)
