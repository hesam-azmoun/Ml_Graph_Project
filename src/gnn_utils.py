"""Pure-NumPy/Pandas helpers for GNN feature selection and multi-seed aggregation.

Kept separate from ``train_gnn.py`` so unit tests can verify feature-dropping and
aggregation logic without requiring ``torch`` or ``torch_geometric`` locally.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features import NODE_FEATURE_NAMES

LOG1P_NODE_FEATURES: frozenset[str] = frozenset({"degree", "kcore"})
METRIC_COLS: tuple[str, ...] = (
    "mae",
    "rmse",
    "r2",
    "mape_pct",
    "mdape_pct",
    "spearman",
    "log_rmse",
)


def resolve_kept_node_features(
    drop_features: list[str] | tuple[str, ...] = (),
    all_features: tuple[str, ...] = NODE_FEATURE_NAMES,
) -> tuple[list[str], list[int]]:
    """Validate dropped node feature names and return ``(kept_names, kept_indices)``."""
    drop_set = set(drop_features)
    unknown = sorted(drop_set - set(all_features))
    if unknown:
        raise ValueError(
            f"Unknown node feature(s) in drop_features: {unknown}. "
            f"Valid names: {list(all_features)}"
        )
    kept_names = [name for name in all_features if name not in drop_set]
    if not kept_names:
        raise ValueError("Cannot drop all node features; at least one must remain.")
    kept_indices = [idx for idx, name in enumerate(all_features) if name not in drop_set]
    return kept_names, kept_indices


def preprocess_node_features_by_name(
    raw_x: np.ndarray,
    *,
    kept_names: list[str] | tuple[str, ...] = NODE_FEATURE_NAMES,
    kept_indices: list[int] | tuple[int, ...] | None = None,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> np.ndarray:
    """Slice kept node features, log1p-scale count features, and standardize."""
    arr = np.asarray(raw_x, dtype=np.float32)
    if kept_indices is not None:
        arr = arr[:, list(kept_indices)]
    x = arr.copy()
    if x.shape[1] != len(kept_names):
        raise ValueError(
            f"Feature dimension mismatch: x has {x.shape[1]} cols, kept_names has {len(kept_names)}"
        )
    for col_idx, feat_name in enumerate(kept_names):
        if feat_name in LOG1P_NODE_FEATURES:
            x[:, col_idx] = np.log1p(np.maximum(x[:, col_idx], 0.0))
    if mean is not None and std is not None:
        x = (x - mean) / std
    return x.astype(np.float32)


def aggregate_gnn_multiseed_runs(
    per_family_runs_df: pd.DataFrame,
    overall_runs_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate multi-seed GNN CSV outputs into ``mean`` and ``std`` tables."""
    agg_spec = {col: ["mean", "std"] for col in METRIC_COLS}

    overall_group_cols = ["variant", "split", "model"]
    if "dropped_features" in overall_runs_df.columns:
        overall_group_cols.append("dropped_features")
    overall_summary = overall_runs_df.groupby(overall_group_cols, as_index=False).agg(agg_spec)
    overall_summary.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in overall_summary.columns.to_flat_index()
    ]
    seed_counts = (
        overall_runs_df.groupby(overall_group_cols, as_index=False)["seed"]
        .nunique()
        .rename(columns={"seed": "n_seeds"})
    )
    overall_summary = overall_summary.merge(seed_counts, on=overall_group_cols)

    fam_group_cols = ["variant", "split", "family", "model"]
    if "dropped_features" in per_family_runs_df.columns:
        fam_group_cols.append("dropped_features")
    fam_summary = per_family_runs_df.groupby(fam_group_cols, as_index=False).agg(agg_spec)
    fam_summary.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in fam_summary.columns.to_flat_index()
    ]
    fam_counts = (
        per_family_runs_df.groupby(fam_group_cols, as_index=False)["seed"]
        .nunique()
        .rename(columns={"seed": "n_seeds"})
    )
    fam_summary = fam_summary.merge(fam_counts, on=fam_group_cols)

    return overall_summary, fam_summary


def aggregate_gnn_run_dir(
    runs_dir: Path,
    *,
    out_dir: Path = Path("results"),
) -> dict[str, Any]:
    """Read all ``gnn_*_metrics.csv`` and ``gnn_*_per_family.csv`` files and aggregate."""
    metric_files = sorted(runs_dir.glob("*_metrics.csv"))
    fam_files = sorted(runs_dir.glob("*_per_family.csv"))
    if not metric_files or not fam_files:
        raise FileNotFoundError(f"No GNN run CSVs found in {runs_dir}")

    overall_runs = pd.concat([pd.read_csv(p) for p in metric_files], ignore_index=True)
    fam_runs = pd.concat([pd.read_csv(p) for p in fam_files], ignore_index=True)
    overall_summary, fam_summary = aggregate_gnn_multiseed_runs(fam_runs, overall_runs)

    out_dir.mkdir(parents=True, exist_ok=True)
    overall_runs.to_csv(out_dir / "step7_gnn_multiseed_runs.csv", index=False)
    overall_summary.to_csv(out_dir / "step7_gnn_multiseed_summary.csv", index=False)
    fam_runs.to_csv(out_dir / "step7_gnn_multiseed_per_family_runs.csv", index=False)
    fam_summary.to_csv(out_dir / "step7_gnn_multiseed_per_family_summary.csv", index=False)
    return {
        "overall_runs": overall_runs,
        "overall_summary": overall_summary,
        "fam_runs": fam_runs,
        "fam_summary": fam_summary,
    }
