"""Step 7 (Approach 2): Train GIN with Virtual Node on graphs_gnn.pkl (Google Colab / PyG).

Uses strictly non-spectral node features (`degree`, `degree_norm`, `clustering`,
`kcore`, `is_articulation`) and bidirectional `edge_index` on the exact same
`train`, `val`, `test`, and `test_large` splits as Approach 1.
"""

from __future__ import annotations

import argparse
import gzip
import pickle
import random
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_max_pool, global_mean_pool

from src.bounds import clip_predictions_to_bounds
from src.features import NODE_FEATURE_NAMES
from src.gnn_utils import (
    aggregate_gnn_run_dir,
    preprocess_node_features_by_name,
    resolve_kept_node_features,
)
from src.metrics import compute_regression_metrics
from src.models import TargetMode, inverse_transform_target, transform_target
from src.spectral import DEFAULT_SEED


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_gnn_payload(pkl_path: Path) -> dict[str, Any]:
    """Load payload from ``.pkl``, ``.pkl.gz``, or ``.zip``."""
    suffixes = "".join(pkl_path.suffixes).lower()
    if suffixes.endswith(".pkl.gz") or suffixes.endswith(".gz"):
        with gzip.open(pkl_path, "rb") as f:
            return pickle.load(f)
    if suffixes.endswith(".zip"):
        with zipfile.ZipFile(pkl_path, "r") as zf:
            pkl_names = [n for n in zf.namelist() if n.endswith(".pkl")]
            if not pkl_names:
                raise ValueError(f"No .pkl entry found inside {pkl_path}")
            with zf.open(pkl_names[0]) as f:
                return pickle.load(f)
    with pkl_path.open("rb") as f:
        return pickle.load(f)


def _preprocess_node_features(
    raw_x: np.ndarray,
    *,
    kept_names: list[str] | tuple[str, ...] = NODE_FEATURE_NAMES,
    kept_indices: list[int] | tuple[int, ...] | None = None,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> np.ndarray:
    """Slice kept node features, log-scale count features, and standardize with train stats."""
    return preprocess_node_features_by_name(
        raw_x,
        kept_names=kept_names,
        kept_indices=kept_indices,
        mean=mean,
        std=std,
    )


def _build_pyg_splits(
    payload: dict[str, Any],
    *,
    target_mode: TargetMode,
    drop_features: list[str] | tuple[str, ...] = (),
) -> tuple[dict[str, list[Data]], dict[str, pd.DataFrame], list[str]]:
    """Construct PyG Data lists and aligned bound DataFrames per split."""
    graphs = payload["graphs"]
    all_names = tuple(payload.get("node_feature_names", NODE_FEATURE_NAMES))
    kept_names, kept_indices = resolve_kept_node_features(drop_features, all_names)

    train_node_rows = [
        _preprocess_node_features(
            g["x"], kept_names=kept_names, kept_indices=kept_indices
        )
        for g in graphs
        if g["split"] == "train"
    ]
    stacked_train = np.vstack(train_node_rows)
    feat_mean = stacked_train.mean(axis=0).astype(np.float32)
    feat_std = np.where(stacked_train.std(axis=0) > 1e-6, stacked_train.std(axis=0), 1.0).astype(
        np.float32
    )

    splits_data: dict[str, list[Data]] = {
        "train": [],
        "val": [],
        "test": [],
        "test_large": [],
    }
    meta_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in splits_data}

    for g in graphs:
        split = str(g["split"])
        if split not in splits_data:
            continue

        x_norm = _preprocess_node_features(
            g["x"],
            kept_names=kept_names,
            kept_indices=kept_indices,
            mean=feat_mean,
            std=feat_std,
        )
        edge_index = torch.as_tensor(g["edge_index"], dtype=torch.long)
        y_val = float(
            transform_target(
                np.array([g["lambda2"]], dtype=float),
                np.array([g["deg_min"]], dtype=float),
                target_mode,
            )[0]
        )

        data = Data(
            x=torch.from_numpy(x_norm),
            edge_index=edge_index,
            y=torch.tensor([y_val], dtype=torch.float32),
        )
        splits_data[split].append(data)
        meta_rows[split].append(
            {
                "graph_id": int(g["graph_id"]),
                "split": split,
                "family": str(g["family"]),
                "n_nodes": int(g["n_nodes"]),
                "deg_min": float(g["deg_min"]),
                "bound_fiedler_upper": float(g["bound_fiedler_upper"]),
                "bound_mohar_lower_safe": float(g["bound_mohar_lower_safe"]),
                "lambda2": float(g["lambda2"]),
            }
        )

    meta_dfs = {k: pd.DataFrame(v) for k, v in meta_rows.items()}
    return splits_data, meta_dfs, kept_names


def _make_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class GINVirtualNodeRegressor(nn.Module):
    """GIN with Virtual Node (to mitigate over-squashing) and mean+max pooling."""

    def __init__(
        self,
        in_dim: int = 5,
        hidden_dim: int = 128,
        num_layers: int = 5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)

        self.node_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.vn_embedding = nn.Parameter(torch.zeros(1, hidden_dim))

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.vn_mlps = nn.ModuleList()

        for layer_idx in range(num_layers):
            self.convs.append(GINConv(_make_mlp(hidden_dim, hidden_dim, hidden_dim), train_eps=True))
            self.norms.append(nn.LayerNorm(hidden_dim))
            if layer_idx < num_layers - 1:
                self.vn_mlps.append(_make_mlp(hidden_dim, hidden_dim, hidden_dim))

        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        batch = (
            data.batch
            if getattr(data, "batch", None) is not None
            else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        )
        num_graphs = int(getattr(data, "num_graphs", int(batch.max().item()) + 1))

        h = self.node_encoder(x)
        vn = self.vn_embedding.expand(num_graphs, -1)

        for idx in range(self.num_layers):
            h_in = h + vn[batch]
            h_out = self.convs[idx](h_in, edge_index)
            h_out = self.norms[idx](h_out)
            h_out = torch.relu(h_out)
            h = h + self.dropout(h_out)

            if idx < self.num_layers - 1:
                vn_update = vn + global_mean_pool(h, batch)
                vn = vn + self.dropout(self.vn_mlps[idx](vn_update))

        pooled = torch.cat(
            [global_mean_pool(h, batch), global_max_pool(h, batch)],
            dim=-1,
        )
        return self.head(pooled).squeeze(-1)


@torch.no_grad()
def _predict_split(
    model: nn.Module,
    loader: DataLoader,
    meta_df: pd.DataFrame,
    device: torch.device,
    *,
    target_mode: TargetMode,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, float]:
    """Evaluate GNN on one split and measure pure inference wall-clock time."""
    model.eval()
    preds: list[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        preds.append(out.detach().cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_time_sec = time.perf_counter() - t0

    y_trans = np.concatenate(preds, axis=0)
    y_raw = inverse_transform_target(
        y_trans,
        meta_df["deg_min"].to_numpy(dtype=float),
        target_mode,
    )
    y_clip = clip_predictions_to_bounds(y_raw, meta_df)
    y_true = meta_df["lambda2"].to_numpy(dtype=float)

    return (
        compute_regression_metrics(y_true, y_raw),
        compute_regression_metrics(y_true, y_clip),
        y_clip,
        infer_time_sec,
    )


def train_and_evaluate_gnn(
    *,
    pkl_path: Path = Path("data/graphs_gnn.pkl"),
    tabular_summary_path: Path = Path("results/step4_clipping_and_test_summary.csv"),
    results_dir: Path = Path("results"),
    models_dir: Path = Path("models"),
    target_mode: TargetMode = "log_lambda2",
    loss_name: str = "huber",
    hidden_dim: int = 128,
    num_layers: int = 5,
    dropout: float = 0.15,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 160,
    patience: int = 28,
    seed: int = DEFAULT_SEED,
    drop_features: tuple[str, ...] = (),
    run_tag: str | None = None,
) -> dict[str, Any]:
    """Train GIN+VirtualNode, evaluate on all splits, and compare with XGBoost."""
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dropped_str = ",".join(drop_features) if drop_features else "none"
    variant = "full" if not drop_features else f"drop_{'_'.join(drop_features)}"
    print(
        f"Running GIN+VirtualNode on device={device}, target_mode={target_mode}, "
        f"loss={loss_name}, seed={seed}, drop_features={dropped_str}"
    )

    payload = _load_gnn_payload(pkl_path)
    splits_data, meta_dfs, kept_names = _build_pyg_splits(
        payload, target_mode=target_mode, drop_features=drop_features
    )

    train_loader = DataLoader(splits_data["train"], batch_size=batch_size, shuffle=True)
    eval_loaders = {
        sp: DataLoader(splits_data[sp], batch_size=batch_size, shuffle=False)
        for sp in ("val", "test", "test_large")
    }

    model = GINVirtualNodeRegressor(
        in_dim=len(kept_names),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    criterion: nn.Module = (
        nn.HuberLoss(delta=1.0) if loss_name.lower() == "huber" else nn.MSELoss()
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8
    )

    best_val_score = (float("inf"), float("inf"))
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_seen = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = criterion(pred, batch.y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item()) * batch.num_graphs
            n_seen += int(batch.num_graphs)

        train_loss = total_loss / max(1, n_seen)
        _, val_clip, _, _ = _predict_split(
            model, eval_loaders["val"], meta_dfs["val"], device, target_mode=target_mode
        )
        scheduler.step(val_clip["log_rmse"])
        score = (val_clip["log_rmse"], val_clip["mape_pct"])

        if score < best_val_score:
            best_val_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 10 == 0 or epochs_no_improve == 0:
            print(
                f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | "
                f"val_log_rmse={val_clip['log_rmse']:.4f} val_mape={val_clip['mape_pct']:.2f}% "
                f"val_r2={val_clip['r2']:.4f}"
            )

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}).")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = f"gnn_{run_tag}.pt" if run_tag else "gnn_best.pt"
    torch.save(
        {
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "target_mode": target_mode,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "seed": seed,
            "kept_features": kept_names,
            "dropped_features": list(drop_features),
            "variant": variant,
        },
        models_dir / ckpt_name,
    )

    metric_rows: list[dict[str, Any]] = []
    per_family_rows: list[dict[str, Any]] = []
    preds_by_split: dict[str, np.ndarray] = {}

    for sp in ("val", "test", "test_large"):
        m_raw, m_clip, y_clip, infer_sec = _predict_split(
            model, eval_loaders[sp], meta_dfs[sp], device, target_mode=target_mode
        )
        preds_by_split[sp] = y_clip
        n_g = len(meta_dfs[sp])
        metric_rows.append(
            {
                "split": sp,
                "model": f"GIN+VN ({target_mode})",
                "variant": variant,
                "dropped_features": dropped_str,
                "seed": seed,
                "n_graphs": n_g,
                "inference_total_sec": infer_sec,
                "inference_ms_per_graph": (infer_sec / n_g) * 1000.0,
                "inference_timing_scope": "forward_pass_only_excludes_node_feature_extraction",
                "mae_raw": m_raw["mae"],
                "r2_raw": m_raw["r2"],
                "mape_raw_pct": m_raw["mape_pct"],
                **m_clip,
            }
        )

        sp_df = meta_dfs[sp].copy()
        sp_df["y_pred"] = y_clip
        for fam, grp in sp_df.groupby("family"):
            fam_m = compute_regression_metrics(
                grp["lambda2"].to_numpy(dtype=float),
                grp["y_pred"].to_numpy(dtype=float),
            )
            per_family_rows.append(
                {
                    "split": sp,
                    "family": fam,
                    "n_graphs": len(grp),
                    "model": f"GIN+VN ({target_mode})",
                    "variant": variant,
                    "dropped_features": dropped_str,
                    "seed": seed,
                    **fam_m,
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    per_family_df = pd.DataFrame(per_family_rows)
    prefix = f"gnn_{run_tag}" if run_tag else "step7_gnn"
    metrics_df.to_csv(results_dir / f"{prefix}_metrics.csv", index=False)
    per_family_df.to_csv(results_dir / f"{prefix}_per_family.csv", index=False)

    # Side-by-side comparison vs XGBoost from Step 4 if available
    if tabular_summary_path.exists():
        tab_df = pd.read_csv(tabular_summary_path)
        xgb_rows = tab_df[tab_df["model"] == "XGBoost"].copy()
        comp_rows = []
        for sp in ("val", "test", "test_large"):
            g_row = metrics_df[metrics_df["split"] == sp].iloc[0]
            comp_rows.append(
                {
                    "split": sp,
                    "model": f"GIN+VN ({target_mode})",
                    "mae": g_row["mae"],
                    "rmse": g_row["rmse"],
                    "r2": g_row["r2"],
                    "mape_pct": g_row["mape_pct"],
                    "mdape_pct": g_row["mdape_pct"],
                    "spearman": g_row["spearman"],
                    "log_rmse": g_row["log_rmse"],
                }
            )
            x_sub = xgb_rows[xgb_rows["split"] == sp]
            if not x_sub.empty:
                x_row = x_sub.iloc[0]
                comp_rows.append(
                    {
                        "split": sp,
                        "model": f"XGBoost ({x_row['target_mode']})",
                        "mae": x_row["mae_clipped"],
                        "rmse": x_row["rmse_clipped"],
                        "r2": x_row["r2_clipped"],
                        "mape_pct": x_row["mape_clipped_pct"],
                        "mdape_pct": x_row["mdape_clipped_pct"],
                        "spearman": x_row["spearman_clipped"],
                        "log_rmse": x_row["log_rmse_clipped"],
                    }
                )
        comp_df = pd.DataFrame(comp_rows)
        comp_df.to_csv(results_dir / "step7_gnn_vs_xgboost.csv", index=False)
        print("\n=== GNN (GIN+VN) vs. XGBoost Comparison ===")
        print(comp_df.round(4).to_string(index=False))

    print("\n=== GIN+VN Metrics & Inference Time ===")
    print(metrics_df.round(4).to_string(index=False))
    return {"metrics": metrics_df, "per_family": per_family_df}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Step 7 GIN+VirtualNode on Colab.")
    parser.add_argument("--pkl-path", type=Path, default=Path("data/graphs_gnn.pkl"))
    parser.add_argument("--tabular-summary", type=Path, default=Path("results/step4_clipping_and_test_summary.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--target-mode", type=str, default="log_lambda2", choices=["log_lambda2", "ratio_delta"])
    parser.add_argument("--loss", type=str, default="huber", choices=["huber", "mse"])
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--patience", type=int, default=28)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--drop-feature",
        dest="drop_features",
        action="append",
        default=[],
        choices=list(NODE_FEATURE_NAMES),
        help="Drop one or more node features (repeatable, e.g. --drop-feature is_articulation).",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Optional suffix for checkpoint/CSV outputs so multi-seed runs do not overwrite.",
    )
    parser.add_argument(
        "--aggregate-dir",
        type=Path,
        default=None,
        help="Aggregate existing gnn_*_metrics.csv / gnn_*_per_family.csv files and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.aggregate_dir is not None:
        out = aggregate_gnn_run_dir(args.aggregate_dir, out_dir=args.results_dir)
        print("=== Aggregated GNN Multi-Seed Summary ===")
        print(out["overall_summary"].round(4).to_string(index=False))
        return
    train_and_evaluate_gnn(
        pkl_path=args.pkl_path,
        tabular_summary_path=args.tabular_summary,
        results_dir=args.results_dir,
        models_dir=args.models_dir,
        target_mode=args.target_mode,
        loss_name=args.loss,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        drop_features=tuple(args.drop_features),
        run_tag=args.run_tag,
    )


if __name__ == "__main__":
    main()
