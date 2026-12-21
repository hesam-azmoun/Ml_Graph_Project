"""Step 5b (fair version): runtime of the spectrum-free ML pipeline vs. well-tuned exact solvers.

Why this file exists
--------------------
The original ``eval_speedup.py`` compared the ML pipeline only against dense ``eigvalsh``,
shift-invert ``eigsh`` and NetworkX ``tracemin_lu`` and ran every point once.  A plain Lanczos
iteration on ``c*I - L`` (ARPACK, no factorisation) is usually orders of magnitude faster on
sparse graphs, and shift-invert is very fast on tree-like / grid-like graphs.  A speed-up claim
is only meaningful against the *best* exact solver, so this script:

* adds a Lanczos solver on ``c*I - L``;
* checks the accuracy of every solver against a reference and only lets a solver count as
  "best exact" if its relative error is below ``--accuracy-tol``;
* repeats every measurement ``--reps`` times and reports the median (and min / max);
* covers easy (BA, WS, ER) *and* hard, small-gap topologies (tree, path, grid, two-blocks);
* reports the ML time as ``features + prediction`` (prediction only when a model bundle is given,
  otherwise the feature time alone is a *lower bound* on the ML time).

Usage (from the repository root)::

    python eval_speedup_fair.py --sizes 300 1000 2000 3000 5000 --reps 5 \
        --bundle-path models/tabular_models_bundle.pkl

Run it on a quiet machine and report the CPU model / number of BLAS threads next to the results.
"""

from __future__ import annotations

import argparse
import os
import pickle
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import eigvalsh
from scipy.sparse.linalg import ArpackError, eigsh
from threadpoolctl import threadpool_info

from src.features import (
    FEATURE_COLUMNS,
    _compute_clustering_and_transitivity,
    extract_tabular_features,
)
from src.spectral import DEFAULT_SEED, prepare_simple_connected_graph

TOPOLOGIES = ("BA_m4", "WS_k8", "ER_sparse", "random_tree", "grid_2d", "path", "two_BA_one_bridge")
SOLVERS = ("dense_eigvalsh", "shift_invert_eigsh", "tracemin_lu", "lanczos_cI_minus_L")


def build_graph(topology: str, n: int, seed: int) -> nx.Graph:
    """Build a connected benchmark graph with about ``n`` nodes."""
    if topology == "BA_m4":
        g = nx.barabasi_albert_graph(n, 4, seed=seed)
    elif topology == "WS_k8":
        g = nx.connected_watts_strogatz_graph(n, 8, 0.15, tries=60, seed=seed)
    elif topology == "ER_sparse":
        p = min(0.25, max(0.01, 2.2 * np.log(n) / n))
        g = nx.fast_gnp_random_graph(n, p, seed=seed)
    elif topology == "random_tree":
        maker = getattr(nx, "random_labeled_tree", None) or nx.random_tree
        g = maker(n, seed=seed)
    elif topology == "grid_2d":
        side = max(2, int(round(np.sqrt(n))))
        g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(side, side))
    elif topology == "path":
        g = nx.path_graph(n)
    elif topology == "two_BA_one_bridge":
        half = max(10, n // 2)
        g = nx.disjoint_union(
            nx.barabasi_albert_graph(half, 3, seed=seed),
            nx.barabasi_albert_graph(half, 3, seed=seed + 1),
        )
        g.add_edge(0, half)
    else:
        raise ValueError(f"Unknown topology: {topology}")
    return prepare_simple_connected_graph(g, relabel=True)


# --------------------------------------------------------------------------------------------
# Exact solvers (each returns lambda2)
# --------------------------------------------------------------------------------------------
def solve_dense(L: sp.csr_matrix, g: nx.Graph) -> float:
    return float(eigvalsh(L.toarray())[1])


def solve_shift_invert(L: sp.csr_matrix, g: nx.Graph) -> float:
    w = eigsh(L.tocsc(), k=2, sigma=-1e-7, which="LM", return_eigenvectors=False)
    return float(np.sort(np.real(w))[1])


def solve_tracemin(L: sp.csr_matrix, g: nx.Graph) -> float:
    return float(nx.algebraic_connectivity(g, weight=None, method="tracemin_lu", seed=DEFAULT_SEED))


def solve_lanczos(L: sp.csr_matrix, g: nx.Graph) -> float:
    n = L.shape[0]
    lmax = 2.0 * float(L.diagonal().max())  # Gershgorin bound >= lambda_max(L)
    m = sp.identity(n, format="csr") * lmax - L
    w = eigsh(m, k=2, which="LA", tol=1e-8, return_eigenvectors=False)
    return float(lmax - np.sort(np.real(w))[0])  # smaller of the two top eigenvalues <-> lambda2


SOLVER_FUNCS: dict[str, Callable[[sp.csr_matrix, nx.Graph], float]] = {
    "dense_eigvalsh": solve_dense,
    "shift_invert_eigsh": solve_shift_invert,
    "tracemin_lu": solve_tracemin,
    "lanczos_cI_minus_L": solve_lanczos,
}


def timed(fn: Callable[[], float]) -> tuple[float, float]:
    """Return ``(value, seconds)``; value is NaN and seconds is inf if the solver fails."""
    start = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            val = fn()
    except (ArpackError, RuntimeError, nx.NetworkXError, MemoryError):
        return float("nan"), float("inf")
    return val, time.perf_counter() - start


# --------------------------------------------------------------------------------------------
# ML timing helper (only used when a model bundle is supplied)
# --------------------------------------------------------------------------------------------
def load_bundle(path: Path | None):
    if path is None or not path.exists():
        return None
    with path.open("rb") as fh:
        return pickle.load(fh)  # your own file produced by train_tabular.py


def predict_time(bundle, model_name: str, feats: dict[str, float]) -> float:
    """Seconds for vector assembly + prediction + target inverse + bound clipping."""
    from src.bounds import clip_predictions_to_bounds
    from src.models import inverse_transform_target

    entry = bundle["models"][model_name]
    est, target_mode = entry["estimator"], entry["target_mode"]
    start = time.perf_counter()
    row = pd.DataFrame([feats])
    x = row[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    y = est.predict(x)
    y = inverse_transform_target(y, np.array([feats["deg_min"]], dtype=float), target_mode)
    clip_predictions_to_bounds(y, row)
    return time.perf_counter() - start


# --------------------------------------------------------------------------------------------
def select_best_exact_solver(
    row: pd.Series,
    solvers: tuple[str, ...],
    accuracy_tol: float,
) -> tuple[str, float]:
    """Return ``(solver_name, median_seconds)`` for fastest solver passing ``accuracy_tol``."""
    cands = {
        s: float(row[f"{s}_sec"])
        for s in solvers
        if np.isfinite(row[f"{s}_sec"])
        and np.isfinite(row[f"{s}_relerr"])
        and float(row[f"{s}_relerr"]) <= accuracy_tol
    }
    if not cands:
        return "none", float("nan")
    best = min(cands, key=cands.get)
    return best, float(cands[best])


def extract_gnn_node_features_only_sec(g: nx.Graph) -> float:
    """Measure CPU wall-clock time to compute ONLY the 5 GNN node features."""
    start = time.perf_counter()
    nodelist = list(g.nodes())
    degrees = np.array([g.degree(u) for u in nodelist], dtype=float)
    _ = degrees / float(max(1, len(nodelist) - 1))
    _compute_clustering_and_transitivity(g, nodelist, degrees)
    nx.core_number(g)
    _ = set(nx.articulation_points(g))
    return time.perf_counter() - start


def get_system_env_info() -> dict[str, Any]:
    """Capture CPU model, core count, and BLAS threading metadata."""
    blas_threads = []
    for info in threadpool_info():
        if info.get("user_api") == "blas":
            blas_threads.append(f"{info.get('internal_api')}:{info.get('num_threads')}")
    return {
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "blas_threads": ";".join(blas_threads) if blas_threads else "unknown",
    }


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    bundle = load_bundle(args.bundle_path)
    if bundle is None:
        print("[info] no model bundle -> ML time = feature extraction only (a LOWER bound).")

    rows: list[dict] = []
    for n in args.sizes:
        for topo in args.topologies:
            g = build_graph(topo, n, args.seed + n)
            L = nx.laplacian_matrix(g, weight=None).astype(float).tocsr()
            n_act = g.number_of_nodes()

            # reference value for accuracy checks (dense for small n, shift-invert otherwise)
            ref_fn = solve_dense if n_act <= args.dense_max else solve_shift_invert
            ref, _ = timed(lambda: ref_fn(L, g))

            # warm-up (not recorded)
            for name in args.solvers:
                if name == "dense_eigvalsh" and n_act > args.dense_max:
                    continue
                timed(lambda f=SOLVER_FUNCS[name]: f(L, g))

            for rep in range(args.reps):
                rec: dict = {"n_target": n, "n": n_act, "m": g.number_of_edges(),
                             "topology": topo, "rep": rep, "lambda2_ref": ref}
                for name in args.solvers:
                    if name == "dense_eigvalsh" and n_act > args.dense_max:
                        rec[f"{name}_sec"], rec[f"{name}_relerr"] = np.nan, np.nan
                        continue
                    val, sec = timed(lambda f=SOLVER_FUNCS[name]: f(L, g))
                    rec[f"{name}_sec"] = sec
                    rec[f"{name}_relerr"] = abs(val - ref) / ref if np.isfinite(val) else np.inf
                t0 = time.perf_counter()
                feats = extract_tabular_features(g, seed=DEFAULT_SEED)
                rec["feature_sec"] = time.perf_counter() - t0
                rec["predict_sec"] = (
                    predict_time(bundle, args.model, feats) if bundle is not None else 0.0
                )
                rec["ml_total_sec"] = rec["feature_sec"] + rec["predict_sec"]
                rec["gnn_node_feat_sec"] = extract_gnn_node_features_only_sec(g)
                rows.append(rec)
            print(f"[done] n={n_act:5d} {topo}", flush=True)

    raw = pd.DataFrame(rows)

    # ---- summary: median over repetitions -------------------------------------------------
    keys = ["n_target", "topology"]
    sec_cols = [f"{s}_sec" for s in args.solvers] + [
        "feature_sec",
        "predict_sec",
        "ml_total_sec",
        "gnn_node_feat_sec",
    ]
    err_cols = [f"{s}_relerr" for s in args.solvers]
    med = raw.groupby(keys, as_index=False)[sec_cols + err_cols + ["n", "m"]].median()
    spread = raw.groupby(keys)["ml_total_sec"].agg(ml_min="min", ml_max="max").reset_index()
    summary = med.merge(spread, on=keys)

    be = summary.apply(
        lambda r: select_best_exact_solver(r, args.solvers, args.accuracy_tol),
        axis=1,
        result_type="expand",
    )
    summary["best_exact_solver"], summary["best_exact_sec"] = be[0], be[1]
    summary["speedup_vs_best_exact"] = summary["best_exact_sec"] / summary["ml_total_sec"]
    return raw, summary


def plot(summary: pd.DataFrame, solvers: tuple[str, ...], out_path: Path) -> None:
    topos = list(summary["topology"].unique())
    fig, axes = plt.subplots(2, (len(topos) + 1) // 2, figsize=(4.2 * ((len(topos) + 1) // 2), 7.6),
                             squeeze=False)
    colors = {"dense_eigvalsh": "#c53030", "shift_invert_eigsh": "#dd6b20",
              "tracemin_lu": "#805ad5", "lanczos_cI_minus_L": "#2f855a"}
    for ax, topo in zip(axes.ravel(), topos):
        d = summary[summary["topology"] == topo].sort_values("n")
        for s in solvers:
            ax.plot(d["n"], d[f"{s}_sec"], "o-", ms=3, color=colors.get(s), label=s)
        ax.plot(d["n"], d["ml_total_sec"], "D-", ms=4, lw=2.2, color="#2b6cb0", label="ML (features+predict)")
        if "gnn_node_feat_sec" in d.columns:
            ax.plot(d["n"], d["gnn_node_feat_sec"], "^--", ms=3, lw=1.3, color="#319795", label="GNN 5 node feats (CPU)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(topo, fontsize=10)
        ax.set_xlabel("n"); ax.set_ylabel("median seconds"); ax.grid(True, which="both", alpha=0.3)
    for ax in axes.ravel()[len(topos):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=6.6)
    fig.suptitle("ML pipeline vs exact solvers (lower is better)", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fair runtime benchmark (ML vs best exact solver).")
    p.add_argument("--sizes", type=int, nargs="+", default=[300, 1000, 2000, 3000, 5000])
    p.add_argument("--topologies", nargs="+", default=list(TOPOLOGIES), choices=TOPOLOGIES)
    p.add_argument("--solvers", nargs="+", default=list(SOLVERS), choices=SOLVERS)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--dense-max", type=int, default=3000, help="skip dense eigvalsh above this n")
    p.add_argument("--accuracy-tol", type=float, default=1e-3,
                   help="a solver only counts as 'best exact' if its relative error is below this")
    p.add_argument("--bundle-path", type=Path, default=Path("models/tabular_models_bundle.pkl"))
    p.add_argument("--model", default="XGBoost")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--figures-dir", type=Path, default=Path("figures"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.solvers = tuple(args.solvers)
    raw, summary = run(args)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    env_info = get_system_env_info()
    env_info["accuracy_tol"] = args.accuracy_tol
    env_info["reps"] = args.reps
    env_info["model"] = args.model
    pd.DataFrame([env_info]).to_csv(args.results_dir / "step5_speedup_fair_env.csv", index=False)
    print(f"[env] {env_info}")
    raw.to_csv(args.results_dir / "step5_speedup_fair_raw.csv", index=False)
    summary.to_csv(args.results_dir / "step5_speedup_fair_summary.csv", index=False)
    plot(summary, args.solvers, args.figures_dir / "step5_speedup_fair.png")
    cols = ["topology", "n", "ml_total_sec", "best_exact_solver", "best_exact_sec", "speedup_vs_best_exact"]
    print(summary[cols].round(4).to_string(index=False))
    print("\nspeedup_vs_best_exact > 1 means the ML pipeline is faster than the best exact solver.")


if __name__ == "__main__":
    main()
