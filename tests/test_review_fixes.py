"""Unit tests covering review-mandated scripts and fixes."""

from __future__ import annotations

import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from diag_lollipop_louvain import (
    count_single_community_graphs,
    diagnose_graph_louvain,
    identify_lollipop_tail,
)
from eval_extra_tables import compute_real_world_bootstrap_ci
from eval_speedup_fair import (
    TOPOLOGIES,
    build_graph,
    select_best_exact_solver,
    solve_dense,
    solve_lanczos,
)
from eval_splits import bootstrap_ci, make_stratified_split
from make_readme_table import (
    METRIC_DIRECTIONS,
    build_readme_table,
    find_best_row_indices,
    render_markdown_table,
)
from src.gnn_utils import (
    aggregate_gnn_multiseed_runs,
    preprocess_node_features_by_name,
    resolve_kept_node_features,
)


class TestReadmeTableBolding(unittest.TestCase):
    """Verify automatic column bolding logic (min for errors, max for R2/Spearman)."""

    def test_min_and_max_bolding_and_ties(self) -> None:
        records = [
            {
                "label": "ModelA",
                "target": "`log_lambda2`",
                "mae": 0.12,
                "rmse": 0.25,
                "r2": 0.997,
                "mape_pct": 11.0,
                "mdape_pct": 6.5,
                "spearman": 0.998,
                "log_rmse": 0.15,
            },
            {
                "label": "ModelB",
                "target": "`log_lambda2`",
                "mae": 0.14,
                "rmse": 0.30,
                "r2": 0.995,
                "mape_pct": 10.0,
                "mdape_pct": 6.5,  # tie with ModelA
                "spearman": 0.999,
                "log_rmse": 0.14,
            },
        ]
        winners = find_best_row_indices(records, METRIC_DIRECTIONS)
        self.assertEqual(winners["mae"], {0})
        self.assertEqual(winners["rmse"], {0})
        self.assertEqual(winners["r2"], {0})
        self.assertEqual(winners["mape_pct"], {1})
        self.assertEqual(winners["mdape_pct"], {0, 1})
        self.assertEqual(winners["spearman"], {1})
        self.assertEqual(winners["log_rmse"], {1})

        md = render_markdown_table(records)
        self.assertIn("**0.1200**", md)
        self.assertIn("**0.9970**", md)
        self.assertIn("**10.00%**", md)
        self.assertEqual(md.count("**6.50%**"), 2)

    def test_real_results_table_bolds_correct_winners(self) -> None:
        md, records = build_readme_table(Path("results"))
        self.assertEqual(len(records), 9)  # Fiedler, Mohar, DummyMean + 6 multiseed rows
        winners = find_best_row_indices(records, METRIC_DIRECTIONS)
        # Verify MLP is NOT the MAE/RMSE/R2 winner on 5-seed test summary
        mlp_idx = [i for i, r in enumerate(records) if r["label"].startswith("`MLP`")][0]
        self.assertNotIn(mlp_idx, winners["mae"])
        self.assertNotIn(mlp_idx, winners["rmse"])
        self.assertNotIn(mlp_idx, winners["r2"])
        self.assertIn("RandomForest", md)


class TestFairSpeedup(unittest.TestCase):
    """Verify Lanczos solver accuracy and exact-solver accuracy filter."""

    def test_lanczos_agrees_with_dense_eigvalsh(self) -> None:
        for topo in TOPOLOGIES:
            g = build_graph(topo, 40, seed=42)
            L = nx.laplacian_matrix(g, weight=None).astype(float).tocsr()
            ref = solve_dense(L, g)
            got = solve_lanczos(L, g)
            rel_err = abs(got - ref) / ref
            with self.subTest(topology=topo):
                self.assertLess(rel_err, 1e-5)

    def test_accuracy_filter_excludes_inaccurate_fast_solver(self) -> None:
        row = pd.Series(
            {
                "dense_eigvalsh_sec": 0.50,
                "dense_eigvalsh_relerr": 0.0,
                "lanczos_cI_minus_L_sec": 0.001,  # fastest, but inaccurate!
                "lanczos_cI_minus_L_relerr": 0.05,
                "shift_invert_eigsh_sec": 0.08,
                "shift_invert_eigsh_relerr": 1e-9,
                "tracemin_lu_sec": 0.12,
                "tracemin_lu_relerr": np.inf,
            }
        )
        solvers = ("dense_eigvalsh", "shift_invert_eigsh", "tracemin_lu", "lanczos_cI_minus_L")
        best_name, best_sec = select_best_exact_solver(row, solvers, accuracy_tol=1e-3)
        self.assertEqual(best_name, "shift_invert_eigsh")
        self.assertAlmostEqual(best_sec, 0.08)

        # If all solvers fail accuracy filter -> ("none", nan)
        bad = pd.Series({"dense_eigvalsh_sec": 0.1, "dense_eigvalsh_relerr": 0.1})
        name_none, sec_none = select_best_exact_solver(bad, ("dense_eigvalsh",), accuracy_tol=1e-3)
        self.assertEqual(name_none, "none")
        self.assertTrue(np.isnan(sec_none))


class TestLollipopLouvainDiagnostic(unittest.TestCase):
    """Verify dead-branch check on features.csv and synthetic lollipop diagnosis."""

    def test_single_community_fallback_unused_in_dataset(self) -> None:
        n_single, n_total = count_single_community_graphs(Path("data/features.csv"))
        self.assertEqual(n_total, 6750)
        self.assertEqual(n_single, 0)

    def test_synthetic_lollipop_tail_cut(self) -> None:
        g = nx.lollipop_graph(20, 6)
        tail, bridges, dense = identify_lollipop_tail(g)
        self.assertEqual(len(dense), 20)
        self.assertEqual(len(tail), 6)
        self.assertTrue(len(bridges) >= 6)
        summary, comm_rows = diagnose_graph_louvain(g, graph_id=0, seed=42)
        # True tail volume = 2*5 + 1 = 11, cut = 1 -> 1/11
        self.assertAlmostEqual(summary["true_tail_conductance"], 1.0 / 11.0, places=6)
        self.assertEqual(sum(r["comm_size"] for r in comm_rows), g.number_of_nodes())


class TestSplitsAndBootstrap(unittest.TestCase):
    """Verify stratified multi-split determinism and bootstrap CI helper."""

    def test_stratified_split_preserves_family_counts(self) -> None:
        rows = []
        for fam in ("A", "B", "C"):
            for i in range(20):
                rows.append({"graph_id": f"{fam}_{i}", "family": fam, "split": "train"})
        df = pd.DataFrame(rows)
        s1 = make_stratified_split(df, seed=101)
        s2 = make_stratified_split(df, seed=101)
        s3 = make_stratified_split(df, seed=202)
        self.assertTrue((s1["split"] == s2["split"]).all())
        self.assertFalse((s1["split"] == s3["split"]).all())
        for fam in ("A", "B", "C"):
            counts = s1[s1["family"] == fam]["split"].value_counts().to_dict()
            self.assertEqual(counts, {"train": 14, "val": 3, "test": 3})

    def test_bootstrap_ci_bounds(self) -> None:
        lo, hi = bootstrap_ci(np.array([5.0, 5.0, 5.0]), n_boot=500, seed=42)
        self.assertAlmostEqual(lo, 5.0)
        self.assertAlmostEqual(hi, 5.0)
        lo2, hi2 = bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0, 10.0]), n_boot=2000, seed=42)
        self.assertLessEqual(lo2, np.mean([1, 2, 3, 4, 10]))
        self.assertGreaterEqual(hi2, np.mean([1, 2, 3, 4, 10]))

    def test_real_world_ci_helper_runs(self) -> None:
        rw_df = pd.read_csv("results/step5_real_world_predictions.csv")
        ci_df = compute_real_world_bootstrap_ci(rw_df, n_boot=500, seed=42)
        self.assertEqual(len(ci_df), 6)
        self.assertTrue((ci_df["mape_ci95_lo"] <= ci_df["mape_pct"]).all())
        self.assertTrue((ci_df["mape_pct"] <= ci_df["mape_ci95_hi"]).all())


class TestGnnUtils(unittest.TestCase):
    """Verify GNN feature dropping and multi-seed aggregation without needing torch."""

    def test_drop_feature_and_log1p_by_name(self) -> None:
        kept_names, kept_idx = resolve_kept_node_features(["is_articulation"])
        self.assertEqual(kept_names, ["degree", "degree_norm", "clustering", "kcore"])
        self.assertEqual(kept_idx, [0, 1, 2, 3])

        # Drop degree (index 0) and confirm kcore (originally index 3, now index 2) gets log1p
        kept2, idx2 = resolve_kept_node_features(["degree", "is_articulation"])
        self.assertEqual(kept2, ["degree_norm", "clustering", "kcore"])
        raw_x = np.array([[10.0, 0.5, 0.2, 3.0, 1.0]], dtype=np.float32)
        proc = preprocess_node_features_by_name(raw_x, kept_names=kept2, kept_indices=idx2)
        self.assertEqual(proc.shape, (1, 3))
        self.assertAlmostEqual(float(proc[0, 0]), 0.5, places=6)  # degree_norm untouched
        self.assertAlmostEqual(float(proc[0, 1]), 0.2, places=6)  # clustering untouched
        self.assertAlmostEqual(float(proc[0, 2]), float(np.log1p(3.0)), places=6)  # kcore log1p

        with self.assertRaises(ValueError):
            resolve_kept_node_features(["nonexistent_feature"])

    def test_aggregate_gnn_multiseed_runs(self) -> None:
        base = {
            "mae": 0.1,
            "rmse": 0.2,
            "r2": 0.99,
            "mape_pct": 10.0,
            "mdape_pct": 7.0,
            "spearman": 0.99,
            "log_rmse": 0.15,
        }
        overall = pd.DataFrame(
            [
                {"variant": "full", "split": "test", "model": "GIN+VN", "dropped_features": "none", "seed": 42, **base},
                {"variant": "full", "split": "test", "model": "GIN+VN", "dropped_features": "none", "seed": 43, **{**base, "mape_pct": 12.0}},
            ]
        )
        per_fam = pd.DataFrame(
            [
                {"variant": "full", "split": "test", "family": "Bottleneck", "model": "GIN+VN", "dropped_features": "none", "seed": 42, **base},
                {"variant": "full", "split": "test", "family": "Bottleneck", "model": "GIN+VN", "dropped_features": "none", "seed": 43, **{**base, "mape_pct": 14.0}},
            ]
        )
        o_sum, f_sum = aggregate_gnn_multiseed_runs(per_fam, overall)
        self.assertEqual(int(o_sum.iloc[0]["n_seeds"]), 2)
        self.assertAlmostEqual(float(o_sum.iloc[0]["mape_pct_mean"]), 11.0)
        self.assertAlmostEqual(float(o_sum.iloc[0]["mape_pct_std"]), float(np.std([10.0, 12.0], ddof=1)))
        self.assertAlmostEqual(float(f_sum.iloc[0]["mape_pct_mean"]), 12.0)


class TestLofoNoLeakage(unittest.TestCase):
    """Guarantee held-out family never enters train, val, or hyperparameter tuning in LOFO."""

    @staticmethod
    def _make_synthetic_df() -> pd.DataFrame:
        from src.features import FEATURE_COLUMNS

        rng = np.random.default_rng(42)
        rows = []
        for fam_idx, fam in enumerate(("FamA", "FamB", "FamC")):
            for split, count in (("train", 12), ("val", 6), ("test", 5)):
                for i in range(count):
                    rec = {col: float(rng.uniform(1.0, 5.0)) for col in FEATURE_COLUMNS}
                    rec["n_nodes"] = float(25 + i + fam_idx * 3)
                    rec["deg_min"] = 2.0
                    rec["approx_radius"] = 3.0
                    rec["bound_fiedler_upper"] = (rec["n_nodes"] / (rec["n_nodes"] - 1.0)) * 2.0
                    rec["bound_mohar_lower_safe"] = 4.0 / (rec["n_nodes"] * 6.0)
                    rec["lambda2"] = float(0.2 + 0.1 * fam_idx + rng.uniform(0.05, 0.4))
                    rec["family"] = fam
                    rec["split"] = split
                    rows.append(rec)
        return pd.DataFrame(rows)

    def test_heldout_family_never_in_train_val_or_tuning(self) -> None:
        import inspect
        from unittest.mock import patch

        import eval_multidim
        from src.models import fit_tabular_model

        sig = inspect.signature(eval_multidim.run_lofo_evaluation)
        self.assertNotIn("tuning_df", sig.parameters)

        df = self._make_synthetic_df()
        all_fams = {"FamA", "FamB", "FamC"}
        seen_calls: list[tuple[str, str, set[str], set[str]]] = []

        def spy_tuner(model_name, target_mode, train_df, val_df, seed):
            tr_fams = set(train_df["family"].unique())
            va_fams = set(val_df["family"].unique())
            seen_calls.append((model_name, target_mode, tr_fams, va_fams))
            est = fit_tabular_model(
                model_name, {"alpha": 1.0}, train_df, target_mode=target_mode, seed=seed
            )
            return {
                "model_name": model_name,
                "target_mode": target_mode,
                "params": {"alpha": 1.0},
                "estimator": est,
            }

        with patch.object(eval_multidim, "_select_best_config_for_pair", side_effect=spy_tuner):
            out = eval_multidim.run_lofo_evaluation(
                df,
                seed=42,
                families=("FamA", "FamB", "FamC"),
                lofo_models=("Ridge",),
            )

        self.assertEqual(len(seen_calls), 3)
        self.assertEqual(len(out), 3)
        self.assertTrue(out["tuned_without_heldout"].all())
        for (_, row), (m_name, t_mode, tr_fams, va_fams) in zip(out.iterrows(), seen_calls):
            held = str(row["held_out_family"])
            self.assertEqual(m_name, "Ridge")
            self.assertEqual(t_mode, "log_lambda2")
            self.assertNotIn(held, tr_fams)
            self.assertNotIn(held, va_fams)
            self.assertEqual(tr_fams, all_fams - {held})
            self.assertEqual(va_fams, all_fams - {held})

    def test_real_tuner_end_to_end_ridge_only(self) -> None:
        import eval_multidim

        df = self._make_synthetic_df()
        out = eval_multidim.run_lofo_evaluation(
            df,
            seed=42,
            families=("FamA",),
            lofo_models=("Ridge",),
        )
        self.assertEqual(len(out), 1)
        self.assertTrue(bool(out.iloc[0]["tuned_without_heldout"]))
        self.assertIn("alpha", str(out.iloc[0]["best_params"]))


if __name__ == "__main__":
    unittest.main()
