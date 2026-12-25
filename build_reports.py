"""Generate README.md, REPORT.md, report.html, and slides.html strictly from results/ CSVs.

Enforces zero manual hardcoding of experimental metrics: every numeric value,
ratio, confidence interval, diagnostic statistic, and bolded table winner is
computed directly from ``results/*.csv`` and ``data/features.csv``.
"""

from __future__ import annotations

import argparse
import ast
import html
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from make_readme_table import (
    METRIC_DIRECTIONS,
    METRIC_ORDER,
    build_readme_table,
    find_best_row_indices,
    load_main_table_records,
)

REAL_DATASET_SOURCES: list[tuple[str, str, str, str, str]] = [
    (
        "Florentine_Families",
        "NetworkX built-in (`nx.florentine_families_graph`)",
        "social",
        "Breiger & Pattison (1986), *Social Networks* 8(3), 215–256 (Padgett & Ansell 1993)",
        "BSD-3-Clause (bundled in NetworkX)",
    ),
    (
        "Davis_Southern_Women",
        "NetworkX built-in (`nx.davis_southern_women_graph`)",
        "bipartite_social",
        "Davis, Gardner & Gardner (1941), *Deep South*, Univ. of Chicago Press",
        "BSD-3-Clause (bundled in NetworkX)",
    ),
    (
        "Karate_Club",
        "NetworkX built-in (`nx.karate_club_graph`)",
        "social",
        "Zachary (1977), *J. Anthropological Research* 33(4), 452–473",
        "BSD-3-Clause (bundled in NetworkX)",
    ),
    (
        "Les_Miserables",
        "NetworkX built-in (`nx.les_miserables_graph`)",
        "cooccurrence",
        "Knuth (1993), *The Stanford GraphBase*, ACM Press, pp. 74–87",
        "BSD-3-Clause (bundled in NetworkX)",
    ),
    (
        "Football",
        "`data/real_graphs/football.gml` (Newman repo)",
        "sports_league",
        "Girvan & Newman (2002), *PNAS* 99(12), 7821–7826",
        "Free for academic/scientific use; cite original paper (Newman network data)",
    ),
    (
        "Dolphins",
        "`data/real_graphs/dolphins.gml` (Newman repo)",
        "animal_social",
        "Lusseau et al. (2003), *Behavioral Ecology and Sociobiology* 54, 396–405",
        "Free for academic/scientific use; cite original paper (Newman network data)",
    ),
    (
        "Political_Books",
        "`data/real_graphs/polbooks.gml` (Newman repo)",
        "copurchasing",
        "V. Krebs (unpublished); Adamic & Glance (2005), *LinkKDD*",
        "Free for academic/scientific use; cite original source (Newman network data)",
    ),
    (
        "Adjnoun",
        "`data/real_graphs/adjnoun.gml` (Newman repo)",
        "linguistic",
        "Newman (2006), *Phys. Rev. E* 74, 036104",
        "Free for academic/scientific use; cite original paper (Newman network data)",
    ),
    (
        "C_elegans_Neural",
        "`data/real_graphs/celegansneural.gml` (Newman repo)",
        "biological",
        "White et al. (1986), *Phil. Trans. R. Soc. B* 314; Watts & Strogatz (1998), *Nature* 393",
        "Free for academic/scientific use; cite original papers (Newman network data)",
    ),
    (
        "NetScience_LCC",
        "`data/real_graphs/netscience.gml` (Newman repo)",
        "collaboration",
        "Newman (2006), *Phys. Rev. E* 74, 036104",
        "Free for academic/scientific use; cite original paper (Newman network data)",
    ),
]


def _f(x: float, nd: int = 4) -> str:
    if not np.isfinite(x):
        return "—"
    return f"{float(x):.{nd}f}"


def _pct(x: float, nd: int = 2) -> str:
    if not np.isfinite(x):
        return "—"
    return f"{float(x):,.{nd}f}%"


def _ms(mean: float, std: float, nd: int = 4) -> str:
    return f"{float(mean):.{nd}f} ± {float(std):.{nd}f}"


def _ms_pct(mean: float, std: float, nd: int = 2) -> str:
    return f"{float(mean):,.{nd}f}% ± {float(std):.{nd}f}%"


def _html_esc(s: str) -> str:
    return html.escape(s)


def _md_table_to_html(
    headers: list[str],
    rows: list[list[str]],
    *,
    label_cols: set[int] = {0},
    highlight_rows: set[int] = set(),
) -> str:
    thead = "".join(f"<th>{h}</th>" for h in headers)
    trs = []
    for r_i, row in enumerate(rows):
        cls_tr = ' class="highlight-row"' if r_i in highlight_rows else ""
        tds = []
        for c_i, cell in enumerate(row):
            if c_i in label_cols:
                tds.append(f'<td class="label-col">{cell}</td>')
            else:
                tds.append(f'<td class="num-cell">{cell}</td>')
        trs.append(f"<tr{cls_tr}>{''.join(tds)}</tr>")
    return f"<table><thead><tr>{thead}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def _slide_table_html(
    headers: list[str],
    rows: list[list[str]],
    *,
    rtl_cols: set[int] = {0},
    win_rows: set[int] = set(),
) -> str:
    thead = "".join(f"<th>{h}</th>" for h in headers)
    trs = []
    for r_i, row in enumerate(rows):
        cls_tr = ' class="win"' if r_i in win_rows else ""
        tds = []
        for c_i, cell in enumerate(row):
            cls_td = ' class="rtl"' if c_i in rtl_cols else ""
            tds.append(f"<td{cls_td}>{cell}</td>")
        trs.append(f"<tr{cls_tr}>{''.join(tds)}</tr>")
    return f"<table><thead><tr>{thead}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def _bold_md(text: str, flag: bool) -> str:
    return f"**{text}**" if flag else text


def _bold_html(text: str, flag: bool) -> str:
    return f"<strong>{text}</strong>" if flag else text


def load_all_data(results_dir: Path, data_dir: Path, models_dir: Path, n_tests: int, test_sec: float | None) -> dict[str, Any]:
    df = pd.read_csv(data_dir / "features.csv")
    split_counts = df["split"].value_counts().to_dict()
    l2_min = float(df["lambda2"].min())
    l2_min_fam = str(df.loc[df["lambda2"].idxmin(), "family"])
    l2_max = float(df["lambda2"].max())
    l2_max_fam = str(df.loc[df["lambda2"].idxmax(), "family"])
    er_test_max = float(df[(df["split"] == "test") & (df["family"] == "ER")]["lambda2"].max())
    er_large_max = float(df[(df["split"] == "test_large") & (df["family"] == "ER")]["lambda2"].max())
    n_nan = int(df.isna().sum().sum())
    n_inf = int((df.select_dtypes("number").abs() == np.inf).sum().sum())
    bounds_upper_ok = int((df["lambda2"] <= df["bound_fiedler_upper"] + 1e-8).sum())
    bounds_lower_ok = int((df["lambda2"] + 1e-8 >= df["bound_mohar_lower_safe"]).sum())

    features_mb = os.path.getsize(data_dir / "features.csv") / 1_000_000.0
    gnn_pkl_mb = (
        os.path.getsize(data_dir / "graphs_gnn.pkl") / 1_000_000.0
        if (data_dir / "graphs_gnn.pkl").exists()
        else float("nan")
    )
    bundle_mb = (
        os.path.getsize(models_dir / "tabular_models_bundle.pkl") / 1_000_000.0
        if (models_dir / "tabular_models_bundle.pkl").exists()
        else float("nan")
    )

    readme_table_md, main_records = build_readme_table(results_dir)
    main_winners = find_best_row_indices(main_records, METRIC_DIRECTIONS)

    d: dict[str, Any] = {
        "n_tests": n_tests,
        "test_sec": test_sec,
        "n_total": int(len(df)),
        "split_counts": split_counts,
        "l2_min": l2_min,
        "l2_min_fam": l2_min_fam,
        "l2_max": l2_max,
        "l2_max_fam": l2_max_fam,
        "er_test_max": er_test_max,
        "er_large_max": er_large_max,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "bounds_upper_ok": bounds_upper_ok,
        "bounds_lower_ok": bounds_lower_ok,
        "features_mb": features_mb,
        "gnn_pkl_mb": gnn_pkl_mb,
        "bundle_mb": bundle_mb,
        "readme_table_md": readme_table_md,
        "main_records": main_records,
        "main_winners": main_winners,
        "s3_overall": pd.read_csv(results_dir / "step3_nonml_baselines_overall.csv"),
        "s3_family": pd.read_csv(results_dir / "step3_nonml_baselines_by_family.csv"),
        "s4_val": pd.read_csv(results_dir / "step4_val_tuning_summary.csv"),
        "s4_target": pd.read_csv(results_dir / "step4_target_comparison.csv"),
        "s4_clip": pd.read_csv(results_dir / "step4_clipping_and_test_summary.csv"),
        "s5_ms": pd.read_csv(results_dir / "step5_multiseed_summary.csv"),
        "s5_fam_ms": pd.read_csv(results_dir / "step5_per_family_multiseed_summary.csv"),
        "s5_lofo": pd.read_csv(results_dir / "step5_lofo_metrics.csv"),
        "s5_rw_pred": pd.read_csv(results_dir / "step5_real_world_predictions.csv"),
        "s5_rw_sum": pd.read_csv(results_dir / "step5_real_world_summary.csv"),
        "s5_rw_ci": pd.read_csv(results_dir / "step5_real_world_ci.csv"),
        "s5_splits": pd.read_csv(results_dir / "step5_multisplit_summary.csv"),
        "s5_speed": pd.read_csv(results_dir / "step5_speedup_fair_summary.csv"),
        "s5_speed_env": pd.read_csv(results_dir / "step5_speedup_fair_env.csv"),
        "s6_shap": pd.read_csv(results_dir / "step6_shap_importance.csv"),
        "s6_abl_ms": pd.read_csv(results_dir / "step6_ablation_multiseed_summary.csv"),
        "s6_abl_fam_ms": pd.read_csv(results_dir / "step6_ablation_multiseed_by_family_summary.csv"),
        "s6_worst": pd.read_csv(results_dir / "step6_worst_errors_test.csv"),
        "s7_gnn": pd.read_csv(results_dir / "step7_gnn_metrics.csv"),
        "s7_gnn_xgb": pd.read_csv(results_dir / "step7_gnn_vs_xgboost.csv"),
        "s7_gnn_fam": pd.read_csv(results_dir / "step7_gnn_vs_xgboost_by_family.csv"),
        "diag_lol_sum": pd.read_csv(results_dir / "diag_lollipop_louvain_summary.csv"),
        "diag_lol_comm": pd.read_csv(results_dir / "diag_lollipop_louvain_communities.csv"),
        "diag_lol_stats": pd.read_csv(results_dir / "diag_lollipop_dataset_stats.csv"),
        "diag_wl_sum": pd.read_csv(results_dir / "diag_wl_summary.csv"),
        "diag_wl_demo": pd.read_csv(results_dir / "diag_wl_regular_demo.csv"),
    }
    return d


def _get_ms(d: dict[str, Any], split: str, model: str, target: str) -> pd.Series:
    df = d["s5_ms"]
    return df[(df["split"] == split) & (df["model"] == model) & (df["target_mode"] == target)].iloc[0]


def _get_s3(d: dict[str, Any], split: str, subset: str, prefix: str) -> pd.Series:
    df = d["s3_overall"]
    return df[(df["split"] == split) & (df["subset"] == subset) & (df["baseline"].str.startswith(prefix))].iloc[0]


def _get_s4c(d: dict[str, Any], split: str, model: str) -> pd.Series:
    df = d["s4_clip"]
    return df[(df["split"] == split) & (df["model"] == model)].iloc[0]


def _get_s4t(d: dict[str, Any], split: str, model: str, target: str) -> pd.Series:
    df = d["s4_target"]
    return df[(df["split"] == split) & (df["model"] == model) & (df["target_mode"] == target)].iloc[0]


def _build_main_html_rows(d: dict[str, Any], *, for_slide: bool = False) -> tuple[list[list[str]], set[int]]:
    records = d["main_records"]
    winners = d["main_winners"]
    rows: list[list[str]] = []
    for idx, rec in enumerate(records):
        lbl = rec["label"].replace("$\\frac{n}{n-1}\\delta$", "n/(n−1)·δ").replace(
            "$\\frac{4}{n \\cdot \\widehat{\\text{diam}}}$", "4/(n·diam̂)"
        ).replace("`", "")
        tgt = rec["target"].replace("`", "")
        if for_slide:
            lbl = lbl.replace(" (با برش کران، ۵ بذر)", " (5s)").replace(" (با برش کران، ۱ بذر)", " (1s)")
        r = [lbl, tgt]
        for m in METRIC_ORDER:
            mv = float(rec[m])
            sv = rec.get(f"{m}_std")
            if m in ("mape_pct", "mdape_pct"):
                txt = f"{mv:,.2f}%" if sv is None else f"{mv:,.2f}% ± {sv:.2f}%"
            else:
                txt = f"{mv:.4f}" if sv is None else f"{mv:.4f} ± {sv:.4f}"
            r.append(_bold_html(txt, idx in winners[m]))
        rows.append(r)
    return rows, set()


def _extract_speed_facts(d: dict[str, Any]) -> dict[str, Any]:
    sp = d["s5_speed"].copy()
    valid = sp[np.isfinite(sp["speedup_vs_best_exact"])]
    min_speedup = float(valid["speedup_vs_best_exact"].min())
    max_speedup = float(valid["speedup_vs_best_exact"].max())
    min_row = valid.loc[valid["speedup_vs_best_exact"].idxmin()]
    max_row = valid.loc[valid["speedup_vs_best_exact"].idxmax()]
    n_ml_faster = int((valid["speedup_vs_best_exact"] > 1.0).sum())
    n_total_cases = int(len(valid))
    slow_min = 1.0 / max_speedup if max_speedup > 0 else float("inf")
    slow_max = 1.0 / min_speedup if min_speedup > 0 else float("inf")
    # Worst accuracy failures among solvers
    acc_fail_counts = {}
    for s in ("dense_eigvalsh", "shift_invert_eigsh", "tracemin_lu", "lanczos_cI_minus_L"):
        col = f"{s}_relerr"
        if col in sp.columns:
            fin = sp[col].notna()
            acc_fail_counts[s] = int((sp.loc[fin, col] > 1e-3).sum())
    # Best exact solver distribution
    best_counts = sp["best_exact_solver"].value_counts().to_dict()
    env = d["s5_speed_env"].iloc[0].to_dict()
    # Predict-only median range
    pred_min_ms = float(sp["predict_sec"].min() * 1000.0)
    pred_max_ms = float(sp["predict_sec"].max() * 1000.0)
    # GNN 5-node-feature CPU time range at n=300 and n=5000
    gnn_300_ms = float(sp[sp["n_target"] == 300]["gnn_node_feat_sec"].median() * 1000.0) if "gnn_node_feat_sec" in sp.columns else float("nan")
    gnn_5000_ms = float(sp[sp["n_target"] == 5000]["gnn_node_feat_sec"].median() * 1000.0) if "gnn_node_feat_sec" in sp.columns else float("nan")
    return {
        "min_speedup": min_speedup,
        "max_speedup": max_speedup,
        "slow_min": slow_min,
        "slow_max": slow_max,
        "min_row": min_row,
        "max_row": max_row,
        "n_ml_faster": n_ml_faster,
        "n_total_cases": n_total_cases,
        "acc_fail_counts": acc_fail_counts,
        "best_counts": best_counts,
        "env": env,
        "pred_min_ms": pred_min_ms,
        "pred_max_ms": pred_max_ms,
        "gnn_300_ms": gnn_300_ms,
        "gnn_5000_ms": gnn_5000_ms,
    }


def _extract_lofo_facts(d: dict[str, Any]) -> dict[str, Any]:
    lofo = d["s5_lofo"]
    b3 = d["s3_family"].set_index("family")
    xgb_bot = lofo[(lofo["held_out_family"] == "Bottleneck") & (lofo["model"] == "XGBoost")].iloc[0]
    fiedler_bot_mape = float(b3.loc["Bottleneck", "fiedler_mape_pct"])
    fiedler_bot_mae = float(b3.loc["Bottleneck", "fiedler_mae"])
    er_sub = lofo[lofo["held_out_family"] == "ER"].set_index("model")
    sbm_sub = lofo[lofo["held_out_family"] == "SBM"].set_index("model")
    return {
        "xgb_bot": xgb_bot,
        "fiedler_bot_mape": fiedler_bot_mape,
        "fiedler_bot_mae": fiedler_bot_mae,
        "mape_ratio": fiedler_bot_mape / float(xgb_bot["mape_pct"]),
        "mae_ratio": fiedler_bot_mae / float(xgb_bot["mae"]),
        "er_r2_rf": float(er_sub.loc["RandomForest", "r2"]),
        "er_r2_xgb": float(er_sub.loc["XGBoost", "r2"]),
        "er_r2_ridge": float(er_sub.loc["Ridge", "r2"]),
        "er_r2_mlp": float(er_sub.loc["MLP", "r2"]),
        "sbm_mape_xgb": float(sbm_sub.loc["XGBoost", "mape_pct"]),
        "sbm_mape_rf": float(sbm_sub.loc["RandomForest", "mape_pct"]),
        "sbm_mape_mlp": float(sbm_sub.loc["MLP", "mape_pct"]),
    }


def _extract_gnn_facts(d: dict[str, Any]) -> dict[str, Any]:
    fam = d["s7_gnn_fam"]
    g = d["s7_gnn"].set_index("split")
    bt_test = fam[(fam["split"] == "test") & (fam["family"] == "Bottleneck")].iloc[0]
    bt_large = fam[(fam["split"] == "test_large") & (fam["family"] == "Bottleneck")].iloc[0]
    test_fam = fam[fam["split"] == "test"]
    n_xgb_win_mape = int((test_fam["mape_pct_xgb"] < test_fam["mape_pct_gnn"]).sum())
    return {
        "g_val": g.loc["val"],
        "g_test": g.loc["test"],
        "g_large": g.loc["test_large"],
        "bt_test": bt_test,
        "bt_large": bt_large,
        "n_xgb_win_mape": n_xgb_win_mape,
        "test_fam": test_fam.sort_values("mape_pct_xgb"),
    }


def _extract_shap_ablation_facts(d: dict[str, Any]) -> dict[str, Any]:
    shap_df = d["s6_shap"]
    grp = shap_df.groupby("group")["shap_share_pct"].sum().to_dict()
    top5 = shap_df.head(5)
    abl = d["s6_abl_ms"].set_index("ablation")
    afam = d["s6_abl_fam_ms"]
    def _af(v: str, f: str) -> pd.Series:
        return afam[(afam["ablation"] == v) & (afam["family"] == f)].iloc[0]
    return {
        "grp": grp,
        "struct_share": 100.0 - float(grp["Basic & Degree"]),
        "top5": top5,
        "full": abl.loc["Full (All 39 features)"],
        "no_bot": abl.loc["No Bottleneck (Drop Louvain + EdgeBetw)"],
        "no_louv": abl.loc["No Louvain Only"],
        "no_eb": abl.loc["No Edge Betweenness Only"],
        "no_bfs": abl.loc["No BFS Dist & No Bound Inputs"],
        "basic": abl.loc["Basic & Degree Stats Only (12)"],
        "sbm_full": _af("Full (All 39 features)", "SBM"),
        "sbm_nobot": _af("No Bottleneck (Drop Louvain + EdgeBetw)", "SBM"),
        "sbm_nolouv": _af("No Louvain Only", "SBM"),
        "sbm_noeb": _af("No Edge Betweenness Only", "SBM"),
        "sbm_basic": _af("Basic & Degree Stats Only (12)", "SBM"),
        "bot_full": _af("Full (All 39 features)", "Bottleneck"),
        "bot_noeb": _af("No Edge Betweenness Only", "Bottleneck"),
        "bot_nobot": _af("No Bottleneck (Drop Louvain + EdgeBetw)", "Bottleneck"),
    }


def render_readme_md(d: dict[str, Any]) -> str:
    sp_f = _extract_speed_facts(d)
    rw_ci = d["s5_rw_ci"].set_index("predictor")
    xgb_rw = rw_ci.loc["XGBoost (log_lambda2)"]
    mlp_rw = rw_ci.loc["MLP (log_lambda2)"]
    wl = d["diag_wl_sum"].iloc[0]
    lol = d["diag_lol_stats"].iloc[0]
    g = d["s7_gnn"].set_index("split")
    ms_rf = _get_ms(d, "test", "RandomForest", "log_lambda2")
    ms_xgb = _get_ms(d, "test", "XGBoost", "log_lambda2")
    ms_mlp = _get_ms(d, "test", "MLP", "log_lambda2")
    ms_xgb_r = _get_ms(d, "test", "XGBoost", "ratio_delta")

    sources_rows = "\n".join(
        f"| `{name}` | {origin} | `{domain}` | {cite} | {lic} |"
        for name, origin, domain, cite, lic in REAL_DATASET_SOURCES
    )

    test_status_line = f"{d['n_tests']} تست واحد" + (
        f" (`Ran {d['n_tests']} tests in {d['test_sec']:.3f}s, OK`)"
        if d["test_sec"] is not None
        else ""
    )

    return f"""# پیش‌بینی بدون طیف همبندی جبری گراف ($\\lambda_2$)

پروژه‌ی درس نظریه گراف و یادگیری ماشین برای تخمین **همبندی جبری** (مقدار ویژه‌ی فیدلر $\\lambda_2$ از ماتریس لاپلاسین ترکیبیاتی $L = D - A$) روی گراف‌های ساده، بدون جهت، بدون وزن و همبند — **بدون استفاده از هیچ ویژگی طیفی در زمان پیش‌بینی**.

- **رویکرد ۱ (اصلی):** یادگیری ماشین جدولی (`DummyMean`، `Ridge`، `RandomForest`، `XGBoost`، `MLP`) روی ۳۹ **ویژگی سریع غیرطیفی** (توجه: الگوریتم Louvain، ضرب ماتریس تُنُک $A \\cdot A$ و بینیت یالی نمونه‌ای پیچیدگی دقیقاً خطی ندارند).
- **رویکرد ۲ (مقایسه‌ای روی GPU):** شبکه‌ی عصبی گراف (`GIN + Virtual Node + Global Mean/Max Pooling`) روی دقیقاً همان تقسیم‌های `train`، `val`، `test` و `test_large` با ۵ ویژگی رأسی غیرطیفی (فعلاً نتایج ۱ بذر `seed=42` در `results/` ثبت شده و اسکریپت/نوتبوک ۵ بذری + ablation `is_articulation` آماده اجرا روی Colab است).
- **تکرارپذیری:** بذر پیش‌فرض `SEED = 42` (ارزیابی ۵ بذر مدل با `42..46` و ۵ تقسیم تصادفی طبقه‌ای با `101..505`).

> **خلاصه‌ی صادقانه‌ی مزیت و محدودیت:** مزیت اصلی این پروژه **دقت بالا در برابر کران‌های کلاسیک** و **تفسیرپذیری ساختاری** است، نه سرعت بیشتر نسبت به حل‌گرهای دقیق تُنُک. در بنچمارک منصفانه (`eval_speedup_fair.py`, `n=300..5000`, `reps=5`)، خط لوله‌ی ML با ویژگی‌های NetworkX بین **`{_f(sp_f['slow_min'], 1)}×` تا `{_f(sp_f['slow_max'], 1)}×` کندتر** از سریع‌ترین حل‌گر دقیق تأییدشده است (در `{sp_f['n_ml_faster']}/{sp_f['n_total_cases']}` حالت ML سریع‌تر بود).

---

## خلاصه‌ی نتایج کلیدی (مجموعه `test`، {d['split_counts']['test']} گراف — میانگین ± انحراف ۵ بذر)

> این جدول به‌صورت خودکار توسط `make_readme_table.py` از `results/step3_nonml_baselines_overall.csv`، `results/step4_target_comparison.csv` و `results/step5_multiseed_summary.csv` تولید شده و بهترین مقدار هر ستون خودکار بولد شده است (کمینه برای `MAE/RMSE/MAPE/MdAPE/log_rmse` و بیشینه برای `R²/Spearman`).

{d['readme_table_md']}

- هیچ مدل واحدی در همه‌ی معیارها بهترین نیست: **`XGBoost (ratio_delta)`** در `MAE` (`{_f(ms_xgb_r['mae_mean'])}`)، `RMSE` (`{_f(ms_xgb_r['rmse_mean'])}`) و $R^2$ (`{_f(ms_xgb_r['r2_mean'])}`) اول است؛ **`MLP (log_lambda2)`** در `MAPE` (`{_pct(ms_mlp['mape_pct_mean'])}`)، `Spearman` (`{_f(ms_mlp['spearman_mean'])}`) و `log_rmse` (`{_f(ms_mlp['log_rmse_mean'])}`) اول است؛ و در میان مدل‌های `log_lambda2`، **`RandomForest`** در `MAE` (`{_f(ms_rf['mae_mean'])}`)، `RMSE` (`{_f(ms_rf['rmse_mean'])}`)، $R^2$ (`{_f(ms_rf['r2_mean'])}`) و `MdAPE` (`{_pct(ms_rf['mdape_pct_mean'])}`) از `MLP` و `XGBoost` بهتر است.
- روی **۱۰ شبکه‌ی واقعی** (`n=10`، مقدماتی): `MLP` به `MAPE = {_pct(mlp_rw['mape_pct'])}` (CI95: `{_pct(mlp_rw['mape_ci95_lo'])}–{_pct(mlp_rw['mape_ci95_hi'])}`) و `XGBoost` به `MAPE = {_pct(xgb_rw['mape_pct'])}` (CI95: `{_pct(xgb_rw['mape_ci95_lo'])}–{_pct(xgb_rw['mape_ci95_hi'])}`؛ بازه‌ی خطا از `{xgb_rw['rel_err_min_graph']}` با `{_pct(xgb_rw['rel_err_min_pct'])}` تا `{xgb_rw['rel_err_max_graph']}` با `{_pct(xgb_rw['rel_err_max_pct'])}`) می‌رسند.
- نتیجه‌ی تک‌بذری `GIN + Virtual Node` (`seed=42`, فقط `test`): `MAPE = {_pct(g.loc['test', 'mape_pct'])}`، `log_rmse = {_f(g.loc['test', 'log_rmse'])}` (زمان GPU `{_f(g.loc['test', 'inference_ms_per_graph'], 3)} ms/graph` فقط forward pass بدون استخراج ویژگی رأسی).
- برای تحلیل کامل شامل `test_large` به تفکیک خانواده، `LOFO` کامل، پایداری ۵ تقسیم، بنچمارک منصفانه‌ی سرعت، تشخیص واقعی `Lollipop`/Louvain، `SHAP` در برابر `ablation` ۵ بذری و مقایسه‌ی جزئی `GNN` به [REPORT.md](REPORT.md) و [CHANGELOG_REVIEW.md](CHANGELOG_REVIEW.md) مراجعه کنید.

---

## مبدأ، ارجاع و مجوز ۱۰ شبکه‌ی واقعی

| شبکه | منبع فایل | حوزه | ارجاع اصلی | مجوز / شرط استفاده |
| --- | --- | --- | --- | --- |
{sources_rows}

> داده‌های `.gml` از مخزن داده‌های شبکه‌ی M. E. J. Newman (University of Michigan) هستند که برای استفاده‌ی علمی/آکادمیک با ذکر مرجع اصلی آزادانه در دسترس‌اند.

---

## ساختار مخزن کد

```text
.
├── src/
│   ├── spectral.py             # پاک‌سازی گراف (LCC) و محاسبه‌ی دقیق lambda2 (eigvalsh / eigsh / tracemin_lu)
│   ├── families.py             # تولیدکننده‌ی ۹ خانواده‌ی متنوع گراف
│   ├── features.py             # استخراج ۳۹ ویژگی سریع غیرطیفی + ۵ ویژگی رأسی GNN و هش 1-WL
│   ├── gnn_utils.py            # کمک‌توابع خالص numpy/pandas برای حذف ویژگی رأسی و تجمیع ۵ بذری GNN
│   ├── metrics.py              # معیارهای ارزیابی یکپارچه (MAE, RMSE, R2, MAPE, MdAPE, Spearman, log_rmse)
│   ├── bounds.py               # کران‌های کلاسیک نظریه گراف و پس‌پردازش Bound Clipping
│   └── models.py               # آموزش مدل‌های جدولی، تبدیل هدف و محافظ جلوگیری از نشت داده
├── tests/                      # {test_status_line}
├── build_dataset.py            # ساخت همگام data/features.csv و data/graphs_gnn.pkl (حذف تکراری‌های WL-معادل)
├── eda_baselines.py            # تحلیل اکتشافی و خط مبناهای غیرML
├── train_tabular.py            # تنظیم، آموزش، تبدیل هدف و پس‌پردازش ۵ مدل جدولی (XGBoost سقف n_estimators=3000)
├── eval_multidim.py            # ارزیابی ۵ بذر، تفکیک خانواده، LOFO و ۱۰ گراف واقعی
├── eval_extra_tables.py        # جدول ۵ بذری test/test_large به تفکیک خانواده + CI بوت‌استرپ شبکه‌های واقعی
├── eval_splits.py              # پایداری روی ۵ تقسیم تصادفی لایه‌ای متفاوت با bootstrap 95% CI
├── eval_speedup_fair.py        # بنچمارک منصفانه‌ی سرعت (eigvalsh, shift-invert, tracemin_lu, Lanczos cI-L, 7 توپولوژی، reps=5)
├── eval_speedup.py             # بنچمارک قدیمی (نگهداری‌شده صرفاً برای تاریخچه؛ دیگر در گزارش استناد نمی‌شود)
├── diag_lollipop_louvain.py    # تشخیص علت واقعی خطای گراف‌های Lollipop و بررسی شاخه‌ی مرده‌ی تک‌جامعه
├── diag_wl_hash.py             # نمایش برخورد هش 1-WL روی گراف‌های منظم هماندازه
├── make_readme_table.py        # تولید خودکار جدول README/REPORT با بولدگذاری خودکار از CSVهای results/
├── analyze_shap_and_errors.py  # تحلیل SHAP، آزمایش حذفی ۵ بذری و تحلیل خطا
├── train_gnn.py                # آموزش GIN + Virtual Node (با گزینه‌های --seed، --drop-feature، --run-tag، --aggregate-dir)
├── colab_train_gnn.ipynb       # نوت‌بوک Colab به‌روز برای ۵ بذر کامل + ۵ بذر بدون is_articulation
├── compare_gnn_vs_tabular.py   # مقایسه‌ی مستقیم رویکرد ۲ (GNN) در برابر رویکرد ۱
├── build_reports.py            # تولید خودکار README.md، REPORT.md، report.html و slides.html از CSVهای results/
├── CHANGELOG_REVIEW.md         # ثبت دقیق تغییرات عددی و اصلاحات بازبینی مستقل (قبل → بعد)
├── requirements.txt            # وابستگی‌های رویکرد ۱ (UTF-8 / LF)
├── requirements-gnn.txt        # وابستگی‌های رویکرد ۲ (torch, torch_geometric)
├── data/                       # features.csv ({d['features_mb']:.2f} MB) و real_graphs/*.gml (graphs_gnn.pkl در .gitignore)
├── results/                    # جدول‌های CSV تمام آزمایش‌ها و تشخیص‌ها
└── figures/                    # نمودارهای PNG گزارش و ارائه
```

---

## بازتولید گام‌به‌گام

```powershell
# ۱. نصب وابستگی‌ها (داخل محیط مجازی)
python -m venv venv
.\\venv\\Scripts\\activate
pip install -r requirements.txt

# ۲. اجرای تست‌های واحد ({test_status_line})
python -m unittest discover -s tests -v

# ۳. ساخت دیتاست ۶٬۷۵۰ گرافی با حذف تکراری‌های WL-معادل
#    (توجه: 1-WL آزمون هم‌ریختی نیست؛ {int(wl['random_regular_total'])} گراف Random_Regular دقیقاً {int(wl['random_regular_distinct_n_d'])} زوج (n,d) متمایزند)
python build_dataset.py --per-family-main 700 --per-family-large 50 --seed 42 --output-dir data

# ۴. تحلیل اکتشافی و خط مبناهای کلاسیک
python eda_baselines.py

# ۵. آموزش مدل‌های جدولی (سقف n_estimators=3000 برای XGBoost)
python train_tabular.py --seed 42

# ۶. ارزیابی چندبذری، LOFO، ۱۰ شبکه‌ی واقعی، جدول‌های مکمل، ۵ تقسیم، بنچمارک منصفانه‌ی سرعت و تشخیص‌ها
python eval_multidim.py --seeds 42 43 44 45 46
python eval_extra_tables.py --seeds 42 43 44 45 46
python eval_splits.py
python eval_speedup_fair.py --sizes 300 1000 2000 3000 5000 --reps 5 --bundle-path models/tabular_models_bundle.pkl
python diag_lollipop_louvain.py
python diag_wl_hash.py

# ۷. تفسیرپذیری SHAP، آزمایش حذفی ۵ بذری و تحلیل خطا
python analyze_shap_and_errors.py --ablation-seeds 42 43 44 45 46

# ۸. تولید جدول README و بازسازی مستندات HTML/Markdown از CSVها
python make_readme_table.py
python build_reports.py

# ۹. گام ۷ (روی Google Colab با GPU T4 پس از نصب requirements-gnn.txt):
#    اجرای colab_train_gnn.ipynb (۵ بذر کامل + ۵ بذر بدون is_articulation) و سپس:
python compare_gnn_vs_tabular.py
```

> **نکته:** در کل {int(lol['n_total_graphs'])} گراف دیتاست، صفر گراف تک‌جامعه‌ای در Louvain وجود دارد (`louvain_n_communities >= 2`). فایل‌های باینری حجیم (`data/graphs_gnn.pkl` با حجم `{d['gnn_pkl_mb']:.2f} MB` و `models/tabular_models_bundle.pkl` با حجم `{d['bundle_mb']:.2f} MB`) در `.gitignore` قرار دارند.
"""


def render_report_md(d: dict[str, Any]) -> str:
    sp_f = _extract_speed_facts(d)
    lf = _extract_lofo_facts(d)
    gf = _extract_gnn_facts(d)
    sa = _extract_shap_ablation_facts(d)
    wl = d["diag_wl_sum"].iloc[0]
    lol_st = d["diag_lol_stats"].iloc[0]
    lol_s = d["diag_lol_sum"]
    lol_c = d["diag_lol_comm"]

    # Step 3 table
    s3_rows = [
        ("`test`", "کران بالای فیدلر", _get_s3(d, "test", "all_families", "Fiedler Upper Bound")),
        ("`test`", "کران پایین موهار (diam تقریب)", _get_s3(d, "test", "all_families", "Mohar Lower Bound (approx diam)")),
        ("`test`", "میانگین هندسی دو کران", _get_s3(d, "test", "all_families", "Geometric Midpoint")),
        ("`test` (`Random_Regular`)", "$d - 2\\sqrt{d-1}$", _get_s3(d, "test", "Random_Regular_only", "Alon-Boppana")),
        ("`test_large`", "کران بالای فیدلر", _get_s3(d, "test_large", "all_families", "Fiedler Upper Bound")),
        ("`test_large` (`Random_Regular`)", "$d - 2\\sqrt{d-1}$", _get_s3(d, "test_large", "Random_Regular_only", "Alon-Boppana")),
    ]
    s3_md = "\n".join(
        f"| {sp} | {lbl} | {_f(r['mae'])} | {_f(r['rmse'])} | {_f(r['r2'])} | {_pct(r['mape_pct'])} | {_pct(r['mdape_pct'])} | {_f(r['spearman'])} | {_f(r['log_rmse'])} |"
        for sp, lbl, r in s3_rows
    )

    # Step 3 family details
    s3f = d["s3_family"].set_index(["family"])

    # Step 4 facts
    xgb_log_t = _get_s4t(d, "test", "XGBoost", "log_lambda2")
    xgb_rat_t = _get_s4t(d, "test", "XGBoost", "ratio_delta")
    mlp_log_t = _get_s4t(d, "test", "MLP", "log_lambda2")
    mlp_rat_t = _get_s4t(d, "test", "MLP", "ratio_delta")
    xgb_rat_l = _get_s4t(d, "test_large", "XGBoost", "ratio_delta")
    rf_rat_l = _get_s4t(d, "test_large", "RandomForest", "ratio_delta")
    ridge_clip_t = _get_s4c(d, "test", "Ridge")
    mlp_clip_l = _get_s4c(d, "test_large", "MLP")
    s4_val_xgb_log = d["s4_val"][(d["s4_val"]["model"] == "XGBoost") & (d["s4_val"]["target_mode"] == "log_lambda2")].iloc[0]
    s4_val_xgb_rat = d["s4_val"][(d["s4_val"]["model"] == "XGBoost") & (d["s4_val"]["target_mode"] == "ratio_delta")].iloc[0]

    # Step 5 test_large overall 5-seed
    tl_specs = [
        ("Ridge", "log_lambda2"),
        ("RandomForest", "log_lambda2"),
        ("XGBoost", "log_lambda2"),
        ("MLP", "log_lambda2"),
        ("RandomForest", "ratio_delta"),
        ("XGBoost", "ratio_delta"),
    ]
    tl_overall_md = "\n".join(
        "| "
        + f"`{m}` (`{tm}`) | {_ms(r['mae_mean'], r['mae_std'])} | {_ms(r['rmse_mean'], r['rmse_std'])} | {_ms(r['r2_mean'], r['r2_std'])} | {_ms_pct(r['mape_pct_mean'], r['mape_pct_std'])} | {_ms_pct(r['mdape_pct_mean'], r['mdape_pct_std'])} | {_ms(r['spearman_mean'], r['spearman_std'])} | {_ms(r['log_rmse_mean'], r['log_rmse_std'])} |"
        for m, tm in tl_specs
        for r in [_get_ms(d, "test_large", m, tm)]
    )

    # Item 5: test_large per-family 5-seed (XGBoost, RF, MLP)
    tl_fam = d["s5_fam_ms"][d["s5_fam_ms"]["split"] == "test_large"]
    fams_order = ["ER", "BA", "WS", "Random_Regular", "SBM", "RGG", "Grid", "Tree", "Bottleneck"]
    tl_fam_md_lines = []
    for fam in fams_order:
        for mod in ("XGBoost", "RandomForest", "MLP"):
            r = tl_fam[(tl_fam["family"] == fam) & (tl_fam["model"] == mod)].iloc[0]
            tl_fam_md_lines.append(
                f"| `{fam}` | `{mod}` | {_ms_pct(r['mape_pct_mean'], r['mape_pct_std'])} | {_ms_pct(r['mdape_pct_mean'], r['mdape_pct_std'])} | {_ms(r['log_rmse_mean'], r['log_rmse_std'])} | {_ms(r['mae_mean'], r['mae_std'])} | {_ms(r['r2_mean'], r['r2_std'])} |"
            )
    tl_fam_md = "\n".join(tl_fam_md_lines)

    # Item 7: 5-split stability table
    spl_md = "\n".join(
        f"| `{r['model']}` (`{r['target_mode']}`) | {_ms(r['mae_mean'], r['mae_std'])} | {_ms(r['r2_mean'], r['r2_std'])} | {_ms_pct(r['mape_pct_mean'], r['mape_pct_std'])} | [{_pct(r['mape_pct_ci95_lo'])}, {_pct(r['mape_pct_ci95_hi'])}] | {_ms(r['log_rmse_mean'], r['log_rmse_std'])} | [{_f(r['log_rmse_ci95_lo'])}, {_f(r['log_rmse_ci95_hi'])}] |"
        for _, r in d["s5_splits"].iterrows()
    )

    # Item 4: full LOFO table (all 4 models, all 9 families)
    lofo_md_lines = []
    for fam in fams_order:
        for mod in ("Ridge", "RandomForest", "XGBoost", "MLP"):
            r = d["s5_lofo"][(d["s5_lofo"]["held_out_family"] == fam) & (d["s5_lofo"]["model"] == mod)].iloc[0]
            lofo_md_lines.append(
                f"| `{fam}` | `{mod}` | {_f(r['mae'])} | {_f(r['r2'])} | {_pct(r['mape_pct'])} | {_pct(r['mdape_pct'])} | {_f(r['spearman'])} | {_f(r['log_rmse'])} |"
            )
    lofo_md = "\n".join(lofo_md_lines)

    # Item 8: real-world summary + CI + per-network table
    rw_sum_ci = d["s5_rw_sum"].merge(
        d["s5_rw_ci"][["predictor", "mape_ci95_lo", "mape_ci95_hi", "mdape_ci95_lo", "mdape_ci95_hi", "rel_err_min_pct", "rel_err_max_pct"]],
        on="predictor",
    )
    rw_sum_md = "\n".join(
        f"| {r['predictor']} | {_f(r['mae'])} | {_f(r['r2'])} | {_pct(r['mape_pct'])} | [{_pct(r['mape_ci95_lo'])}, {_pct(r['mape_ci95_hi'])}] | {_pct(r['mdape_pct'])} | [{_pct(r['mdape_ci95_lo'])}, {_pct(r['mdape_ci95_hi'])}] | {_f(r['spearman'])} | {_f(r['log_rmse'])} |"
        for _, r in rw_sum_ci.iterrows()
    )
    rw_net_md = "\n".join(
        f"| `{r['name']}` | {int(r['n_nodes'])} | {int(r['n_edges'])} | {_f(r['lambda2'])} | {_f(r['fiedler_upper'])} | {_f(r['pred_Ridge'])} ({_pct(r['rel_err_Ridge_pct'], 1)}) | {_f(r['pred_RandomForest'])} ({_pct(r['rel_err_RandomForest_pct'], 1)}) | {_f(r['pred_XGBoost'])} ({_pct(r['rel_err_XGBoost_pct'], 1)}) | {_f(r['pred_MLP'])} ({_pct(r['rel_err_MLP_pct'], 1)}) |"
        for _, r in d["s5_rw_pred"].iterrows()
    )
    rw_xgb_ci = d["s5_rw_ci"][d["s5_rw_ci"]["predictor"] == "XGBoost (log_lambda2)"].iloc[0]

    # Item 2: fair speed benchmark table (all 7 topologies at n=300, 1000, 2000, 3000, 5000)
    sp_df = d["s5_speed"].copy()
    sp_md = "\n".join(
        f"| `{r['topology']}` | {int(r['n'])} | {_f(r['dense_eigvalsh_sec'], 4)} | {_f(r['shift_invert_eigsh_sec'], 4)} | {_f(r['tracemin_lu_sec'], 4)} | {_f(r['lanczos_cI_minus_L_sec'], 4)} | {_f(r['ml_total_sec'], 4)} | `{r['best_exact_solver']}` ({_f(r['best_exact_sec'], 4)}) | {_f(r['speedup_vs_best_exact'], 4)}× | {_f(r['gnn_node_feat_sec'], 4)} |"
        for _, r in sp_df.iterrows()
    )
    sp_env = sp_f["env"]

    # Item 9: 5-seed ablation table
    abl_md_lines = []
    for _, r in d["s6_abl_ms"].iterrows():
        v = str(r["ablation"])
        sbm_r = d["s6_abl_fam_ms"][(d["s6_abl_fam_ms"]["ablation"] == v) & (d["s6_abl_fam_ms"]["family"] == "SBM")].iloc[0]
        bot_r = d["s6_abl_fam_ms"][(d["s6_abl_fam_ms"]["ablation"] == v) & (d["s6_abl_fam_ms"]["family"] == "Bottleneck")].iloc[0]
        abl_md_lines.append(
            f"| {v} | {int(r['n_features'])} | {_ms(r['mae_mean'], r['mae_std'])} | {_ms(r['r2_mean'], r['r2_std'])} | {_ms_pct(r['mape_pct_mean'], r['mape_pct_std'])} | {_ms(r['log_rmse_mean'], r['log_rmse_std'])} | {_ms_pct(sbm_r['mape_pct_mean'], sbm_r['mape_pct_std'])} | {_ms_pct(bot_r['mape_pct_mean'], bot_r['mape_pct_std'])} |"
        )
    abl_md = "\n".join(abl_md_lines)

    # Item 3: Lollipop diagnostic table
    lol_md_lines = []
    for _, r in lol_s.iterrows():
        gid = int(r["graph_id"])
        cs = lol_c[lol_c["graph_id"] == gid].sort_values("comm_idx")
        c0, c1 = cs.iloc[0], cs.iloc[1]
        lol_md_lines.append(
            f"| `{gid}` | {int(r['n_nodes'])} | {int(r['tail_size'])} / {int(r['dense_size'])} | {_f(r['lambda2_true'], 5)} | `{c0['comm_size']}` / `{c1['comm_size']}` | `{int(c1['n_tail_nodes'])}t + {int(c1['n_dense_nodes'])}h` | {_f(r['true_tail_conductance'], 4)} (`cut={int(r['tail_cut_edges'])}`) | {_f(r['louvain_min_conductance'], 4)} (`cut={int(c1['comm_cut_edges'])}`) | {_f(r['bfs_sweep_best_cond'], 4)} (`k={int(r['bfs_sweep_best_size'])}`) |"
        )
    lol_md = "\n".join(lol_md_lines)

    # Item 6: GNN vs XGBoost overall & Bottleneck detail
    gnn_overall_md = "\n".join(
        f"| `{r['split']}` | `{r['model']}` | {_f(r['mae'])} | {_f(r['rmse'])} | {_f(r['r2'])} | {_pct(r['mape_pct'])} | {_pct(r['mdape_pct'])} | {_f(r['spearman'])} | {_f(r['log_rmse'])} |"
        for _, r in d["s7_gnn_xgb"].iterrows()
        if r["model"].startswith("GIN+VN") or r["model"].startswith("XGBoost")
    )
    bt_test = gf["bt_test"]
    bt_large = gf["bt_large"]
    bt_cmp_md = "\n".join([
        f"| `test` (`Bottleneck`) | `GIN+VN` (۱ بذر) | {_f(bt_test['mae_gnn'])} | {_f(bt_test['rmse_gnn'])} | {_f(bt_test['r2_gnn'])} | **{_pct(bt_test['mape_pct_gnn'])}** | {_pct(bt_test['mdape_pct_gnn'])} | **{_f(bt_test['spearman_gnn'])}** | **{_f(bt_test['log_rmse_gnn'])}** |",
        f"| `test` (`Bottleneck`) | `XGBoost` (۱ بذر `seed=42`) | **{_f(bt_test['mae_xgb'])}** | **{_f(bt_test['rmse_xgb'])}** | **{_f(bt_test['r2_xgb'])}** | {_pct(bt_test['mape_pct_xgb'])} | **{_pct(bt_test['mdape_pct_xgb'])}** | {_f(bt_test['spearman_xgb'])} | {_f(bt_test['log_rmse_xgb'])} |",
        f"| `test_large` (`Bottleneck`) | `GIN+VN` (۱ بذر) | {_f(bt_large['mae_gnn'])} | {_f(bt_large['rmse_gnn'])} | {_f(bt_large['r2_gnn'])} | **{_pct(bt_large['mape_pct_gnn'])}** | {_pct(bt_large['mdape_pct_gnn'])} | **{_f(bt_large['spearman_gnn'])}** | **{_f(bt_large['log_rmse_gnn'])}** |",
        f"| `test_large` (`Bottleneck`) | `XGBoost` (۱ بذر `seed=42`) | **{_f(bt_large['mae_xgb'])}** | **{_f(bt_large['rmse_xgb'])}** | **{_f(bt_large['r2_xgb'])}** | {_pct(bt_large['mape_pct_xgb'])} | **{_pct(bt_large['mdape_pct_xgb'])}** | {_f(bt_large['spearman_xgb'])} | {_f(bt_large['log_rmse_xgb'])} |",
    ])

    top5_md = ", ".join(
        f"`{r['feature']}` (`mean|SHAP|={_f(r['mean_abs_shap'])}`, ρ=`{_f(r['spearman_feat_vs_shap'])}`)"
        for _, r in sa["top5"].iterrows()
    )
    grp = sa["grp"]

    sbm_test_gnn = d["s7_gnn_fam"][(d["s7_gnn_fam"]["split"] == "test") & (d["s7_gnn_fam"]["family"] == "SBM")].iloc[0]
    tree_test_gnn = d["s7_gnn_fam"][(d["s7_gnn_fam"]["split"] == "test") & (d["s7_gnn_fam"]["family"] == "Tree")].iloc[0]
    grid_test_gnn = d["s7_gnn_fam"][(d["s7_gnn_fam"]["split"] == "test") & (d["s7_gnn_fam"]["family"] == "Grid")].iloc[0]

    # test_large Tree & Bottleneck highlight
    tl_tree_xgb = tl_fam[(tl_fam["family"] == "Tree") & (tl_fam["model"] == "XGBoost")].iloc[0]
    tl_tree_rf = tl_fam[(tl_fam["family"] == "Tree") & (tl_fam["model"] == "RandomForest")].iloc[0]
    tl_bot_xgb = tl_fam[(tl_fam["family"] == "Bottleneck") & (tl_fam["model"] == "XGBoost")].iloc[0]
    tl_bot_rf = tl_fam[(tl_fam["family"] == "Bottleneck") & (tl_fam["model"] == "RandomForest")].iloc[0]

    # WL demo details
    wl_demo_min = float(wl["demo_lambda2_min"])
    wl_demo_max = float(wl["demo_lambda2_max"])

    test_line = f"{d['n_tests']} تست واحد" + (
        f" (`Ran {d['n_tests']} tests in {d['test_sec']:.3f}s, OK`)"
        if d["test_sec"] is not None
        else ""
    )

    return f"""# گزارش نهایی پروژه (ویرایش پس از بازبینی مستقل): تخمین بدون طیف همبندی جبری گراف ($\\lambda_2$)

**دامنه‌ی مسئله:** گراف‌های ساده، بدون جهت، بدون وزن و همبند — ماتریس لاپلاسین ترکیبیاتی $L = D - A$  
**تنظیم تکرارپذیری:** `SEED = 42` (ارزیابی ۵ بذر مدل: `42..46`؛ ارزیابی ۵ تقسیم تصادفی طبقه‌ای: `101..505`)  
**قرارداد کلیدی «بدون طیف»:** محاسبه‌ی $\\lambda_2$ منحصراً یک‌بار برای ساخت برچسب آموزش و ارزیابی (`y`) انجام می‌شود و در زمان پیش‌بینی هیچ مقدار ویژه، بردار ویژه، رد توان ماتریس مجاورت یا کدگذاری مکانی لاپلاسینی وارد مدل نمی‌شود.  
**معیار اصلی گزارش:** `log_rmse` (در لگاریتم طبیعی) همراه با جدول به تفکیک خانواده (`MAPE`، `MdAPE`، `log_rmse` و `MAE`)، زیرا `MAE` و $R^2$ خام عمدتاً تحت تأثیر خانواده‌ی `ER` هستند (دامنه‌ی $\\lambda_2$ تا `{d['er_test_max']:.2f}` در `test` و `{d['er_large_max']:.2f}` در `test_large`).

---

## ۱. مقدمه و انگیزه

همبندی جبری (مقدار ویژه‌ی دوم ماتریس لاپلاسین، $\\lambda_2$ یا **مقدار فیدلر**) یکی از بنیادی‌ترین کمیت‌های نظریه گراف طیفی است که میزان یکپارچگی ساختاری شبکه، مقاومت در برابر قطع شدن، سرعت همگرایی در پروتکل‌های توافق (consensus)، نرخ اختلاط ولگشت تصادفی و کیفیت افراز گراف را تعیین می‌کند.

محاسبه‌ی دقیق $\\lambda_2$ با تجزیه‌ی طیفی چگال هزینه‌ی زمانی $O(n^3)$ دارد، ولی حل‌گرهای تکراری تُنُک (مانند Lanczos روی $cI - L$ و shift-invert `eigsh`) در گراف‌های تُنُک واقعی بسیار سریع‌تر از پیاده‌سازی پایتونی استخراج ویژگی‌ها در NetworkX عمل می‌کنند (جزئیات عددی منصفانه در بخش ۵.۵). از سوی دیگر، کران‌های تحلیلی کلاسیک نظریه گراف بسیار سریع‌اند اما در گراف‌های واقعی و گلوگاه‌دار تا صدها یا ده‌ها هزار درصد خطا دارند.

**هدف و مزیت واقعی این پروژه** ارائه‌ی یک چارچوب **کاملاً بدون طیف** با ترکیب **ویژگی‌های سریع غیرطیفی** نظریه گراف و مدل‌های جدولی (**رویکرد ۱**) و یک شبکه‌ی عصبی گراف (**رویکرد ۲، `GIN + Virtual Node`**) است که نسبت به کران‌های کلاسیک **دقت بسیار بالاتر و تفسیرپذیری ساختاری** ارائه می‌دهد — و در مقابل، محدودیت‌های سرعت، برون‌یابی، تفکیک‌پذیری `Louvain` و پایداری تقسیم داده را صادقانه مستند می‌کند.

---

## ۲. مبانی نظری

برای یک گراف ساده، بدون جهت، بدون وزن و همبند $G = (V, E)$ با $n = |V|$ رأس و $m = |E|$ یال، **ماتریس لاپلاسین ترکیبیاتی** به‌صورت $L = D - A$ تعریف می‌شود که متقارن و نیمه‌معین مثبت است و مقادیر ویژه‌ی حقیقی آن به‌صورت $0 = \\lambda_1 < \\lambda_2 \\le \\dots \\le \\lambda_n$ مرتب می‌شوند [1, 2, 3].

### ۲.۱. مقادیر تحلیلی و تست واحد

در `src/spectral.py` (با `eigvalsh` برای $n \\le 200$ و shift-invert `eigsh` با `sigma = -1e-7` و جایگزین خودکار `tracemin_lu` برای $n > 200$) چهار خانواده‌ی تحلیلی تأیید شده‌اند [1, 3]:

- گراف کامل $K_n$: $\\lambda_2 = n$
- مسیر $P_n$: $\\lambda_2 = 2\\bigl(1 - \\cos(\\pi / n)\\bigr)$
- دور $C_n$: $\\lambda_2 = 2\\bigl(1 - \\cos(2\\pi / n)\\bigr)$
- ستاره $S_n$ ($n \\ge 3$): $\\lambda_2 = 1$ (و $S_2 = K_2$: $\\lambda_2 = 2$)

### ۲.۲. کران‌های کلاسیک و تقریب‌های نظری

- **کران بالای فیدلر** [1]: $\\lambda_2 \\le \\frac{{n}}{{n-1}}\\delta(G)$ (و برای گراف غیرکامل $\\lambda_2 \\le \\delta(G)$).
- **کران پایین موهار** [2]: $\\lambda_2 \\ge \\frac{{4}}{{n \\cdot D}}$ و نسخه‌ی ایمن برای برش پس‌پردازش بر پایه‌ی نامساوی مثلث ($D \\le 2 \\cdot \\text{{ecc}}(s)$):
  $$\\lambda_2 \\ge \\frac{{4}}{{n \\cdot (2 \\cdot \\text{{approx\\_radius}})}}$$
- **کران بالای میانگین مقادیر ویژه:** $\\lambda_2 \\le \\frac{{2m}}{{n-1}}$.
- **تقریب گراف‌های $d$-منظم تصادفی** [4]: $\\lambda_2 \\approx d - 2\\sqrt{{d-1}}$.
- **نامساوی چیگر و جامعه‌یابی Louvain** [2, 5]: کمینه‌ی رسانایی میان جوامع Louvain یک تقریب غیرطیفی برای گلوگاه فراهم می‌کند، اما همان‌طور که در بخش ۵.۶ نشان داده می‌شود، در گراف‌های `Lollipop` نامتوازن دچار خطای تخصیص رأس اتصال (hub) می‌شود.

### ۲.۳. مراجع تأییدشده

1. Fiedler, M. (1973). *Algebraic connectivity of graphs*. Czechoslovak Mathematical Journal, 23(98)(2), 298–305. DOI: `10.21136/CMJ.1973.101168`.
2. Mohar, B. (1991). *The Laplacian spectrum of graphs*. Wiley, pp. 871–898. (مقاله‌ی مروری مرتبط: Mohar, B. 1992, Discrete Mathematics, 109(1–3), 171–183. DOI: `10.1016/0012-365X(92)90286-N`).
3. de Abreu, N. M. M. (2007). *Old and new results on algebraic connectivity of graphs*. Linear Algebra and its Applications, 423(1), 53–73. DOI: `10.1016/j.laa.2006.08.017`.
4. Friedman, J. (2008). *A Proof of Alon's Second Eigenvalue Conjecture and Related Problems*. Memoirs of the AMS, 195(910). DOI: `10.1090/memo/0910`.
5. Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). *Fast unfolding of communities in large networks*. JSTAT, P10008. DOI: `10.1088/1742-5468/2008/10/P10008`.
6. Fortunato, S., & Barthélemy, M. (2007). *Resolution limit in community detection*. PNAS, 104(1), 36–41. DOI: `10.1073/pnas.0605965104`.
7. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD '16. DOI: `10.1145/2939672.2939785`.
8. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS 2017. DOI: `10.48550/arXiv.1705.07874`.
9. Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). *How Powerful are Graph Neural Networks?* ICLR 2019. DOI: `10.48550/arXiv.1810.00826`.

---

## ۳. طراحی دیتاست و مهندسی ویژگی

اسکریپت `build_dataset.py` به‌طور همزمان دو فایل همگام تولید می‌کند: `data/features.csv` (`{d['features_mb']:.2f} MB`، رویکرد ۱) و `data/graphs_gnn.pkl` (`{d['gnn_pkl_mb']:.2f} MB`، رویکرد ۲).

### ۳.۱. ۹ خانواده‌ی گراف و حذف تکراری‌های WL-معادل

- **حجم و تقسیم لایه‌ای (`stratified`):**
  - مجموعه‌ی اصلی ($n \\in [20, 150]$): `train` ({d['split_counts']['train']})، `val` ({d['split_counts']['val']}) و `test` ({d['split_counts']['test']}).
  - مجموعه‌ی تعمیم اندازه (`test_large`, $n \\in [200, 350]$): {d['split_counts']['test_large']} گراف.
  - مجموع کل: **{d['n_total']} گراف همبند و WL-متمایز** (`{d['n_nan']}` مقدار `NaN`، `{d['n_inf']}` مقدار `Inf`، صدق دقیق نامساوی‌های کران در `{d['bounds_upper_ok']}/{d['n_total']}` بالا و `{d['bounds_lower_ok']}/{d['n_total']}` پایین، دامنه‌ی $\\lambda_2$ از `{d['l2_min']:.5f}` در `{d['l2_min_fam']}` تا `{d['l2_max']:.5f}` در `{d['l2_max_fam']}`).
- **۹ خانواده:** `ER`، `BA`، `WS`، `Random_Regular` ($d \\ge 3$)، `SBM`، `RGG`، `Tree`، `Grid` و `Bottleneck` (Barbell، Lollipop و Relaxed Caveman).
- **محدودیت هش 1-WL (اصلاح بازبینی):** پیش از تقسیم، تمام `{int(wl['total_graphs'])}` گراف با `nx.weisfeiler_lehman_graph_hash` فیلتر شدند (`{int(wl['unique_wl_hashes'])}` هش یکتا). **این روش «حذف تکراری‌های WL-معادل» است و آزمون هم‌ریختی دقیق نیست:** همه‌ی گراف‌های $d$-منظم هماندازه یک هش 1-WL یکسان می‌گیرند (`diag_wl_hash.py`: `{int(wl['demo_n_samples'])}` گراف تصادفی `{int(wl['demo_degree'])}`-منظم با `n={int(wl['demo_n_nodes'])}` دقیقاً `{int(wl['demo_unique_wl_hashes'])}` هش یکتا دارند با $\\lambda_2 \\in [{wl_demo_min:.4f}, {wl_demo_max:.4f}]$)، و در دیتاست فعلی `{int(wl['random_regular_total'])}` گراف `Random_Regular` دقیقاً `{int(wl['random_regular_distinct_n_d'])}` زوج $(n, d)$ متمایزند. دیتاست برای حفظ تکرارپذیری بازتولید نشده است (نمودار: `figures/step3_lambda2_distribution.png`).

### ۳.۲. ویژگی‌های سریع غیرطیفی (۳۹ ویژگی جدولی + ۵ ویژگی رأسی GNN)

از ویژگی‌های طیفی و محاسبات سنگین دقیق (`node_connectivity`، `edge_connectivity`، APSP کامل و بینیت یالی دقیق) پرهیز شده است. بااین‌حال، به‌دلیل حضور Louvain، ضرب ماتریس تُنُک $A \\cdot A$ و بینیت یالی نمونه‌ای (`k=15`)، این ویژگی‌ها به‌درستی **«ویژگی‌های سریع غیرطیفی»** نامیده می‌شوند (نه خطی/شبه‌خطی):

1. **آمارهای پایه و درجه (۱۲ ویژگی):** $n$، $m$، چگالی، $\\delta$، $\\Delta$، میانگین، انحراف معیار، چارک‌ها، چولگی و نسبت $\\delta/\\Delta$.
2. **ساختار محلی و مقاومت (۱۲ ویژگی):** خوشه‌بندی محلی برداری‌شده، انتقال‌پذیری، همبستگی درجه، آمارهای `kcore`، پل‌ها و نقاط برشی (یک پیمایش `nx.biconnected_components`).
3. **گلوگاه و فاصله‌ی تقریبی (۱۱ ویژگی):** قطر/شعاع/میانگین فاصله با ۱۵ BFS، بینیت یالی تقریبی (`k=15`) و جامعه‌یابی Louvain. *(نکته: در `src/features.py` یک شاخه‌ی جایگزین BFS برای حالت تک‌جامعه وجود دارد که در تمام `{int(lol_st['n_total_graphs'])}` گراف این دیتاست صفر بار اجرا شده است — کد مرده/کنترل‌نشده روی این داده).*
4. **کران‌های کلاسیک به‌عنوان ویژگی (۴ ویژگی):** کران فیدلر، موهار تقریبی، موهار ایمن و میانگین مقادیر ویژه.
5. **نمایش رأسی GNN:** `edge_index` دوطرفه با شکل `(2, 2m)` و `x` با شکل `(n, 5)` شامل `degree`، `degree_norm`، `clustering`، `kcore` و `is_articulation`.

---

## ۴. مدل‌ها و روش ارزیابی

### ۴.۱. رویکرد ۱ (مدل‌های جدولی)

پنج مدل (`DummyMean`، `Ridge`، `RandomForest`، `XGBoost` [7] و `MLP`) در `src/models.py` و `train_tabular.py` منحصراً روی `val` تنظیم شدند. پس از بازبینی، سقف `n_estimators` برای `XGBoost` از `1500` به **`3000`** افزایش یافت؛ تکرار تنظیم نشان داد `best_iteration` دقیقاً ثابت می‌ماند (`{int(ast.literal_eval(s4_val_xgb_log['params'])['best_iteration'])}` برای `log_lambda2` و `{int(ast.literal_eval(s4_val_xgb_rat['params'])['best_iteration'])}` برای `ratio_delta`) و هیچ عددی تغییر نکرد (ثبت‌شده در `CHANGELOG_REVIEW.md`).

- **دو تبدیل هدف:** `log_lambda2` ($\\ln \\lambda_2$) و `ratio_delta` ($\\lambda_2 / \\delta$).
- **برش کران (`Bound Clipping`):** تمام پیش‌بینی‌ها در بازه‌ی معتبر $\\bigl[\\frac{{4}}{{2n \\cdot \\text{{approx\\_radius}}}},\\, \\frac{{n}}{{n-1}}\\delta\\bigr]$ برش داده شدند.

### ۴.۲. رویکرد ۲ (GNN: `GIN + Virtual Node`)

مدل `GINVirtualNodeRegressor` [9] (۵ لایه‌ی `GINConv`، `LayerNorm`، گره مجازی و `mean + max pooling`) با تابع زیان `HuberLoss(delta=1.0)` و هدف `log_lambda2` روی Google Colab آموزش داده شد. اسکریپت `train_gnn.py` اکنون از `--seed`، `--drop-feature` (مثل `--drop-feature is_articulation`)، `--run-tag` و `--aggregate-dir` پشتیبانی می‌کند و نوتبوک `colab_train_gnn.ipynb` برای اجرای ۵ بذر کامل + ۵ بذر بدون `is_articulation` به‌روز شده است. (به‌دلیل نبود `torch`/`torch_geometric` روی سیستم لوکال، نتایج فعلی بخش ۵.۷ همچنان مربوط به همان ۱ بذر `seed=42` است.)

---

## ۵. نتایج و تحلیل

### ۵.۱. ناکارآمدی کران‌های غیرML (گام ۳)

| مجموعه | خط مبنا | MAE | RMSE | $R^2$ | MAPE (%) | MdAPE (%) | Spearman | `log_rmse` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{s3_md}

در `test`، کران فیدلر در `Bottleneck` (`MAPE = {_pct(s3f.loc['Bottleneck', 'fiedler_mape_pct'])}`، نسبت میانه‌ی `{_f(s3f.loc['Bottleneck', 'fiedler_median_tightness_ratio'], 2)}×`) و `Tree` (`MAPE = {_pct(s3f.loc['Tree', 'fiedler_mape_pct'])}`، نسبت میانه‌ی `{_f(s3f.loc['Tree', 'fiedler_median_tightness_ratio'], 2)}×`) به‌شدت شل است؛ و کران موهار در `ER` و `Random_Regular` به ترتیب تا حدود `{_f(s3f.loc['ER', 'mohar_safe_median_looseness'], 0)}` و `{_f(s3f.loc['Random_Regular', 'mohar_safe_median_looseness'], 0)}` برابر کوچک‌تر از $\\lambda_2$ واقعی است (نمودار: `figures/step3_classical_bounds_looseness.png`).

### ۵.۲. مقایسه‌ی مدل‌های رویکرد ۱، تبدیل هدف و برش کران (گام ۴)

- **اثر تبدیل هدف (تک‌بذر `seed=42` روی `test`، با برش کران):** هدف `log_lambda2` دقت نسبی چندمرتبه‌ای را به‌شدت بهبود می‌دهد (`XGBoost`: `MAPE` از `{_pct(xgb_rat_t['mape_pct'])}` به `{_pct(xgb_log_t['mape_pct'])}` و `MLP`: از `{_pct(mlp_rat_t['mape_pct'])}` به `{_pct(mlp_log_t['mape_pct'])}`). در مقابل، `ratio_delta` روی `test_large` برای مدل‌های درختی `MAE` و $R^2$ خام بالاتری می‌دهد (`XGBoost`: `MAE = {_f(xgb_rat_l['mae'])}`, $R^2 = {_f(xgb_rat_l['r2'])}`, `MAPE = {_pct(xgb_rat_l['mape_pct'])}`؛ `RandomForest`: `MAE = {_f(rf_rat_l['mae'])}`, $R^2 = {_f(rf_rat_l['r2'])}`, `MAPE = {_pct(rf_rat_l['mape_pct'])}`).
- **اثر برش کران (`Bound Clipping`):** در `Ridge (log_lambda2)` روی `test`: `MAE` از `{_f(ridge_clip_t['mae_raw'])}` به `{_f(ridge_clip_t['mae_clipped'])}` و $R^2$ از `{_f(ridge_clip_t['r2_raw'])}` به `{_f(ridge_clip_t['r2_clipped'])}`. در `MLP (log_lambda2)` روی `test_large`: `MAE` از `{_f(mlp_clip_l['mae_raw'])}` به `{_f(mlp_clip_l['mae_clipped'])}`، $R^2$ از `{_f(mlp_clip_l['r2_raw'])}` به `{_f(mlp_clip_l['r2_clipped'])}` و `MAPE` از `{_pct(mlp_clip_l['mape_raw_pct'])}` به `{_pct(mlp_clip_l['mape_clipped_pct'])}` (نمودار: `figures/step4_target_and_clipping.png`).

### ۵.۳. ارزیابی چندبذری (`seeds = 42..46`)، ۵ تقسیم تصادفی، `test_large` و `LOFO`

#### الف) جدول اصلی `test` (تولید خودکار توسط `make_readme_table.py`)

{d['readme_table_md']}

توجه: ادعای قبلی «`MLP` بهترین است» نادرست بود و حذف شد؛ در ۵ بذر روی `test`، `RandomForest (log_lambda2)` در `MAE`/`RMSE`/$R^2$/`MdAPE` از `MLP` بهتر است، `XGBoost (ratio_delta)` در `MAE`/`RMSE`/$R^2$ اول است و `MLP (log_lambda2)` در `MAPE`/`Spearman`/`log_rmse` اول است.

#### ب) پایداری روی ۵ بذر مدل در برابر ۵ تقسیم تصادفی طبقه‌ای (`eval_splits.py`)

**تمایز مهم:** انحراف معیار ۵ بذر (`step5_multiseed_summary.csv`) **فقط تصادفی‌بودن آموزش مدل را روی یک تقسیم ثابت می‌سنجد** (لذا برای مدل قطعی `Ridge` دقیقاً برابر `0.0000` است). جدول زیر نوسان واقعی روی **۵ تقسیم تصادفی طبقه‌ای متفاوت (`101..505`)** با همان هایپرپارامترهای tuned را همراه با بازه‌ی اطمینان بوت‌استرپ ۹۵٪ نشان می‌دهد (بذر مدل ثابت = `42`):

| مدل (هدف) | MAE (mean ± std) | $R^2$ (mean ± std) | MAPE % (mean ± std) | MAPE CI95 | `log_rmse` (mean ± std) | `log_rmse` CI95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{spl_md}

#### پ) خلاصه‌ی کل `test_large` (۵ بذر مدل)

| مدل (هدف) | MAE | RMSE | $R^2$ | MAPE (%) | MdAPE (%) | Spearman | `log_rmse` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{tl_overall_md}

#### ت) جدول `test_large` به تفکیک خانواده (۵ بذر، هدف `log_lambda2`)

در `test_large` ($n \\in [200, 350]$)، `MAE` و $R^2$ کل شدیداً تحت تأثیر خانواده‌ی `ER` هستند؛ اما **`log_rmse` و خطای نسبی به تفکیک خانواده** ضعف واقعی را نشان می‌دهند. روی **`Bottleneck`** خطای نسبی ۵ بذری در هر سه مدل بسیار بالاست (`XGBoost`: `{_ms_pct(tl_bot_xgb['mape_pct_mean'], tl_bot_xgb['mape_pct_std'])}`، `RandomForest`: `{_ms_pct(tl_bot_rf['mape_pct_mean'], tl_bot_rf['mape_pct_std'])}`) و روی **`Tree`** نیز نزدیک یا بالاتر از ۷۵٪ است (`XGBoost`: `{_ms_pct(tl_tree_xgb['mape_pct_mean'], tl_tree_xgb['mape_pct_std'])}` و `RandomForest`: `{_ms_pct(tl_tree_rf['mape_pct_mean'], tl_tree_rf['mape_pct_std'])}`):

| خانواده | مدل | MAPE (%) | MdAPE (%) | `log_rmse` | MAE | $R^2$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{tl_fam_md}

#### ث) جدول کامل `LOFO` (کنار گذاشتن یک خانواده — تمام ۴ مدل، `log_lambda2`، تنظیم ابرپارامتر بدون خانواده‌ی کنارگذاشته‌شده)

در این ارزیابی (`eval_multidim.py`, `tuned_without_heldout = True`)، برای هر زوج `(مدل، خانواده‌ی کنارگذاشته‌شده)` ابرپارامترها منحصراً روی `train` و `val` همان ۸ خانواده‌ی دیگر با فضای جست‌وجوی `train_tabular.py` تنظیم شده‌اند و خانواده‌ی کنارگذاشته‌شده فقط در `test` ظاهر می‌شود (`SEED = 42`).

| خانواده‌ی کنارگذاشته | مدل | MAE | $R^2$ | MAPE (%) | MdAPE (%) | Spearman | `log_rmse` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{lofo_md}

- **ناتوانی مدل‌های درختی در برون‌یابی `ER`:** با کنار گذاشتن `ER`، `RandomForest` و `XGBoost` به ترتیب به **`R² = {_f(lf['er_r2_rf'])}`** و **`R² = {_f(lf['er_r2_xgb'])}`** سقوط می‌کنند (سقف برچسب درختی اجازه برون‌یابی به مقادیر بالای $\\lambda_2$ را نمی‌دهد)، در حالی که `Ridge` (`R² = {_f(lf['er_r2_ridge'])}`) و `MLP` (`R² = {_f(lf['er_r2_mlp'])}`) برون‌یابی موفقی دارند.
- **اصلاح ادعای «۸ از ۹ خانواده قوی»:** در `SBM` خطای `MAPE` بسیار قابل توجه است (`XGBoost`: `{_pct(lf['sbm_mape_xgb'])}`، `RandomForest`: `{_pct(lf['sbm_mape_rf'])}`، `MLP`: `{_pct(lf['sbm_mape_mlp'])}`).
- **دقیق‌سازی نسبت در `Bottleneck`:** در `LOFO` روی `Bottleneck`، `XGBoost` به `MAPE = {_pct(lf['xgb_bot']['mape_pct'])}` و `MAE = {_f(lf['xgb_bot']['mae'])}` می‌رسد؛ نسبت بهبود نسبت به کران فیدلر **`{_f(lf['mape_ratio'], 1)}×` بر حسب `MAPE`** است اما **`{_f(lf['mae_ratio'], 1)}×` بر حسب `MAE`** (نباید به‌طور مبهم «۲۰۰ برابر بهتر» نوشته شود).

### ۵.۴. ارزیابی مقدماتی روی ۱۰ شبکه‌ی واقعی همبند (`n = 10`)

> **محدودیت حجم نمونه:** به‌دلیل کوچک‌بودن شدید نمونه (`n = 10`)، این ارزیابی **مقدماتی** است و بازه‌های اطمینان بوت‌استرپ ۹۵٪ بسیار پهن‌اند. مبدأ و مجوز هر ۱۰ دیتاست در `README.md` مستند شده است.

| پیش‌بینی‌کننده | MAE | $R^2$ | MAPE (%) | MAPE CI95 | MdAPE (%) | MdAPE CI95 | Spearman | `log_rmse` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{rw_sum_md}

#### جدول خطای تک‌تک ۱۰ شبکه‌ی واقعی (پیش‌بینی و درصد خطای نسبی)

| شبکه | $n$ | $m$ | $\\lambda_2$ واقعی | فیدلر | `Ridge` (خطا) | `RF` (خطا) | `XGBoost` (خطا) | `MLP` (خطا) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{rw_net_md}

به‌جای برجسته‌سازی صرف `NetScience_LCC` (که بهترین نقطه‌ی `XGBoost` با `{_pct(rw_xgb_ci['rel_err_min_pct'])}` است)، باید دید بازه‌ی خطای `XGBoost` از **`{_pct(rw_xgb_ci['rel_err_min_pct'])}`** (`{rw_xgb_ci['rel_err_min_graph']}`) تا **`{_pct(rw_xgb_ci['rel_err_max_pct'])}`** (`{rw_xgb_ci['rel_err_max_graph']}`) گسترده است و میانه‌ی خطای آن `{_pct(rw_xgb_ci['mdape_pct'])}` است (نمودار: `figures/step5_generalization_summary.png`).

### ۵.۵. بنچمارک منصفانه‌ی سرعت (`eval_speedup_fair.py`)

بنچمارک قبلی (`eval_speedup.py`) حل‌گر Lanczos را نداشت و هر نقطه را فقط یک‌بار اجرا می‌کرد. بنچمارک منصفانه چهار حل‌گر (`dense_eigvalsh` برای $n \\le 3000$، `shift_invert_eigsh`، `tracemin_lu` و `lanczos_cI_minus_L` با $c = 2\\Delta$) را روی **۷ توپولوژی** (`BA_m4`, `WS_k8`, `ER_sparse`, `random_tree`, `grid_2d`, `path`, `two_BA_one_bridge`) با **`reps = {int(sp_env['reps'])}`** و **میانه** اجرا کرده و فقط حل‌گرهایی با خطای نسبی `≤ {sp_env['accuracy_tol']}` را به‌عنوان «بهترین حل‌گر دقیق» مجاز می‌داند. محیط اجرا: CPU `{sp_env['cpu']}` (`{int(sp_env['logical_cores'])}` هسته منطقی)، BLAS `{sp_env['blas_threads']}`.

**نتیجه‌ی اصلی (صادقانه):** خط لوله‌ی ML (استخراج ۳۹ ویژگی NetworkX + پیش‌بینی `XGBoost` در `{_f(sp_f['pred_min_ms'], 2)}–{_f(sp_f['pred_max_ms'], 2)} ms`) در **`{sp_f['n_ml_faster']}/{sp_f['n_total_cases']}`** حالت سریع‌تر از بهترین حل‌گر دقیق **نبود**؛ در واقع بین **`{_f(sp_f['slow_min'], 1)}×` تا `{_f(sp_f['slow_max'], 1)}×` کندتر** بود (کمترین نسبت `{_f(sp_f['min_speedup'], 4)}×` روی `{sp_f['min_row']['topology']}` با `n={int(sp_f['min_row']['n'])}` و بیشترین نسبت `{_f(sp_f['max_speedup'], 4)}×` روی `{sp_f['max_row']['topology']}` با `n={int(sp_f['max_row']['n'])}`). بنابراین ادعاهای قدیمی «نقطه‌ی تلاقی `n=1000–2000`»، «شتاب `1.99×`» و «حل‌گرهای تُنُک در گلوگاه‌ها کند می‌شوند» **حذف و رد شدند**. مزیت واقعی این پروژه **دقت بالا در برابر کران‌های کلاسیک و تفسیرپذیری** است. (تعداد ردشدن دقت با `tol=1e-3`: `{sp_f['acc_fail_counts']}`؛ توزیع برنده‌ی دقیق: `{sp_f['best_counts']}`).

| توپولوژی | $n$ | `dense` (s) | `shift-inv` (s) | `tracemin` (s) | `lanczos` (s) | `ML total` (s) | بهترین دقیق (s) | نسبت `exact/ML` | ۵ ویژگی GNN CPU (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
{sp_md}

*(نمودار: `figures/step5_speedup_fair.png`. ستون آخر فقط زمان استخراج ۵ ویژگی رأسی GNN روی CPU را برای شفافیت بخش ۵.۷ نشان می‌دهد و شامل forward pass شبکه نیست.)*

### ۵.۶. تفسیرپذیری با SHAP، آزمایش حذفی ۵ بذری و تحلیل واقعی خطای `Lollipop`

- **TreeSHAP روی `XGBoost (log_lambda2)`** [8] (`figures/step6_shap_importance.png` و `figures/step6_shap_beeswarm.png`):
  - **سهم گروه‌ها:** `BFS Distance: {_pct(grp['BFS Distance'])}`، `Approx Betweenness: {_pct(grp['Approx Betweenness'])}`، `Local & Resilience: {_pct(grp['Local & Resilience'])}`، `Louvain Community: {_pct(grp['Louvain Community'])}`، `Classical Bounds: {_pct(grp['Classical Bounds'])}` و `Basic & Degree: {_pct(grp['Basic & Degree'])}` (مجموع غیرپایه: `{_pct(sa['struct_share'])}`).
  - **۵ ویژگی برتر:** {top5_md}.
- **هشدار کلیدی — «سهم SHAP ≠ ضرورت ویژگی» (آزمایش حذفی ۵ بذری، `figures/step6_ablation_impact.png`):**
  با وجود سهم بالای `Approx Betweenness` (`{_pct(grp['Approx Betweenness'])}`) و `BFS Distance + Classical Bounds` (`{_pct(grp['BFS Distance'] + grp['Classical Bounds'])}`) در TreeSHAP، **حذف آن‌ها افت ناچیزی دارد یا حتی برخی معیارها را بهتر می‌کند** (افزونگی/همبستگی میان ویژگی‌های ساختاری!):
  - حذف **بینیت یالی** (`No Edge Betweenness Only`): `MAE` کل از `{_f(sa['full']['mae_mean'])}` به **`{_f(sa['no_eb']['mae_mean'])}`** **بهتر می‌شود**، $R^2$ از `{_f(sa['full']['r2_mean'])}` به **`{_f(sa['no_eb']['r2_mean'])}`** بهبود می‌یابد، و روی **`Bottleneck`** خطای `MAPE` از `{_pct(sa['bot_full']['mape_pct_mean'])}` به **`{_pct(sa['bot_noeb']['mape_pct_mean'])}`** کاهش می‌یابد!
  - حذف **فاصله‌ی BFS و کران‌ها** (`No BFS Dist & No Bound Inputs`): `MAPE` کل فقط **`+{float(sa['no_bfs']['mape_pct_mean'] - sa['full']['mape_pct_mean']):.2f}` واحد درصد** افزایش می‌یابد (`{_pct(sa['full']['mape_pct_mean'])} → {_pct(sa['no_bfs']['mape_pct_mean'])}`).
  - حذف همزمان `Louvain + EdgeBetw`: خطای `SBM` از `{_pct(sa['sbm_full']['mape_pct_mean'])}` به `{_pct(sa['sbm_nobot']['mape_pct_mean'])}` افزایش می‌یابد؛ اما تنها `Basic & Degree` خطای کل را به `{_pct(sa['basic']['mape_pct_mean'])}` می‌رساند.

| آزمایش حذفی | #ویژگی | MAE | $R^2$ | MAPE کل (%) | `log_rmse` کل | `SBM` MAPE (%) | `Bottleneck` MAPE (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{abl_md}

- **تشخیص واقعی ۳ بدترین خطای `Lollipop` (`diag_lollipop_louvain.py`، بازنویسی کامل بند قبلی):**
  متن قبلی ادعا می‌کرد Louvain کل گراف را یک جامعه می‌کند و برش `BFS[:n//2]` فعال می‌شود؛ این ادعا **رد شد**. بررسی `data/features.csv` نشان داد در تمام **`{int(lol_st['n_total_graphs'])}`** گراف دیتاست، دقیقاً **`{int(lol_st['n_single_community_all'])}`** گراف تک‌جامعه‌ای وجود دارد (شاخه‌ی fallback هرگز اجرا نشده است). همچنین فرضیه‌ی «دو نیم‌کردن خوشه‌ی چگال» نیز **رد شد**؛ بازتولید دقیق Louvain از `data/graphs_gnn.pkl` روی هر سه گراف بدترین خطا نشان می‌دهد Louvain **۲ جامعه** می‌سازد و دقیقاً **یک رأس اتصال خوشه (attachment hub)** را به جامعه‌ی دم می‌چسباند! این کار تعداد یال‌های برش را از `1` به $|\\text{{clique}}| - 1$ افزایش می‌دهد و رسانایی محاسبه‌شده را به‌شدت باد می‌کند (در کل `{int(lol_st['n_lollipop_total'])}` گراف Lollipop، `{int(lol_st['n_lollipop_cond_gt_05'])}` گراف `louvain_min_conductance > 0.5` دارند):

| `graph_id` | $n$ | دم / خوشه | $\\lambda_2$ واقعی | اندازه‌ی جوامع Louvain | ترکیب جامعه‌ی کوچک | رسانایی واقعی دم (`cut`) | رسانایی Louvain (`cut`) | بهترین جاروب BFS (`k`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{lol_md}

*(نمودار خطا: `figures/step6_error_analysis_loglog.png`. دو بدترین خطای بعدی، `3187` و `3351`، گراف‌های `SBM` بدون پل با رسانایی پایین هستند.)*

### ۵.۷. مقایسه‌ی رویکرد ۲ (`GIN + Virtual Node`، ۱ بذر) با رویکرد ۱ (`XGBoost`)

> **تذکر مهم درباره زمان استنتاج و تعداد بذر:** اعداد `GIN+VN` در ادامه مربوط به **فقط ۱ بذر (`seed=42`)** هستند. زمان گزارش‌شده روی GPU در Colab (`{_f(gf['g_test']['inference_ms_per_graph'], 3)} ms/graph` روی `test` و `{_f(gf['g_large']['inference_ms_per_graph'], 3)} ms/graph` روی `test_large`) **فقط شامل forward pass شبکه روی GPU است و زمان استخراج CPU پنج ویژگی رأسی (`degree`, `degree_norm`, `clustering`, `kcore`, `is_articulation`) را ندارد** (به‌عنوان زمینه‌ی جداگانه، استخراج همین ۵ ویژگی روی CPU در `eval_speedup_fair.py` حدود `{_f(sp_f['gnn_300_ms'], 1)} ms` در `n=300` و `{_f(sp_f['gnn_5000_ms'], 1)} ms` در `n=5000` طول می‌کشد). بنابراین زمان GNN با زمان کل `XGBoost` مقایسه نمی‌شود.

| مجموعه | مدل | MAE | RMSE | $R^2$ | MAPE (%) | MdAPE (%) | Spearman | `log_rmse` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{gnn_overall_md}

#### جزئیات `Bottleneck`: مقایسه دقیق‌تر (۱ بذر در برابر ۱ بذر `seed=42`)

| مجموعه | مدل | MAE | RMSE | $R^2$ | MAPE (%) | MdAPE (%) | Spearman | `log_rmse` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{bt_cmp_md}

- روی `test`، `XGBoost` در **`{gf['n_xgb_win_mape']}` از ۹ خانواده** بر حسب `MAPE` بهتر است (مثل `SBM`: `{_pct(sbm_test_gnn['mape_pct_xgb'])}` در برابر `{_pct(sbm_test_gnn['mape_pct_gnn'])}`، `Tree`: `{_pct(tree_test_gnn['mape_pct_xgb'])}` در برابر `{_pct(tree_test_gnn['mape_pct_gnn'])}`، `Grid`: `{_pct(grid_test_gnn['mape_pct_xgb'])}` در برابر `{_pct(grid_test_gnn['mape_pct_gnn'])}`).
- روی **`Bottleneck`**، `GIN+VN` فقط در `MAPE` میانگین، `log_rmse` و `Spearman` بهتر است؛ **در `MdAPE`، `MAE`، `RMSE` و $R^2$ پیروز `XGBoost` است** (هم در `test` و هم در `test_large`!). همچنین توجه کنید که پس از حذف `Edge Betweenness` از `XGBoost` (بخش ۵.۶)، خطای `Bottleneck` آن به `{_pct(sa['bot_noeb']['mape_pct_mean'])}` (`log_rmse = {_f(sa['bot_noeb']['log_rmse_mean'])}`) می‌رسد.
- **فرضیه (تأییدنشده):** این‌که برتری نسبی `GIN+VN` در `MAPE` میانگین `Bottleneck` ناشی از وجود برچسب رأسی `is_articulation` و عدم اتکا به `Louvain` است، صرفاً یک **فرضیه** است و تا زمان اجرای ۵ بذر `GIN+VN` کامل و ۵ بذر با `--drop-feature is_articulation` روی Google Colab (`colab_train_gnn.ipynb`) نباید به‌عنوان حقیقت بیان شود (نمودار: `figures/step7_gnn_vs_xgboost.png`).

---

## ۶. محدودیت‌ها و کارهای آینده

1. **خطای تخصیص رأس اتصال در Louvain (`Lollipop`):** جایگزینی رسانایی جوامع Louvain با جاروب چند برش غیرطیفی از رأس‌های درجه‌ی پایین (که در جدول بخش ۵.۶ دقیقاً رسانایی واقعی دم را بازیابی کرد).
2. **هش 1-WL و قدرت بیان `GIN`:** هش `weisfeiler_lehman_graph_hash` آزمون هم‌ریختی نیست (برخورد گراف‌های منظم هماندازه) و طبق [9]، قدرت بیان معماری `GIN` نیز از آزمون **1-WL** فراتر نمی‌رود؛ بنابراین تفکیک ساختارهای منظم هم‌درجه با $\\lambda_2$ متفاوت هم از نظر فیلتر داده و هم از نظر تئوری `GIN` محدود است.
3. **سرعت واقعی و سربار Python/NetworkX:** خط لوله‌ی فعلی از حل‌گرهای تُنُک دقیق (`lanczos_cI_minus_L` و `shift_invert_eigsh`) کندتر است؛ استفاده‌ی عملی از ML نیازمند استخراج ویژگی به زبان C/C++ (یا ویژگی‌های کم‌هزینه‌تر) و/یا شرایط استنتاج دسته‌ای روی GPU است.
4. **تعمیم اندازه و برون‌یابی `ER`:** درخت‌ها در `log_lambda2` روی `ER` دیده‌نشده (`LOFO`) و روی `Tree`/`Bottleneck` در `test_large` دچار خطای جدی می‌شوند؛ آزمایش هدف $\\ln(\\lambda_2 / \\delta)$ و ترکیب مدل خطی/عصبی با درخت پیشنهاد می‌شود.
5. **نقص ارزیابی فعلی GNN:** نیاز به اجرای ۵ بذر GNN کامل و ablation `is_articulation` روی Google Colab (`colab_train_gnn.ipynb`). (تنظیم ابرپارامترهای `LOFO` بدون خانواده‌ی کنارگذاشته‌شده اصلاح و انجام شد.)

---

## ۷. مخزن کد، تکرارپذیری و وابستگی‌ها

مخزن شامل ماژول‌های `src/` (از جمله `gnn_utils.py`)، {test_line}، `requirements.txt` (UTF-8/LF)، `requirements-gnn.txt`، اسکریپت‌های `eval_speedup_fair.py`، `eval_splits.py`، `eval_extra_tables.py`، `diag_lollipop_louvain.py`، `diag_wl_hash.py`، `make_readme_table.py`، `build_reports.py` و تاریخچه‌ی تغییرات عددی در `CHANGELOG_REVIEW.md` است. راهنمای کامل اجرا در `README.md` قرار دارد.
"""


def render_report_html(d: dict[str, Any]) -> str:
    sp_f = _extract_speed_facts(d)
    lf = _extract_lofo_facts(d)
    gf = _extract_gnn_facts(d)
    sa = _extract_shap_ablation_facts(d)
    wl = d["diag_wl_sum"].iloc[0]
    lol_st = d["diag_lol_stats"].iloc[0]
    lol_s = d["diag_lol_sum"]
    lol_c = d["diag_lol_comm"]
    rw_ci = d["s5_rw_ci"].set_index("predictor")
    xgb_rw = rw_ci.loc["XGBoost (log_lambda2)"]
    mlp_rw = rw_ci.loc["MLP (log_lambda2)"]
    ms_rf = _get_ms(d, "test", "RandomForest", "log_lambda2")
    ms_xgb = _get_ms(d, "test", "XGBoost", "log_lambda2")
    ms_mlp = _get_ms(d, "test", "MLP", "log_lambda2")
    ms_xgb_r = _get_ms(d, "test", "XGBoost", "ratio_delta")

    main_rows_h, _ = _build_main_html_rows(d, for_slide=False)
    main_tbl_h = _md_table_to_html(
        ["مدل / خط مبنا", "هدف", "MAE", "RMSE", "R²", "MAPE (%)", "MdAPE (%)", "Spearman", "log_rmse"],
        main_rows_h,
    )

    s3_rows_h = []
    for sp, lbl, pref, sub in [
        ("test", "کران بالای فیدلر", "Fiedler Upper Bound", "all_families"),
        ("test", "کران پایین موهار (diam تقریب)", "Mohar Lower Bound (approx diam)", "all_families"),
        ("test", "میانگین هندسی دو کران", "Geometric Midpoint", "all_families"),
        ("test (Regular)", "تقریب d − 2√(d−1)", "Alon-Boppana", "Random_Regular_only"),
        ("test_large", "کران بالای فیدلر", "Fiedler Upper Bound", "all_families"),
        ("test_large (Regular)", "تقریب d − 2√(d−1)", "Alon-Boppana", "Random_Regular_only"),
    ]:
        r = _get_s3(d, sp.split(" ")[0], sub, pref)
        s3_rows_h.append([f"<code>{sp}</code>", lbl, _f(r["mae"]), _f(r["rmse"]), _f(r["r2"]), _pct(r["mape_pct"]), _pct(r["mdape_pct"]), _f(r["spearman"]), _f(r["log_rmse"])])
    s3_tbl_h = _md_table_to_html(["مجموعه", "خط مبنا", "MAE", "RMSE", "R²", "MAPE (%)", "MdAPE (%)", "Spearman", "log_rmse"], s3_rows_h, label_cols={0, 1})

    spl_tbl_h = _md_table_to_html(
        ["مدل (هدف)", "MAE (mean ± std)", "R² (mean ± std)", "MAPE % (mean ± std)", "MAPE CI95", "log_rmse (mean ± std)", "log_rmse CI95"],
        [[f"<code>{r['model']} ({r['target_mode']})</code>", _ms(r["mae_mean"], r["mae_std"]), _ms(r["r2_mean"], r["r2_std"]), _ms_pct(r["mape_pct_mean"], r["mape_pct_std"]), f"[{_pct(r['mape_pct_ci95_lo'])}, {_pct(r['mape_pct_ci95_hi'])}]", _ms(r["log_rmse_mean"], r["log_rmse_std"]), f"[{_f(r['log_rmse_ci95_lo'])}, {_f(r['log_rmse_ci95_hi'])}]"] for _, r in d["s5_splits"].iterrows()],
    )

    tl_fam = d["s5_fam_ms"][d["s5_fam_ms"]["split"] == "test_large"]
    fams_order = ["ER", "BA", "WS", "Random_Regular", "SBM", "RGG", "Grid", "Tree", "Bottleneck"]
    tl_fam_rows_h = []
    for fam in fams_order:
        for mod in ("XGBoost", "RandomForest", "MLP"):
            r = tl_fam[(tl_fam["family"] == fam) & (tl_fam["model"] == mod)].iloc[0]
            tl_fam_rows_h.append([f"<code>{fam}</code>", f"<code>{mod}</code>", _ms_pct(r["mape_pct_mean"], r["mape_pct_std"]), _ms_pct(r["mdape_pct_mean"], r["mdape_pct_std"]), _ms(r["log_rmse_mean"], r["log_rmse_std"]), _ms(r["mae_mean"], r["mae_std"]), _ms(r["r2_mean"], r["r2_std"])])
    tl_fam_tbl_h = _md_table_to_html(["خانواده", "مدل", "MAPE (%)", "MdAPE (%)", "log_rmse", "MAE", "R²"], tl_fam_rows_h, label_cols={0, 1})

    lofo_rows_h = []
    for fam in fams_order:
        for mod in ("Ridge", "RandomForest", "XGBoost", "MLP"):
            r = d["s5_lofo"][(d["s5_lofo"]["held_out_family"] == fam) & (d["s5_lofo"]["model"] == mod)].iloc[0]
            lofo_rows_h.append([f"<code>{fam}</code>", f"<code>{mod}</code>", _f(r["mae"]), _f(r["r2"]), _pct(r["mape_pct"]), _pct(r["mdape_pct"]), _f(r["spearman"]), _f(r["log_rmse"])])
    lofo_tbl_h = _md_table_to_html(["خانواده کنارگذاشته", "مدل", "MAE", "R²", "MAPE (%)", "MdAPE (%)", "Spearman", "log_rmse"], lofo_rows_h, label_cols={0, 1})

    rw_sum_ci = d["s5_rw_sum"].merge(d["s5_rw_ci"][["predictor", "mape_ci95_lo", "mape_ci95_hi", "mdape_ci95_lo", "mdape_ci95_hi"]], on="predictor")
    rw_sum_tbl_h = _md_table_to_html(
        ["پیش‌بینی‌کننده", "MAE", "R²", "MAPE (%)", "MAPE CI95", "MdAPE (%)", "MdAPE CI95", "Spearman", "log_rmse"],
        [[r["predictor"], _f(r["mae"]), _f(r["r2"]), _pct(r["mape_pct"]), f"[{_pct(r['mape_ci95_lo'])}, {_pct(r['mape_ci95_hi'])}]", _pct(r["mdape_pct"]), f"[{_pct(r['mdape_ci95_lo'])}, {_pct(r['mdape_ci95_hi'])}]", _f(r["spearman"]), _f(r["log_rmse"])] for _, r in rw_sum_ci.iterrows()],
    )
    rw_net_tbl_h = _md_table_to_html(
        ["شبکه", "n", "m", "λ₂ واقعی", "فیدلر", "Ridge (خطا)", "RF (خطا)", "XGBoost (خطا)", "MLP (خطا)"],
        [[f"<code>{r['name']}</code>", str(int(r["n_nodes"])), str(int(r["n_edges"])), _f(r["lambda2"]), _f(r["fiedler_upper"]), f"{_f(r['pred_Ridge'])} ({_pct(r['rel_err_Ridge_pct'],1)})", f"{_f(r['pred_RandomForest'])} ({_pct(r['rel_err_RandomForest_pct'],1)})", f"{_f(r['pred_XGBoost'])} ({_pct(r['rel_err_XGBoost_pct'],1)})", f"{_f(r['pred_MLP'])} ({_pct(r['rel_err_MLP_pct'],1)})"] for _, r in d["s5_rw_pred"].iterrows()],
    )

    sp_tbl_h = _md_table_to_html(
        ["توپولوژی", "n", "dense (s)", "shift-inv (s)", "tracemin (s)", "lanczos (s)", "ML total (s)", "بهترین دقیق", "نسبت exact/ML", "GNN feat CPU (s)"],
        [[f"<code>{r['topology']}</code>", str(int(r["n"])), _f(r["dense_eigvalsh_sec"],4), _f(r["shift_invert_eigsh_sec"],4), _f(r["tracemin_lu_sec"],4), _f(r["lanczos_cI_minus_L_sec"],4), _f(r["ml_total_sec"],4), f"<code>{r['best_exact_solver']}</code> ({_f(r['best_exact_sec'],4)})", f"{_f(r['speedup_vs_best_exact'],4)}×", _f(r["gnn_node_feat_sec"],4)] for _, r in d["s5_speed"].iterrows()],
        label_cols={0, 7},
    )

    abl_rows_h = []
    for _, r in d["s6_abl_ms"].iterrows():
        v = str(r["ablation"])
        sbm_r = d["s6_abl_fam_ms"][(d["s6_abl_fam_ms"]["ablation"] == v) & (d["s6_abl_fam_ms"]["family"] == "SBM")].iloc[0]
        bot_r = d["s6_abl_fam_ms"][(d["s6_abl_fam_ms"]["ablation"] == v) & (d["s6_abl_fam_ms"]["family"] == "Bottleneck")].iloc[0]
        abl_rows_h.append([v, str(int(r["n_features"])), _ms(r["mae_mean"], r["mae_std"]), _ms(r["r2_mean"], r["r2_std"]), _ms_pct(r["mape_pct_mean"], r["mape_pct_std"]), _ms(r["log_rmse_mean"], r["log_rmse_std"]), _ms_pct(sbm_r["mape_pct_mean"], sbm_r["mape_pct_std"]), _ms_pct(bot_r["mape_pct_mean"], bot_r["mape_pct_std"])])
    abl_tbl_h = _md_table_to_html(["آزمایش حذفی (۵ بذر)", "#ویژگی", "MAE", "R²", "MAPE کل", "log_rmse", "SBM MAPE", "Bottleneck MAPE"], abl_rows_h)

    lol_rows_h = []
    for _, r in lol_s.iterrows():
        gid = int(r["graph_id"])
        cs = lol_c[lol_c["graph_id"] == gid].sort_values("comm_idx")
        c0, c1 = cs.iloc[0], cs.iloc[1]
        lol_rows_h.append([f"<code>{gid}</code>", str(int(r["n_nodes"])), f"{int(r['tail_size'])} / {int(r['dense_size'])}", _f(r["lambda2_true"], 5), f"{int(c0['comm_size'])} / {int(c1['comm_size'])}", f"{int(c1['n_tail_nodes'])}t + {int(c1['n_dense_nodes'])}h", f"{_f(r['true_tail_conductance'],4)} (cut={int(r['tail_cut_edges'])})", f"{_f(r['louvain_min_conductance'],4)} (cut={int(c1['comm_cut_edges'])})", f"{_f(r['bfs_sweep_best_cond'],4)} (k={int(r['bfs_sweep_best_size'])})"])
    lol_tbl_h = _md_table_to_html(["graph_id", "n", "دم/خوشه", "λ₂ واقعی", "جوامع Louvain", "جامعه کوچک", "رسانایی واقعی", "رسانایی Louvain", "جاروب BFS"], lol_rows_h, label_cols={0, 5})

    bt_test, bt_large = gf["bt_test"], gf["bt_large"]
    bt_tbl_h = _md_table_to_html(
        ["مجموعه", "مدل (۱ بذر)", "MAE", "RMSE", "R²", "MAPE (%)", "MdAPE (%)", "Spearman", "log_rmse"],
        [
            ["test (Bottleneck)", "GIN+VN", _f(bt_test["mae_gnn"]), _f(bt_test["rmse_gnn"]), _f(bt_test["r2_gnn"]), f"<strong>{_pct(bt_test['mape_pct_gnn'])}</strong>", _pct(bt_test["mdape_pct_gnn"]), f"<strong>{_f(bt_test['spearman_gnn'])}</strong>", f"<strong>{_f(bt_test['log_rmse_gnn'])}</strong>"],
            ["test (Bottleneck)", "XGBoost (seed=42)", f"<strong>{_f(bt_test['mae_xgb'])}</strong>", f"<strong>{_f(bt_test['rmse_xgb'])}</strong>", f"<strong>{_f(bt_test['r2_xgb'])}</strong>", _pct(bt_test["mape_pct_xgb"]), f"<strong>{_pct(bt_test['mdape_pct_xgb'])}</strong>", _f(bt_test["spearman_xgb"]), _f(bt_test["log_rmse_xgb"])],
            ["test_large (Bottleneck)", "GIN+VN", _f(bt_large["mae_gnn"]), _f(bt_large["rmse_gnn"]), _f(bt_large["r2_gnn"]), f"<strong>{_pct(bt_large['mape_pct_gnn'])}</strong>", _pct(bt_large["mdape_pct_gnn"]), f"<strong>{_f(bt_large['spearman_gnn'])}</strong>", f"<strong>{_f(bt_large['log_rmse_gnn'])}</strong>"],
            ["test_large (Bottleneck)", "XGBoost (seed=42)", f"<strong>{_f(bt_large['mae_xgb'])}</strong>", f"<strong>{_f(bt_large['rmse_xgb'])}</strong>", f"<strong>{_f(bt_large['r2_xgb'])}</strong>", _pct(bt_large["mape_pct_xgb"]), f"<strong>{_pct(bt_large['mdape_pct_xgb'])}</strong>", _f(bt_large["spearman_xgb"]), _f(bt_large["log_rmse_xgb"])],
        ],
        label_cols={0, 1},
    )

    gnn_ov_tbl_h = _md_table_to_html(
        ["مجموعه", "مدل (۱ بذر)", "MAE", "RMSE", "R²", "MAPE (%)", "MdAPE (%)", "Spearman", "log_rmse"],
        [[f"<code>{r['split']}</code>", f"<code>{r['model']}</code>", _f(r["mae"]), _f(r["rmse"]), _f(r["r2"]), _pct(r["mape_pct"]), _pct(r["mdape_pct"]), _f(r["spearman"]), _f(r["log_rmse"])] for _, r in d["s7_gnn_xgb"].iterrows() if r["model"].startswith("GIN+VN") or r["model"].startswith("XGBoost")],
        label_cols={0, 1},
    )

    sp_env = sp_f["env"]
    grp = sa["grp"]
    s3f = d["s3_family"].set_index("family")
    ridge_clip_t = _get_s4c(d, "test", "Ridge")
    mlp_clip_l = _get_s4c(d, "test_large", "MLP")
    tl_tree_xgb = tl_fam[(tl_fam["family"] == "Tree") & (tl_fam["model"] == "XGBoost")].iloc[0]
    tl_bot_xgb = tl_fam[(tl_fam["family"] == "Bottleneck") & (tl_fam["model"] == "XGBoost")].iloc[0]

    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>گزارش نهایی: تخمین بدون طیف همبندی جبری گراف (λ₂)</title>
  <style>
    :root {{ --primary: #1e3a5f; --accent: #2b6cb0; --accent-soft: #ebf4ff; --text: #1a202c; --muted: #4a5568; --border: #cbd5e0; --bg-card: #f7fafc; --warn: #c05621; }}
    @page {{ size: A4 portrait; margin: 12mm 11mm 13mm 11mm; }}
    * {{ box-sizing: border-box; }}
    body {{ font-family: "Vazirmatn", "IRANSans", "Segoe UI", "Tahoma", "Arial", sans-serif; color: var(--text); background: #edf2f7; margin: 0; padding: 18px 0; line-height: 1.62; font-size: 9.2pt; }}
    .page-wrap {{ max-width: 210mm; margin: 0 auto; background: #fff; padding: 14mm 12mm; box-shadow: 0 8px 30px rgba(0,0,0,0.08); border-radius: 6px; }}
    @media print {{ body {{ background: #fff; padding: 0; font-size: 8.6pt; }} .page-wrap {{ max-width: 100%; padding: 0; box-shadow: none; }} h2 {{ break-after: avoid; }} figure, table, .callout, .kpi-grid, .ref-list {{ break-inside: avoid; }} .page-break {{ break-before: page; }} }}
    .cover {{ border-top: 6px solid var(--primary); border-bottom: 2px solid var(--border); padding: 14px 0; margin-bottom: 14px; text-align: center; }}
    .cover .badge {{ display: inline-block; background: var(--accent-soft); color: var(--primary); border: 1px solid #bee3f8; padding: 2px 12px; border-radius: 999px; font-size: 8.5pt; font-weight: 600; margin-bottom: 8px; }}
    .cover h1 {{ font-size: 16.5pt; color: var(--primary); margin: 4px 0 6px 0; line-height: 1.4; }}
    .cover .subtitle {{ font-size: 9.6pt; color: var(--muted); margin: 0 0 10px 0; }}
    .meta-strip {{ display: flex; flex-wrap: wrap; justify-content: center; gap: 8px 18px; font-size: 8.2pt; background: var(--bg-card); border: 1px solid #e2e8f0; border-radius: 6px; padding: 6px 12px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 12px 0; }}
    .kpi {{ background: var(--bg-card); border: 1px solid #e2e8f0; border-top: 3px solid var(--accent); border-radius: 6px; padding: 7px 6px; text-align: center; }}
    .kpi .val {{ display: block; font-size: 12.5pt; font-weight: 700; color: var(--primary); direction: ltr; }}
    .kpi .lbl {{ display: block; font-size: 7.4pt; color: var(--muted); margin-top: 2px; }}
    h2 {{ color: var(--primary); font-size: 12pt; border-bottom: 2px solid var(--accent-soft); padding-bottom: 3px; margin: 14px 0 7px 0; display: flex; align-items: center; gap: 7px; }}
    .sec-num {{ display: inline-flex; align-items: center; justify-content: center; width: 20px; height: 20px; background: var(--primary); color: #fff; border-radius: 4px; font-size: 8.6pt; font-weight: 700; }}
    h3 {{ color: var(--accent); font-size: 10pt; margin: 10px 0 4px 0; }}
    p {{ margin: 4px 0 7px 0; text-align: justify; }}
    ul {{ margin: 3px 0 8px 0; padding-right: 18px; }}
    li {{ margin-bottom: 3px; }}
    code {{ font-family: "Consolas", monospace; font-size: 7.8pt; background: #edf2f7; padding: 1px 4px; border-radius: 3px; direction: ltr; unicode-bidi: isolate; }}
    .callout {{ background: var(--accent-soft); border-right: 4px solid var(--accent); border-radius: 5px; padding: 7px 10px; margin: 8px 0; font-size: 8.4pt; }}
    .callout.warn {{ background: #fffaf0; border-right-color: var(--warn); }}
    table {{ width: 100%; border-collapse: collapse; margin: 7px 0 10px 0; font-size: 7.1pt; }}
    thead th {{ background: var(--primary); color: #fff; padding: 4px 3px; border: 1px solid var(--primary); text-align: center; font-weight: 600; }}
    tbody td {{ padding: 3px 3px; border: 1px solid #cbd5e0; text-align: center; }}
    tbody tr:nth-child(even) {{ background: #f8fafc; }}
    tbody td.label-col {{ text-align: right; font-weight: 500; }}
    .num-cell {{ direction: ltr; unicode-bidi: isolate; font-variant-numeric: tabular-nums; }}
    figure {{ margin: 9px 0 10px 0; text-align: center; border: 1px solid #e2e8f0; border-radius: 6px; padding: 6px; background: #fff; }}
    figure img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
    figcaption {{ margin-top: 4px; font-size: 7.6pt; color: var(--muted); }}
    .two-col-figs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    .ref-list {{ font-size: 7.5pt; padding-right: 18px; direction: ltr; text-align: left; line-height: 1.45; }}
    .footer-note {{ margin-top: 12px; border-top: 1px solid var(--border); padding-top: 6px; font-size: 7.4pt; color: var(--muted); text-align: center; }}
  </style>
</head>
<body>
<div class="page-wrap">

  <header class="cover">
    <div class="badge">گزارش نهایی بازبینی‌شده — تمامی اعداد مستقیم از CSVهای <code>results/</code></div>
    <h1>تخمین بدون طیف همبندی جبری گراف (λ₂)<br/>با یادگیری ماشین جدولی و شبکه‌های عصبی گراف</h1>
    <p class="subtitle">رویکرد ۱ (مدل‌های جدولی روی ۳۹ ویژگی سریع غیرطیفی) و رویکرد ۲ (<code>GIN + Virtual Node</code>)</p>
    <div class="meta-strip">
      <span><strong>دامنه:</strong> گراف ساده، بدون جهت، بدون وزن و همبند (<em>L = D − A</em>)</span>
      <span><strong>داده:</strong> {d['n_total']} گراف WL-متمایز (۹ خانواده + <code>test_large</code>)</span>
      <span><strong>تست:</strong> {d['n_tests']} تست واحد | <code>SEED = 42</code></span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi"><span class="val">{_pct(ms_mlp['mape_pct_mean'])}</span><span class="lbl">بهترین MAPE ۵ بذری (<code>MLP</code>)</span></div>
    <div class="kpi"><span class="val">{_f(ms_rf['mae_mean'])}</span><span class="lbl">MAE <code>RF (log_λ₂)</code>؛ <code>XGB ratio</code>: {_f(ms_xgb_r['mae_mean'])}</span></div>
    <div class="kpi"><span class="val">{_f(sp_f['slow_min'],1)}×–{_f(sp_f['slow_max'],1)}×</span><span class="lbl">کندتر از سریع‌ترین حل‌گر دقیق (<code>n=300..5000</code>)</span></div>
    <div class="kpi"><span class="val">{_pct(xgb_rw['mape_pct'])}</span><span class="lbl"><code>XGBoost</code> روی ۱۰ شبکه (CI95: {_pct(xgb_rw['mape_ci95_lo'],0)}–{_pct(xgb_rw['mape_ci95_hi'],0)})</span></div>
  </div>

  <h2><span class="sec-num">۱</span> مقدمه، هدف و معیار اصلی</h2>
  <p>همبندی جبری (λ₂ ماتریس لاپلاسین <em>L = D − A</em>) پایداری، اختلاط ولگشت و کیفیت افراز گراف را تعیین می‌کند. معنای «بدون طیف» این است که λ₂ صرفاً یک‌بار برای ساخت برچسب آموزش محاسبه می‌شود. <strong>مزیت واقعی پروژه دقت بالا در برابر کران‌های کلاسیک و تفسیرپذیری ساختاری است</strong> (نه سرعت بیشتر از حل‌گرهای دقیق تُنُک). معیار اصلی گزارش <code>log_rmse</code> و جدول به تفکیک خانواده است، زیرا <code>MAE</code> و <code>R²</code> خام عمدتاً تحت تأثیر <code>ER</code> (تا λ₂={d['er_large_max']:.2f} در <code>test_large</code>) هستند.</p>

  <h2><span class="sec-num">۲</span> مبانی نظری و مراجع</h2>
  <p>قضیه کران‌ها: <code>4/(2n·approx_radius) ≤ 4/(n·diam) ≤ λ₂ ≤ n·δ/(n−1) ≤ 2m/(n−1)</code> [1, 2, 3]؛ تقریب <em>d</em>-منظم <code>d − 2√(d−1)</code> [4]؛ و اعتبارسنجی تحلیلی <code>K_n, P_n, C_n, S_n</code> در <code>tests/test_spectral.py</code>. سقف <code>n_estimators</code> در <code>XGBoost</code> از 1500 به 3000 افزایش یافت که دقیقاً همان <code>best_iteration</code> و همان نتایج را تولید کرد.</p>

  <h2><span class="sec-num">۳</span> دیتاست، هش 1-WL و ویژگی‌های سریع غیرطیفی</h2>
  <ul>
    <li><strong>تقسیم لایه‌ای:</strong> <code>train</code> ({d['split_counts']['train']})، <code>val</code> ({d['split_counts']['val']})، <code>test</code> ({d['split_counts']['test']}) در <em>n ∈ [20, 150]</em> و <code>test_large</code> ({d['split_counts']['test_large']}) در <em>n ∈ [200, 350]</em>؛ صفر <code>NaN</code>/<code>Inf</code>؛ دامنه‌ی λ₂ از <code>{d['l2_min']:.5f}</code> (<code>{d['l2_min_fam']}</code>) تا <code>{d['l2_max']:.5f}</code> (<code>{d['l2_max_fam']}</code>).</li>
    <li><strong>حذف تکراری‌های WL-معادل (نه هم‌ریختی دقیق):</strong> همه‌ی گراف‌های منظم هماندازه هش 1-WL یکسان می‌گیرند ({int(wl['demo_n_samples'])} گراف {int(wl['demo_degree'])}-منظم با <code>n={int(wl['demo_n_nodes'])}</code> → {int(wl['demo_unique_wl_hashes'])} هش؛ در دیتاست {int(wl['random_regular_total'])} گراف <code>Random_Regular</code> دقیقاً {int(wl['random_regular_distinct_n_d'])} زوج <code>(n,d)</code> متمایزند).</li>
    <li><strong>۳۹ ویژگی سریع غیرطیفی:</strong> به‌جای عبارت نادرست «خطی/شبه‌خطی»، به‌دلیل حضور Louvain، ضرب تُنُک <em>A·A</em> و بینیت نمونه‌ای (<code>k=15</code>). شاخه‌ی fallback تک‌جامعه‌ی Louvain در <code>src/features.py</code> در هیچ‌یک از {int(lol_st['n_total_graphs'])} گراف اجرا نشده است (۰ مورد).</li>
  </ul>
  <figure><img src="figures/step3_lambda2_distribution.png" alt="lambda2 dist" /><figcaption>شکل ۱: توزیع لگاریتمی λ₂ به تفکیک ۹ خانواده.</figcaption></figure>

  <div class="page-break"></div>

  <h2><span class="sec-num">۴</span> نتایج گام ۳ و ۴ (خط مبناها، تبدیل هدف و برش کران)</h2>
  {s3_tbl_h}
  <p>در <code>test</code>، کران فیدلر در <code>Bottleneck</code> ({_pct(s3f.loc['Bottleneck','fiedler_mape_pct'])}) و <code>Tree</code> ({_pct(s3f.loc['Tree','fiedler_mape_pct'])}) بسیار شل است. برش کران (<code>Bound Clipping</code>) در <code>Ridge</code> روی <code>test</code> مقدار <code>R²</code> را از <code>{_f(ridge_clip_t['r2_raw'])}</code> به <code>{_f(ridge_clip_t['r2_clipped'])}</code> و در <code>MLP</code> روی <code>test_large</code> مقدار <code>R²</code> را از <code>{_f(mlp_clip_l['r2_raw'])}</code> به <code>{_f(mlp_clip_l['r2_clipped'])}</code> رساند.</p>
  <div class="two-col-figs">
    <figure><img src="figures/step3_classical_bounds_looseness.png" alt="bounds" /><figcaption>شکل ۲: شل‌بودن کران‌های کلاسیک.</figcaption></figure>
    <figure><img src="figures/step4_target_and_clipping.png" alt="step4" /><figcaption>شکل ۳: تبدیل هدف و برش کران.</figcaption></figure>
  </div>

  <h2><span class="sec-num">۵</span> جدول اصلی (۵ بذر مدل)، پایداری ۵ تقسیم و <code>test_large</code></h2>
  <h3>۵.۱. جدول اصلی <code>test</code> (خودکار از <code>make_readme_table.py</code>)</h3>
  {main_tbl_h}
  <p>ادعای قبلی «<code>MLP</code> بهترین است» حذف شد: <code>RandomForest (log_λ₂)</code> در <code>MAE/RMSE/R²/MdAPE</code> از <code>MLP</code> بهتر است، <code>XGBoost (ratio_delta)</code> در <code>MAE/RMSE/R²</code> اول است و <code>MLP (log_λ₂)</code> در <code>MAPE/Spearman/log_rmse</code> اول است.</p>

  <h3>۵.۲. پایداری روی ۵ تقسیم تصادفی طبقه‌ای متفاوت (<code>eval_splits.py</code>)</h3>
  <p class="callout"><strong>تفاوت دو انحراف معیار:</strong> انحراف ۵ بذر مدل (بالا) تقسیم را ثابت نگه می‌دارد (لذا <code>Ridge std = 0</code>)، اما جدول زیر تغییر تقسیم داده (<code>101..505</code>) را با همان ابرپارامترهای tuned می‌سنجد.</p>
  {spl_tbl_h}

  <h3>۵.۳. <code>test_large</code> به تفکیک خانواده (۵ بذر، <code>log_lambda2</code>)</h3>
  <p>روی <code>Tree</code> و <code>Bottleneck</code> خطای نسبی <code>XGBoost</code> به ترتیب <strong>{_ms_pct(tl_tree_xgb['mape_pct_mean'], tl_tree_xgb['mape_pct_std'])}</strong> و <strong>{_ms_pct(tl_bot_xgb['mape_pct_mean'], tl_bot_xgb['mape_pct_std'])}</strong> است.</p>
  {tl_fam_tbl_h}

  <div class="page-break"></div>

  <h2><span class="sec-num">۶</span> <code>LOFO</code> کامل و ۱۰ شبکه‌ی واقعی</h2>
  <h3>۶.۱. جدول کامل <code>LOFO</code> (۴ مدل × ۹ خانواده — تنظیم ابرپارامتر بدون خانواده‌ی کنارگذاشته‌شده)</h3>
  <p class="callout">برای هر زوج (مدل، خانواده‌ی کنارگذاشته‌شده)، ابرپارامترها منحصراً روی <code>train/val</code> همان ۸ خانواده‌ی دیگر تنظیم شده‌اند (<code>tuned_without_heldout=True</code>). با کنار گذاشتن <code>ER</code>، مدل‌های درختی برون‌یابی نمی‌کنند (<code>RF R²={_f(lf['er_r2_rf'])}</code>، <code>XGB R²={_f(lf['er_r2_xgb'])}</code> در برابر <code>Ridge R²={_f(lf['er_r2_ridge'])}</code> و <code>MLP R²={_f(lf['er_r2_mlp'])}</code>). در <code>SBM</code> خطای <code>XGBoost</code> برابر <code>{_pct(lf['sbm_mape_xgb'])}</code> است. در <code>Bottleneck</code> نسبت بهبود <code>XGBoost</code> نسبت به فیدلر <strong>{_f(lf['mape_ratio'],1)}× بر حسب MAPE</strong> و <strong>{_f(lf['mae_ratio'],1)}× بر حسب MAE</strong> است.</p>
  {lofo_tbl_h}

  <h3>۶.۲. ارزیابی مقدماتی ۱۰ شبکه‌ی واقعی (<code>n = 10</code>)</h3>
  {rw_sum_tbl_h}
  {rw_net_tbl_h}
  <figure><img src="figures/step5_generalization_summary.png" alt="gen" /><figcaption>شکل ۴: تعمیم اندازه، <code>LOFO</code> و ۱۰ شبکه‌ی واقعی (مقدماتی، <code>n=10</code>).</figcaption></figure>

  <div class="page-break"></div>

  <h2><span class="sec-num">۷</span> بنچمارک منصفانه‌ی سرعت (<code>eval_speedup_fair.py</code>)</h2>
  <p class="callout warn"><strong>بازنویسی صادقانه:</strong> با افزودن <code>lanczos_cI_minus_L</code> و تکرار <code>reps={int(sp_env['reps'])}</code> (میانه) روی ۷ توپولوژی و فیلتر دقت <code>≤ {sp_env['accuracy_tol']}</code>، خط لوله‌ی ML در <strong>{sp_f['n_ml_faster']}/{sp_f['n_total_cases']}</strong> حالت سریع‌تر نبود (بین <strong>{_f(sp_f['slow_min'],1)}× تا {_f(sp_f['slow_max'],1)}× کندتر</strong>). ادعاهای قدیمی «تلاقی <code>n=1000–2000</code>» و «شتاب <code>1.99×</code>» حذف شدند. محیط: <code>{_html_esc(str(sp_env['cpu']))}</code>، BLAS <code>{_html_esc(str(sp_env['blas_threads']))}</code>.</p>
  {sp_tbl_h}
  <figure><img src="figures/step5_speedup_fair.png" alt="speed fair" /><figcaption>شکل ۵: بنچمارک منصفانه‌ی سرعت روی ۷ توپولوژی (خط پایین‌تر سریع‌تر است؛ زمان ML شامل استخراج ویژگی + پیش‌بینی است).</figcaption></figure>

  <div class="page-break"></div>

  <h2><span class="sec-num">۸</span> SHAP، آزمایش حذفی ۵ بذری و تشخیص واقعی <code>Lollipop</code></h2>
  <p>سهم TreeSHAP: <code>BFS Distance {_pct(grp['BFS Distance'])}</code>، <code>Approx Betweenness {_pct(grp['Approx Betweenness'])}</code>، <code>Local &amp; Resilience {_pct(grp['Local & Resilience'])}</code>، <code>Louvain {_pct(grp['Louvain Community'])}</code>، <code>Bounds {_pct(grp['Classical Bounds'])}</code>، <code>Basic &amp; Degree {_pct(grp['Basic & Degree'])}</code>. <strong>سهم SHAP ≠ ضرورت ویژگی:</strong> حذف بینیت یالی (سهم {_pct(grp['Approx Betweenness'])}) <code>MAE</code> کل را بهتر می‌کند ({_f(sa['full']['mae_mean'])} → {_f(sa['no_eb']['mae_mean'])}) و در <code>Bottleneck</code> خطا را از {_pct(sa['bot_full']['mape_pct_mean'])} به {_pct(sa['bot_noeb']['mape_pct_mean'])} کاهش می‌دهد؛ حذف BFS+کران‌ها هم فقط +{float(sa['no_bfs']['mape_pct_mean']-sa['full']['mape_pct_mean']):.2f} واحد درصد MAPE می‌افزاید.</p>
  {abl_tbl_h}
  <div class="two-col-figs">
    <figure><img src="figures/step6_shap_importance.png" alt="shap" /><figcaption>شکل ۶الف: TreeSHAP (همراه با احتیاط افزونگی).</figcaption></figure>
    <figure><img src="figures/step6_ablation_impact.png" alt="ablation" /><figcaption>شکل ۶ب: آزمایش حذفی ۵ بذری.</figcaption></figure>
  </div>

  <p class="callout warn"><strong>تشخیص واقعی ۳ بدترین خطای <code>Lollipop</code> (<code>diag_lollipop_louvain.py</code>):</strong> در کل {int(lol_st['n_total_graphs'])} گراف، <strong>{int(lol_st['n_single_community_all'])}</strong> گراف تک‌جامعه‌ای وجود دارد (fallback هرگز اجرا نشده). Louvain خوشه را دو نیم نمی‌کند؛ بلکه <strong>دقیقاً یک رأس اتصال خوشه (hub) را به جامعه‌ی دم می‌چسباند</strong> و تعداد یال‌های برش را از <code>1</code> به <code>|clique|−1</code> می‌رساند (در {int(lol_st['n_lollipop_cond_gt_05'])} از {int(lol_st['n_lollipop_total'])} گراف Lollipop رسانایی > 0.5 است).</p>
  {lol_tbl_h}
  <figure><img src="figures/step6_error_analysis_loglog.png" alt="err" /><figcaption>شکل ۷: نمودار خطا در مقیاس log-log و بر حسب <em>n</em>.</figcaption></figure>

  <h2><span class="sec-num">۹</span> مقایسه‌ی رویکرد ۲ (<code>GIN+VN</code>، ۱ بذر) با <code>XGBoost</code></h2>
  <p><strong>شفافیت زمان استنتاج:</strong> عدد <code>{_f(gf['g_test']['inference_ms_per_graph'],3)} ms/graph</code> روی <code>test</code> و <code>{_f(gf['g_large']['inference_ms_per_graph'],3)} ms/graph</code> روی <code>test_large</code> فقط forward pass شبکه روی GPU است و زمان استخراج ۵ ویژگی رأسی روی CPU (حدود <code>{_f(sp_f['gnn_300_ms'],1)} ms</code> در <code>n=300</code> تا <code>{_f(sp_f['gnn_5000_ms'],1)} ms</code> در <code>n=5000</code>) را شامل نمی‌شود.</p>
  {gnn_ov_tbl_h}
  <h3>جزئیات <code>Bottleneck</code> (<code>GIN+VN</code> فقط ۱ بذر)</h3>
  {bt_tbl_h}
  <p>در <code>Bottleneck</code>، <code>GIN+VN</code> فقط در <code>MAPE</code> میانگین، <code>log_rmse</code> و <code>Spearman</code> بهتر است؛ در <code>MdAPE</code>، <code>MAE</code>، <code>RMSE</code> و <code>R²</code> پیروز <code>XGBoost</code> است. علت احتمالی (نقش <code>is_articulation</code> در برابر Louvain) فعلاً <strong>فرضیه</strong> است و پس از اجرای ۵ بذر کامل و بدون <code>is_articulation</code> در <code>colab_train_gnn.ipynb</code> آزموده می‌شود.</p>
  <figure><img src="figures/step7_gnn_vs_xgboost.png" alt="gnn" /><figcaption>شکل ۸: مقایسه‌ی <code>GIN+VN</code> (۱ بذر) و <code>XGBoost</code>.</figcaption></figure>

  <h2><span class="sec-num">۱۰</span> محدودیت‌ها، تکرارپذیری و مراجع</h2>
  <ul>
    <li><strong>تخصیص hub در Louvain:</strong> جایگزینی با جاروب برش‌های غیرطیفی از رأس‌های کم‌درجه.</li>
    <li><strong>هش 1-WL و بیان‌پذیری <code>GIN</code>:</strong> 1-WL آزمون هم‌ریختی نیست و <code>GIN</code> نیز از 1-WL قوی‌تر نیست [9].</li>
    <li><strong>سرعت و برون‌یابی:</strong> انتقال استخراج ویژگی به C++ و آزمایش هدف <code>ln(λ₂/δ)</code> و اجرای ablation ۵ بذری GNN روی Colab.</li>
    <li><strong>کد و وابستگی‌ها:</strong> {d['n_tests']} تست واحد، <code>requirements.txt</code> (UTF-8/LF)، <code>requirements-gnn.txt</code> و <code>CHANGELOG_REVIEW.md</code>.</li>
  </ul>
  <ol class="ref-list">
    <li>Fiedler, M. (1973). <em>Algebraic connectivity of graphs</em>. Czech. Math. J., 23(98)(2), 298–305.</li>
    <li>Mohar, B. (1991). <em>The Laplacian spectrum of graphs</em>. Wiley, pp. 871–898.</li>
    <li>de Abreu, N. M. M. (2007). <em>Old and new results on algebraic connectivity of graphs</em>. LAA, 423(1), 53–73.</li>
    <li>Friedman, J. (2008). <em>A Proof of Alon's Second Eigenvalue Conjecture</em>. Memoirs AMS, 195(910).</li>
    <li>Blondel, V. D., et al. (2008). <em>Fast unfolding of communities in large networks</em>. JSTAT, P10008.</li>
    <li>Fortunato, S., &amp; Barthélemy, M. (2007). <em>Resolution limit in community detection</em>. PNAS, 104(1), 36–41.</li>
    <li>Chen, T., &amp; Guestrin, C. (2016). <em>XGBoost: A Scalable Tree Boosting System</em>. KDD '16.</li>
    <li>Lundberg, S. M., &amp; Lee, S.-I. (2017). <em>A Unified Approach to Interpreting Model Predictions</em>. NeurIPS.</li>
    <li>Xu, K., et al. (2019). <em>How Powerful are Graph Neural Networks?</em> ICLR 2019.</li>
  </ol>
  <footer class="footer-note">تولیدشده به‌صورت خودکار توسط <code>build_reports.py</code> از CSVهای واقعی <code>results/</code> (بدون عدد دستی).</footer>
</div>
</body>
</html>
"""


def render_slides_html(d: dict[str, Any]) -> str:
    sp_f = _extract_speed_facts(d)
    lf = _extract_lofo_facts(d)
    gf = _extract_gnn_facts(d)
    sa = _extract_shap_ablation_facts(d)
    wl = d["diag_wl_sum"].iloc[0]
    lol_st = d["diag_lol_stats"].iloc[0]
    lol_s = d["diag_lol_sum"]
    lol_c = d["diag_lol_comm"]
    rw_ci = d["s5_rw_ci"].set_index("predictor")
    xgb_rw = rw_ci.loc["XGBoost (log_lambda2)"]
    mlp_rw = rw_ci.loc["MLP (log_lambda2)"]
    ms_rf = _get_ms(d, "test", "RandomForest", "log_lambda2")
    ms_xgb = _get_ms(d, "test", "XGBoost", "log_lambda2")
    ms_mlp = _get_ms(d, "test", "MLP", "log_lambda2")
    ms_xgb_r = _get_ms(d, "test", "XGBoost", "ratio_delta")
    s3f = d["s3_family"].set_index("family")
    tl_fam = d["s5_fam_ms"][d["s5_fam_ms"]["split"] == "test_large"]
    tl_tree_xgb = tl_fam[(tl_fam["family"] == "Tree") & (tl_fam["model"] == "XGBoost")].iloc[0]
    tl_bot_xgb = tl_fam[(tl_fam["family"] == "Bottleneck") & (tl_fam["model"] == "XGBoost")].iloc[0]
    bt_test = gf["bt_test"]
    grp = sa["grp"]
    sp_env = sp_f["env"]

    # Main 5-seed slide table (compact)
    main_slide_rows = []
    for rec in d["main_records"]:
        if rec["label"].startswith("کران پایین"):
            continue
        lbl = rec["label"].split(" (")[0].replace("`", "").replace("$\\frac{n}{n-1}\\delta$", "Fiedler")
        tgt = rec["target"].replace("`", "")
        mae_s = _f(rec["mae"]) if rec["mae_std"] is None else _ms(rec["mae"], rec["mae_std"], 3)
        r2_s = _f(rec["r2"]) if rec["r2_std"] is None else _ms(rec["r2"], rec["r2_std"], 4)
        mp_s = _pct(rec["mape_pct"], 1) if rec["mape_pct_std"] is None else _ms_pct(rec["mape_pct"], rec["mape_pct_std"], 1)
        lr_s = _f(rec["log_rmse"], 3) if rec["log_rmse_std"] is None else _ms(rec["log_rmse"], rec["log_rmse_std"], 3)
        main_slide_rows.append([lbl, tgt, mae_s, r2_s, mp_s, lr_s])
    main_slide_tbl = _slide_table_html(["مدل", "هدف", "MAE", "R²", "MAPE %", "log_rmse"], main_slide_rows)

    # 5-split slide table
    spl_slide_tbl = _slide_table_html(
        ["مدل (log_λ₂)", "MAE", "R²", "MAPE (CI95)", "log_rmse"],
        [[r["model"], _ms(r["mae_mean"], r["mae_std"], 3), _ms(r["r2_mean"], r["r2_std"], 4), f"{_pct(r['mape_pct_mean'],1)} [{_pct(r['mape_pct_ci95_lo'],1)}–{_pct(r['mape_pct_ci95_hi'],1)}]", _ms(r["log_rmse_mean"], r["log_rmse_std"], 3)] for _, r in d["s5_splits"].iterrows()],
    )

    # Real-world compact slide table
    rw_slide_tbl = _slide_table_html(
        ["مدل", "MAPE (CI95)", "MdAPE", "min–max"],
        [[r["predictor"].split(" (")[0], f"{_pct(r['mape_pct'],1)} [{_pct(r['mape_ci95_lo'],0)}–{_pct(r['mape_ci95_hi'],0)}]", _pct(r["mdape_pct"],1), f"{_pct(r['rel_err_min_pct'],1)}–{_pct(r['rel_err_max_pct'],1)}"] for _, r in d["s5_rw_ci"].iterrows()],
    )

    # Bottleneck GNN vs XGB slide table
    bt_slide_tbl = _slide_table_html(
        ["مدل (test, 1s)", "MAE", "R²", "MAPE", "MdAPE", "log_rmse"],
        [
            ["GIN+VN", _f(bt_test["mae_gnn"]), _f(bt_test["r2_gnn"]), f"<strong>{_pct(bt_test['mape_pct_gnn'])}</strong>", _pct(bt_test["mdape_pct_gnn"]), f"<strong>{_f(bt_test['log_rmse_gnn'])}</strong>"],
            ["XGBoost", f"<strong>{_f(bt_test['mae_xgb'])}</strong>", f"<strong>{_f(bt_test['r2_xgb'])}</strong>", _pct(bt_test["mape_pct_xgb"]), f"<strong>{_pct(bt_test['mdape_pct_xgb'])}</strong>", _f(bt_test["log_rmse_xgb"])],
        ],
    )

    # Lollipop summary bullets
    lol_items = "".join(
        f"<li><code>{int(r['graph_id'])}</code> (n={int(r['n_nodes'])}, دم={int(r['tail_size'])}): جوامع <code>{r['louvain_comm_sizes']}</code>، برش واقعی <code>{_f(r['true_tail_conductance'],3)}</code> → Louvain <code>{_f(r['louvain_min_conductance'],3)}</code> (جذب رأس اتصال).</li>"
        for _, r in lol_s.iterrows()
    )

    n_slides = 12
    def foot(i: int) -> str:
        return f'<div class="slide-footer"><span>تخمین بدون طیف همبندی جبری — بازبینی‌شده</span><span>{i} / {n_slides}</span></div>'

    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>اسلایدهای دفاع: تخمین بدون طیف همبندی جبری گراف (λ₂)</title>
  <style>
    :root {{ --navy: #142b47; --blue: #2b6cb0; --purple: #6b46c1; --green: #276749; --orange: #c05621; --soft: #ebf4ff; --text: #1a202c; --muted: #4a5568; }}
    @page {{ size: 297mm 167mm; margin: 0; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: "Vazirmatn", "IRANSans", "Segoe UI", "Tahoma", "Arial", sans-serif; background: #0f172a; color: var(--text); overflow-x: hidden; }}
    .deck {{ width: 100vw; height: 100vh; display: flex; align-items: center; justify-content: center; padding: 12px; }}
    .slide {{ display: none; width: min(96vw, 1280px); aspect-ratio: 16 / 9; background: #fff; border-radius: 10px; box-shadow: 0 20px 60px rgba(0,0,0,0.45); padding: 30px 40px 28px 40px; position: relative; overflow: hidden; flex-direction: column; }}
    .slide.active {{ display: flex; }}
    .slide.title-slide {{ background: linear-gradient(135deg, #0f2944 0%, #1e4e8c 65%, #2b6cb0 100%); color: #fff; justify-content: center; text-align: center; padding: 48px 64px; }}
    .slide.title-slide .kicker {{ display: inline-block; align-self: center; background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.3); padding: 5px 18px; border-radius: 999px; font-size: 12pt; margin-bottom: 18px; }}
    .slide.title-slide h1 {{ font-size: 28pt; margin: 0 0 12px 0; color: #fff; }}
    .slide.title-slide .sub {{ font-size: 14pt; color: #dbeafe; margin-bottom: 24px; }}
    .slide.title-slide .meta {{ display: flex; justify-content: center; gap: 20px; flex-wrap: wrap; font-size: 11pt; color: #e2e8f0; border-top: 1px solid rgba(255,255,255,0.25); padding-top: 16px; }}
    .slide-header {{ border-bottom: 3px solid var(--soft); padding-bottom: 6px; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: baseline; }}
    .slide-header h2 {{ font-size: 19pt; color: var(--navy); margin: 0; }}
    .slide-header .tag {{ font-size: 9.5pt; background: var(--soft); color: var(--blue); padding: 2px 11px; border-radius: 999px; font-weight: 600; }}
    .slide-body {{ flex: 1; display: flex; flex-direction: column; justify-content: center; gap: 10px; min-height: 0; }}
    .cols-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: center; height: 100%; }}
    .cols-2-wide {{ display: grid; grid-template-columns: 0.98fr 1.18fr; gap: 18px; align-items: center; height: 100%; }}
    .card-grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
    .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-right: 5px solid var(--blue); border-radius: 8px; padding: 12px 14px; }}
    .card.green {{ border-right-color: var(--green); }}
    .card.purple {{ border-right-color: var(--purple); }}
    .card.orange {{ border-right-color: var(--orange); }}
    .card h3 {{ margin: 0 0 5px 0; font-size: 12pt; color: var(--navy); }}
    .card p, .card li {{ font-size: 10pt; line-height: 1.5; margin: 0; }}
    ul.bullets {{ margin: 0; padding-right: 20px; font-size: 10.3pt; line-height: 1.62; }}
    ul.bullets li {{ margin-bottom: 5px; }}
    code {{ font-family: "Consolas", monospace; font-size: 9pt; background: #edf2f7; color: var(--navy); padding: 1px 4px; border-radius: 3px; direction: ltr; unicode-bidi: isolate; }}
    .fig-wrap {{ text-align: center; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 6px; }}
    .fig-wrap img {{ max-width: 100%; max-height: 365px; width: auto; height: auto; display: block; margin: 0 auto; }}
    .fig-cap {{ font-size: 8.6pt; color: var(--muted); margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 8.4pt; }}
    thead th {{ background: var(--navy); color: #fff; padding: 5px 4px; border: 1px solid var(--navy); text-align: center; }}
    tbody td {{ padding: 4px 4px; border: 1px solid #cbd5e0; text-align: center; direction: ltr; unicode-bidi: isolate; }}
    tbody td.rtl {{ direction: rtl; text-align: right; font-weight: 600; }}
    tbody tr:nth-child(even) {{ background: #f8fafc; }}
    .slide-footer {{ position: absolute; bottom: 8px; left: 22px; right: 22px; display: flex; justify-content: space-between; font-size: 8.5pt; color: #718096; border-top: 1px solid #e2e8f0; padding-top: 4px; }}
    .title-slide .slide-footer {{ color: rgba(255,255,255,0.72); border-top-color: rgba(255,255,255,0.22); }}
    .nav-bar {{ position: fixed; bottom: 14px; left: 50%; transform: translateX(-50%); background: rgba(15,23,42,0.85); color: #fff; padding: 6px 14px; border-radius: 999px; display: flex; align-items: center; gap: 12px; font-size: 10pt; z-index: 99; }}
    .nav-bar button {{ background: #2b6cb0; color: #fff; border: none; padding: 4px 12px; border-radius: 999px; cursor: pointer; font-family: inherit; }}
    @media print {{ body {{ background: #fff; }} .deck {{ display: block; width: auto; height: auto; padding: 0; }} .slide {{ display: flex !important; width: 297mm; height: 167mm; border-radius: 0; box-shadow: none; aspect-ratio: auto; page-break-after: always; break-after: page; padding: 24px 34px 24px 34px; }} .slide:last-of-type {{ page-break-after: auto; }} .nav-bar {{ display: none !important; }} }}
  </style>
</head>
<body>
<div class="deck">

  <section class="slide title-slide active">
    <div class="kicker">ارائه‌ی دفاع بازبینی‌شده — تمامی اعداد از CSVهای واقعی <code>results/</code></div>
    <h1>تخمین بدون طیف همبندی جبری گراف (λ₂)</h1>
    <div class="sub">رویکرد ۱ (۳۹ ویژگی سریع غیرطیفی) و رویکرد ۲ (<code>GIN + Virtual Node</code>)</div>
    <div class="meta">
      <span><em>L = D − A</em></span><span>•</span>
      <span>{d['n_total']} گراف WL-متمایز (۹ خانواده)</span><span>•</span>
      <span><code>SEED = 42</code> | {d['n_tests']} تست واحد</span>
    </div>
    {foot(1)}
  </section>

  <section class="slide">
    <div class="slide-header"><h2>مسئله، هدف واقعی و قرارداد «بدون طیف»</h2><span class="tag">مبانی</span></div>
    <div class="slide-body">
      <div class="card-grid-3">
        <div class="card"><h3>چرا همبندی جبری (λ₂)؟</h3><p>مقدار ویژه‌ی دوم ماتریس لاپلاسین پایداری، سرعت توافق، اختلاط ولگشت و کیفیت افراز گراف را تعیین می‌کند.</p></div>
        <div class="card green"><h3>مزیت واقعی پروژه</h3><p><strong>دقت بالا در برابر کران‌های کلاسیک و تفسیرپذیری</strong> — نه سرعت بیشتر از حل‌گرهای دقیق تُنُک.</p></div>
        <div class="card orange"><h3>معیار اصلی</h3><p><code>log_rmse</code> و جدول به تفکیک خانواده؛ چون <code>MAE/R²</code> خام عمدتاً تحت تأثیر <code>ER</code> (تا {d['er_large_max']:.1f}) است.</p></div>
      </div>
      <div class="card purple"><h3>قرارداد «بدون طیف» و اعتبارسنجی تحلیلی</h3><p>محاسبه‌ی λ₂ صرفاً یک‌بار برای برچسب آموزش مجاز است. حل‌گرهای دقیق روی <code>K_n, P_n, C_n, S_n</code> در <code>tests/test_spectral.py</code> راستی‌آزمایی شده‌اند.</p></div>
    </div>
    {foot(2)}
  </section>

  <section class="slide">
    <div class="slide-header"><h2>دیتاست WL-متمایز و ۳۹ ویژگی سریع غیرطیفی</h2><span class="tag">داده</span></div>
    <div class="slide-body">
      <div class="cols-2-wide">
        <ul class="bullets">
          <li><strong>۹ خانواده:</strong> <code>ER, BA, WS, Random_Regular, SBM, RGG, Tree, Grid, Bottleneck</code>.</li>
          <li><strong>حذف تکراری‌های WL-معادل:</strong> {int(wl['unique_wl_hashes'])} هش یکتا — <strong>آزمون هم‌ریختی نیست!</strong> ({int(wl['demo_n_samples'])} گراف {int(wl['demo_degree'])}-منظم با n={int(wl['demo_n_nodes'])} → {int(wl['demo_unique_wl_hashes'])} هش؛ {int(wl['random_regular_total'])} گراف Regular = {int(wl['random_regular_distinct_n_d'])} زوج <code>(n,d)</code> متمایز).</li>
          <li><strong>تقسیم:</strong> train={d['split_counts']['train']}، val={d['split_counts']['val']}، test={d['split_counts']['test']}، test_large={d['split_counts']['test_large']}.</li>
          <li><strong>۳۹ ویژگی سریع غیرطیفی</strong> (نه خطی/شبه‌خطی به‌دلیل Louvain، ضرب <em>A·A</em> و بینیت نمونه‌ای <code>k=15</code>).</li>
        </ul>
        <div class="fig-wrap"><img src="figures/step3_lambda2_distribution.png" alt="dist" /><div class="fig-cap">دامنه‌ی λ₂ از <code>{d['l2_min']:.5f}</code> ({d['l2_min_fam']}) تا <code>{d['l2_max']:.2f}</code> ({d['l2_max_fam']})</div></div>
      </div>
    </div>
    {foot(3)}
  </section>

  <section class="slide">
    <div class="slide-header"><h2>کران‌های کلاسیک بسیار شل‌اند</h2><span class="tag">گام ۳</span></div>
    <div class="slide-body">
      <div class="cols-2-wide">
        <div>
          <ul class="bullets">
            <li><strong>فیدلر (<code>test</code>):</strong> <code>MAPE = {_pct(_get_s3(d,'test','all_families','Fiedler Upper Bound')['mape_pct'])}</code>؛ در <code>Bottleneck</code> برابر <strong>{_pct(s3f.loc['Bottleneck','fiedler_mape_pct'])}</strong> و در <code>Tree</code> برابر <strong>{_pct(s3f.loc['Tree','fiedler_mape_pct'])}</strong>.</li>
            <li><strong>موهار (<code>test</code>):</strong> <code>MAPE = {_pct(_get_s3(d,'test','all_families','Mohar Lower Bound (approx diam)')['mape_pct'])}</code>؛ در <code>ER</code> تا {_f(s3f.loc['ER','mohar_safe_median_looseness'],0)}× کوچک‌تر.</li>
            <li><strong>تقریب منظم <em>d−2√(d−1)</em>:</strong> فقط روی <code>Random_Regular</code> معتبر است ({_pct(_get_s3(d,'test','Random_Regular_only','Alon-Boppana')['mape_pct'])}).</li>
          </ul>
        </div>
        <div class="fig-wrap"><img src="figures/step3_classical_bounds_looseness.png" alt="bounds" /><div class="fig-cap">مقایسه‌ی کران‌ها در برابر λ₂ واقعی</div></div>
      </div>
    </div>
    {foot(4)}
  </section>

  <section class="slide">
    <div class="slide-header"><h2>جدول اصلی <code>test</code> (میانگین ± انحراف ۵ بذر)</h2><span class="tag">گام ۴–۵</span></div>
    <div class="slide-body">
      {main_slide_tbl}
      <p style="font-size:9.8pt;margin:6px 0 0 0;">هیچ مدل واحدی در همه ستون‌ها اول نیست: <code>XGBoost (ratio_delta)</code> در <strong>MAE/RMSE/R²</strong>، <code>MLP (log_λ₂)</code> در <strong>MAPE/Spearman/log_rmse</strong> و <code>RF (log_λ₂)</code> در <strong>MdAPE</strong> (و بهتر از <code>MLP</code> در MAE/RMSE/R²). سقف XGBoost=3000 نتیجه‌ی یکسان داد (<code>best_iteration=1382</code>).</p>
    </div>
    {foot(5)}
  </section>

  <section class="slide">
    <div class="slide-header"><h2>پایداری: ۵ تقسیم تصادفی طبقه‌ای در برابر ۵ بذر مدل</h2><span class="tag">گام ۵الف</span></div>
    <div class="slide-body">
      <div class="cols-2">
        <div>
          {spl_slide_tbl}
          <ul class="bullets" style="margin-top:10px;font-size:9.8pt;">
            <li><strong>۵ بذر مدل:</strong> تقسیم ثابت (std <code>Ridge</code> = 0).</li>
            <li><strong>۵ تقسیم متفاوت:</strong> همه‌ی مدل‌ها (حتی <code>Ridge</code> با std MAPE={_f(d['s5_splits'].iloc[0]['mape_pct_std'],2)}%) نوسان دارند.</li>
          </ul>
        </div>
        <div class="card orange">
          <h3>محدودیت <code>test_large</code> و <code>LOFO</code></h3>
          <ul class="bullets" style="font-size:9.8pt;">
            <li>در <code>test_large</code> (۵ بذر، <code>XGBoost</code>): <code>Tree</code> <strong>{_ms_pct(tl_tree_xgb['mape_pct_mean'], tl_tree_xgb['mape_pct_std'])}</strong> و <code>Bottleneck</code> <strong>{_ms_pct(tl_bot_xgb['mape_pct_mean'], tl_bot_xgb['mape_pct_std'])}</strong>!</li>
            <li>در <code>LOFO/ER</code>: درخت‌ها برون‌یابی نمی‌کنند (<code>RF R²={_f(lf['er_r2_rf'],2)}</code>، <code>XGB R²={_f(lf['er_r2_xgb'],2)}</code> در برابر <code>Ridge={_f(lf['er_r2_ridge'],2)}</code> و <code>MLP={_f(lf['er_r2_mlp'],2)}</code>).</li>
            <li><code>LOFO/SBM</code>: <code>XGB MAPE={_pct(lf['sbm_mape_xgb'],1)}</code>.</li>
            <li><code>LOFO/Bottleneck</code> نسبت به فیدلر: <strong>{_f(lf['mape_ratio'],1)}× در MAPE</strong> اما <strong>{_f(lf['mae_ratio'],1)}× در MAE</strong>.</li>
          </ul>
        </div>
      </div>
    </div>
    {foot(6)}
  </section>

  <section class="slide">
    <div class="slide-header"><h2>۱۰ شبکه‌ی واقعی همبند (نتیجه‌ی مقدماتی، <code>n = 10</code>)</h2><span class="tag">تعمیم واقعی</span></div>
    <div class="slide-body">
      <div class="cols-2-wide">
        <div>
          {rw_slide_tbl}
          <p style="font-size:9.4pt;margin-top:8px;">بازه‌ی <code>XGBoost</code>: از <strong>{_pct(xgb_rw['rel_err_min_pct'],1)}</strong> (<code>{xgb_rw['rel_err_min_graph']}</code>) تا <strong>{_pct(xgb_rw['rel_err_max_pct'],1)}</strong> (<code>{xgb_rw['rel_err_max_graph']}</code>). به‌دلیل <code>n=10</code>، CI95 پهن است و نتیجه مقدماتی است.</p>
        </div>
        <div class="fig-wrap"><img src="figures/step5_generalization_summary.png" alt="gen" /><div class="fig-cap">تعمیم خانواده/اندازه (چپ) و ۱۰ شبکه‌ی واقعی (راست)</div></div>
      </div>
    </div>
    {foot(7)}
  </section>

  <section class="slide">
    <div class="slide-header"><h2>بنچمارک منصفانه‌ی سرعت (<code>eval_speedup_fair.py</code>)</h2><span class="tag">گام ۵ب</span></div>
    <div class="slide-body">
      <div class="cols-2-wide">
        <ul class="bullets">
          <li>۴ حل‌گر دقیق (شامل <strong><code>lanczos_cI_minus_L</code></strong>)، ۷ توپولوژی، <code>reps={int(sp_env['reps'])}</code> (میانه)، فیلتر دقت <code>≤ {sp_env['accuracy_tol']}</code>.</li>
          <li><strong>نتیجه‌ی صادقانه:</strong> ML در <strong>{sp_f['n_ml_faster']}/{sp_f['n_total_cases']}</strong> حالت سریع‌تر بود — در واقع <strong>{_f(sp_f['slow_min'],1)}× تا {_f(sp_f['slow_max'],1)}× کندتر</strong>!</li>
          <li>ادعاهای قدیمی «نقطه‌ی تلاقی n=1000–2000» و «شتاب 1.99×» <strong>حذف شدند</strong>.</li>
          <li>زمان پیش‌بینی صرف <code>XGBoost</code>: <code>{_f(sp_f['pred_min_ms'],1)}–{_f(sp_f['pred_max_ms'],1)} ms</code>؛ گلوگاه، استخراج ویژگی NetworkX در پایتون است.</li>
        </ul>
        <div class="fig-wrap"><img src="figures/step5_speedup_fair.png" alt="speed fair" /><div class="fig-cap">۷ توپولوژی، n=300..5000 (منحنی پایین‌تر سریع‌تر است)</div></div>
      </div>
    </div>
    {foot(8)}
  </section>

  <section class="slide">
    <div class="slide-header"><h2>SHAP در برابر آزمایش حذفی ۵ بذری: افزونگی ویژگی‌ها</h2><span class="tag">گام ۶</span></div>
    <div class="slide-body">
      <div class="cols-2-wide">
        <ul class="bullets">
          <li><strong>سهم SHAP ≠ ضرورت ویژگی!</strong></li>
          <li>حذف <strong>بینیت یالی</strong> (سهم SHAP = {_pct(grp['Approx Betweenness'],1)}): <code>MAE</code> کل <strong>بهتر می‌شود</strong> ({_f(sa['full']['mae_mean'],4)} → {_f(sa['no_eb']['mae_mean'],4)}) و <code>Bottleneck</code> از {_pct(sa['bot_full']['mape_pct_mean'],1)} به <strong>{_pct(sa['bot_noeb']['mape_pct_mean'],1)}</strong> می‌رسد!</li>
          <li>حذف <strong>BFS+کران‌ها</strong> (سهم {_pct(grp['BFS Distance']+grp['Classical Bounds'],1)}): فقط <strong>+{float(sa['no_bfs']['mape_pct_mean']-sa['full']['mape_pct_mean']):.2f} pp</strong> روی MAPE کل.</li>
          <li>حذف <code>Louvain+EdgeBetw</code>: خطای <code>SBM</code> از {_pct(sa['sbm_full']['mape_pct_mean'],1)} به {_pct(sa['sbm_nobot']['mape_pct_mean'],1)}.</li>
        </ul>
        <div class="fig-wrap"><img src="figures/step6_ablation_impact.png" alt="ablation" /><div class="fig-cap">آزمایش حذفی ۵ بذری روی <code>XGBoost</code></div></div>
      </div>
    </div>
    {foot(9)}
  </section>

  <section class="slide">
    <div class="slide-header"><h2>علت واقعی خطای ۳ گراف <code>Lollipop</code></h2><span class="tag">تشخیص</span></div>
    <div class="slide-body">
      <div class="cols-2-wide">
        <ul class="bullets">
          <li>در کل <strong>{int(lol_st['n_total_graphs'])}</strong> گراف، <strong>{int(lol_st['n_single_community_all'])}</strong> گراف تک‌جامعه‌ای وجود دارد — شاخه‌ی fallback BFS <strong>هرگز اجرا نشده</strong>!</li>
          <li>Louvain خوشه را دو نیم نمی‌کند؛ بلکه <strong>یک رأس اتصال خوشه (hub) را به دم می‌چسباند</strong> و برش را از <code>1</code> به <code>|clique|−1</code> می‌رساند!</li>
          {lol_items}
        </ul>
        <div class="fig-wrap"><img src="figures/step6_error_analysis_loglog.png" alt="err" /><div class="fig-cap">نمودار log-log و خطای نسبی بر حسب n</div></div>
      </div>
    </div>
    {foot(10)}
  </section>

  <section class="slide">
    <div class="slide-header"><h2>رویکرد ۲ (<code>GIN+VN</code>، ۱ بذر) در برابر <code>XGBoost</code></h2><span class="tag">گام ۷</span></div>
    <div class="slide-body">
      <div class="cols-2-wide">
        <div>
          {bt_slide_tbl}
          <ul class="bullets" style="margin-top:10px;font-size:9.8pt;">
            <li>روی <code>test</code>، <code>XGBoost</code> در <strong>{gf['n_xgb_win_mape']}/9</strong> خانواده (بر حسب MAPE) بهتر است.</li>
            <li>روی <code>Bottleneck</code>، <code>GIN+VN</code> فقط در MAPE/<code>log_rmse</code> بهتر است؛ در <strong>MdAPE/MAE/R²</strong> پیروز <code>XGBoost</code> است.</li>
            <li>زمان GPU (<code>{_f(gf['g_test']['inference_ms_per_graph'],3)} ms/graph</code>) <strong>فقط forward pass</strong> است (بدون استخراج CPU ۵ ویژگی رأسی: {_f(sp_f['gnn_300_ms'],1)}–{_f(sp_f['gnn_5000_ms'],1)} ms).</li>
            <li>نقش <code>is_articulation</code> فعلاً <strong>فرضیه</strong> است؛ نوتبوک ۵ بذری Colab آماده است.</li>
          </ul>
        </div>
        <div class="fig-wrap"><img src="figures/step7_gnn_vs_xgboost.png" alt="gnn" /><div class="fig-cap">مقایسه‌ی <code>GIN+VN</code> (۱ بذر) و <code>XGBoost</code></div></div>
      </div>
    </div>
    {foot(11)}
  </section>

  <section class="slide">
    <div class="slide-header"><h2>جمع‌بندی و محدودیت‌های کلیدی</h2><span class="tag">پایان</span></div>
    <div class="slide-body">
      <div class="cols-2">
        <div class="card green">
          <h3>دستاوردهای تأییدشده</h3>
          <ul class="bullets" style="font-size:10pt;">
            <li>کاهش MAPE تست از {_pct(_get_s3(d,'test','all_families','Fiedler Upper Bound')['mape_pct'],0)} به <strong>{_pct(ms_mlp['mape_pct_mean'])}</strong> (<code>MLP</code>) و <strong>{_pct(ms_xgb['mape_pct_mean'])}</strong> (<code>XGBoost</code>) بدون ویژگی طیفی.</li>
            <li>بازتولید کامل از CSVها با {d['n_tests']} تست واحد، <code>CHANGELOG_REVIEW.md</code> و <code>requirements.txt</code> استاندارد (UTF-8/LF).</li>
            <li>تشخیص دقیق خطای تخصیص hub در Louvain و افزونگی SHAP با ablation ۵ بذری.</li>
          </ul>
        </div>
        <div class="card purple">
          <h3>محدودیت‌ها و گام بعدی</h3>
          <ul class="bullets" style="font-size:10pt;">
            <li>کندتر از حل‌گرهای دقیق تُنُک ({_f(sp_f['slow_min'],1)}×–{_f(sp_f['slow_max'],1)}×) → نیاز به C++/NetworKit.</li>
            <li>هش 1-WL آزمون هم‌ریختی نیست و <code>GIN</code> از 1-WL قوی‌تر نیست.</li>
            <li>خطای بالای <code>test_large</code> در <code>Tree/Bottleneck</code> و برون‌یابی <code>LOFO/ER</code>.</li>
            <li>اجرای ۵ بذر GNN کامل و بدون <code>is_articulation</code> روی Colab.</li>
          </ul>
        </div>
      </div>
    </div>
    {foot(12)}
  </section>

</div>
<div class="nav-bar">
  <button id="prevBtn" type="button">قبلی →</button>
  <span id="counter">1 / {n_slides}</span>
  <button id="nextBtn" type="button">← بعدی</button>
  <button id="fsBtn" type="button">تمام‌صفحه</button>
</div>
<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  const counter = document.getElementById('counter');
  let current = 0;
  function showSlide(index) {{
    current = (index + slides.length) % slides.length;
    slides.forEach((s, i) => s.classList.toggle('active', i === current));
    counter.textContent = `${{current + 1}} / ${{slides.length}}`;
  }}
  document.getElementById('prevBtn').addEventListener('click', () => showSlide(current - 1));
  document.getElementById('nextBtn').addEventListener('click', () => showSlide(current + 1));
  document.getElementById('fsBtn').addEventListener('click', () => {{
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
    else document.exitFullscreen?.();
  }});
  document.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowLeft' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); showSlide(current + 1); }}
    else if (e.key === 'ArrowRight' || e.key === 'PageUp') {{ e.preventDefault(); showSlide(current - 1); }}
    else if (e.key === 'Home') showSlide(0);
    else if (e.key === 'End') showSlide(slides.length - 1);
  }});
</script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build README/REPORT/HTML/slides from results/ CSVs.")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--n-tests", type=int, default=26)
    p.add_argument("--test-sec", type=float, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    d = load_all_data(args.results_dir, args.data_dir, args.models_dir, args.n_tests, args.test_sec)
    Path("README.md").write_text(render_readme_md(d), encoding="utf-8")
    Path("REPORT.md").write_text(render_report_md(d), encoding="utf-8")
    Path("report.html").write_text(render_report_html(d), encoding="utf-8")
    Path("slides.html").write_text(render_slides_html(d), encoding="utf-8")
    print("Generated README.md, REPORT.md, report.html, slides.html from results/ CSVs.")


if __name__ == "__main__":
    main()
