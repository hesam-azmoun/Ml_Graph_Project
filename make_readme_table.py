"""Generate the README/REPORT main test table strictly from results/ CSV files (Item 1).

Reads:
- ``results/step3_nonml_baselines_overall.csv`` (Fiedler upper, Mohar lower approx)
- ``results/step4_target_comparison.csv`` (DummyMean raw, bound-clipped)
- ``results/step5_multiseed_summary.csv`` (5-seed mean +/- std on test split)

Automatically bolds the best value in each metric column:
- Minimum for: ``mae``, ``rmse``, ``mape_pct``, ``mdape_pct``, ``log_rmse``
- Maximum for: ``r2``, ``spearman``

No metric numbers are hardcoded anywhere in this script.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

METRIC_DIRECTIONS: dict[str, str] = {
    "mae": "min",
    "rmse": "min",
    "r2": "max",
    "mape_pct": "min",
    "mdape_pct": "min",
    "spearman": "max",
    "log_rmse": "min",
}

METRIC_ORDER: tuple[str, ...] = (
    "mae",
    "rmse",
    "r2",
    "mape_pct",
    "mdape_pct",
    "spearman",
    "log_rmse",
)

METRIC_HEADERS: dict[str, str] = {
    "mae": "MAE",
    "rmse": "RMSE",
    "r2": "$R^2$",
    "mape_pct": "MAPE (%)",
    "mdape_pct": "MdAPE (%)",
    "spearman": "Spearman",
    "log_rmse": "`log_rmse`",
}

TABULAR_ROWS_SPEC: tuple[tuple[str, str, str], ...] = (
    ("Ridge", "log_lambda2", "`Ridge` (با برش کران، ۵ بذر)"),
    ("RandomForest", "log_lambda2", "`RandomForest` (با برش کران، ۵ بذر)"),
    ("XGBoost", "log_lambda2", "`XGBoost` (با برش کران، ۵ بذر)"),
    ("MLP", "log_lambda2", "`MLP` (با برش کران، ۵ بذر)"),
    ("RandomForest", "ratio_delta", "`RandomForest` (با برش کران، ۵ بذر)"),
    ("XGBoost", "ratio_delta", "`XGBoost` (با برش کران، ۵ بذر)"),
)


def find_best_row_indices(
    records: list[dict[str, Any]],
    metric_directions: dict[str, str] = METRIC_DIRECTIONS,
    *,
    tol: float = 1e-12,
) -> dict[str, set[int]]:
    """Return mapping ``metric -> set of row indices achieving the best value``.

    Supports ties within ``tol`` and ignores non-finite entries.
    """
    winners: dict[str, set[int]] = {}
    for metric, direction in metric_directions.items():
        vals = [float(r[metric]) for r in records]
        finite_indices = [i for i, v in enumerate(vals) if np.isfinite(v)]
        if not finite_indices:
            winners[metric] = set()
            continue
        if direction == "min":
            best = min(vals[i] for i in finite_indices)
        elif direction == "max":
            best = max(vals[i] for i in finite_indices)
        else:
            raise ValueError(f"Unknown direction {direction!r} for metric {metric!r}")
        winners[metric] = {i for i in finite_indices if abs(vals[i] - best) <= tol}
    return winners


def format_metric_cell(
    mean_val: float,
    std_val: float | None,
    metric: str,
    *,
    is_best: bool,
) -> str:
    """Format one numeric table cell (optionally mean +/- std) with bolding."""
    if not np.isfinite(mean_val):
        return "—"
    if metric in ("mape_pct", "mdape_pct"):
        if std_val is None:
            core = f"{mean_val:,.2f}%"
        else:
            core = f"{mean_val:,.2f}% ± {std_val:.2f}%"
    else:
        if std_val is None:
            core = f"{mean_val:.4f}"
        else:
            core = f"{mean_val:.4f} ± {std_val:.4f}"
    return f"**{core}**" if is_best else core


def load_main_table_records(results_dir: Path = Path("results")) -> list[dict[str, Any]]:
    """Assemble baseline + 5-seed tabular test records directly from CSV files."""
    step3 = pd.read_csv(results_dir / "step3_nonml_baselines_overall.csv")
    step4_target = pd.read_csv(results_dir / "step4_target_comparison.csv")
    step5 = pd.read_csv(results_dir / "step5_multiseed_summary.csv")

    records: list[dict[str, Any]] = []

    # Classical baselines on test / all_families
    s3_test = step3[(step3["split"] == "test") & (step3["subset"] == "all_families")]
    fiedler = s3_test[s3_test["baseline"].str.startswith("Fiedler Upper Bound")].iloc[0]
    mohar = s3_test[s3_test["baseline"].str.startswith("Mohar Lower Bound (approx diam)")].iloc[0]
    for label, row in (
        ("کران بالای فیدلر $\\frac{n}{n-1}\\delta$", fiedler),
        ("کران پایین موهار $\\frac{4}{n \\cdot \\widehat{\\text{diam}}}$", mohar),
    ):
        rec: dict[str, Any] = {"label": label, "target": "—", "is_multiseed": False}
        for m in METRIC_ORDER:
            rec[m] = float(row[m])
            rec[f"{m}_std"] = None
        records.append(rec)

    # DummyMean (raw, bound-clipped) from step4_target_comparison.csv
    dummy = step4_target[
        (step4_target["split"] == "test")
        & (step4_target["model"] == "DummyMean")
        & (step4_target["target_mode"] == "raw")
    ].iloc[0]
    rec_d: dict[str, Any] = {
        "label": "`DummyMean` (با برش کران، ۱ بذر)",
        "target": "`raw`",
        "is_multiseed": False,
    }
    for m in METRIC_ORDER:
        rec_d[m] = float(dummy[m])
        rec_d[f"{m}_std"] = None
    records.append(rec_d)

    # 5-seed tabular models on test
    s5_test = step5[step5["split"] == "test"]
    for model_name, target_mode, label in TABULAR_ROWS_SPEC:
        sub = s5_test[(s5_test["model"] == model_name) & (s5_test["target_mode"] == target_mode)]
        if sub.empty:
            raise ValueError(
                f"Missing row in step5_multiseed_summary.csv for test/{model_name}/{target_mode}"
            )
        row = sub.iloc[0]
        rec_m: dict[str, Any] = {
            "label": label,
            "target": f"`{target_mode}`",
            "is_multiseed": True,
        }
        for m in METRIC_ORDER:
            rec_m[m] = float(row[f"{m}_mean"])
            rec_m[f"{m}_std"] = float(row[f"{m}_std"])
        records.append(rec_m)

    return records


def render_markdown_table(
    records: list[dict[str, Any]],
    *,
    metric_order: tuple[str, ...] = METRIC_ORDER,
    metric_directions: dict[str, str] = METRIC_DIRECTIONS,
) -> str:
    """Render a Markdown table with auto-bolded column winners."""
    winners = find_best_row_indices(records, {m: metric_directions[m] for m in metric_order})

    headers = ["مدل / خط مبنا", "هدف"] + [METRIC_HEADERS[m] for m in metric_order]
    aligns = ["---", "---"] + ["---:"] * len(metric_order)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]

    for idx, rec in enumerate(records):
        cells = [str(rec["label"]), str(rec["target"])]
        for m in metric_order:
            cells.append(
                format_metric_cell(
                    float(rec[m]),
                    rec.get(f"{m}_std"),
                    m,
                    is_best=(idx in winners[m]),
                )
            )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_readme_table(results_dir: Path = Path("results")) -> tuple[str, list[dict[str, Any]]]:
    """Load CSV records and return ``(markdown_table, records)``."""
    records = load_main_table_records(results_dir)
    return render_markdown_table(records), records


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate auto-bolded README/REPORT main table.")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=None, help="Optional file to write markdown table")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    table_md, _ = build_readme_table(args.results_dir)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table_md + "\n", encoding="utf-8")
    print(table_md)


if __name__ == "__main__":
    main()
