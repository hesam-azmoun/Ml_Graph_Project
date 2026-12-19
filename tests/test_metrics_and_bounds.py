"""Unit tests for regression metrics and classical bound helpers."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.bounds import (
    clip_predictions_to_bounds,
    predict_fiedler_upper,
    predict_mohar_lower_safe,
    predict_regular_alon_boppana,
)
from src.metrics import compute_regression_metrics


class TestMetricsAndBounds(unittest.TestCase):
    """Verify metric calculations, edge cases, and bound clipping."""

    def test_metrics_perfect_prediction(self) -> None:
        y = np.array([0.1, 0.5, 2.0, 10.0])
        m = compute_regression_metrics(y, y)
        self.assertAlmostEqual(m["mae"], 0.0)
        self.assertAlmostEqual(m["rmse"], 0.0)
        self.assertAlmostEqual(m["r2"], 1.0)
        self.assertAlmostEqual(m["mape_pct"], 0.0)
        self.assertAlmostEqual(m["mdape_pct"], 0.0)
        self.assertAlmostEqual(m["spearman"], 1.0)
        self.assertAlmostEqual(m["log_rmse"], 0.0)

    def test_metrics_constant_prediction_no_nan(self) -> None:
        y = np.array([0.2, 1.0, 5.0])
        yp = np.array([2.0, 2.0, 2.0])
        m = compute_regression_metrics(y, yp)
        self.assertEqual(m["spearman"], 0.0)
        self.assertTrue(np.isfinite(m["mape_pct"]))

    def test_bound_clipping_and_regular_formula(self) -> None:
        df = pd.DataFrame(
            {
                "n_nodes": [20, 50],
                "deg_min": [4, 6],
                "approx_diameter": [5, 8],
                "approx_radius": [3, 5],
            }
        )
        upper = predict_fiedler_upper(df)
        lower = predict_mohar_lower_safe(df)
        raw_pred = np.array([100.0, 1e-6])
        clipped = clip_predictions_to_bounds(raw_pred, df)
        self.assertAlmostEqual(clipped[0], upper[0])
        self.assertAlmostEqual(clipped[1], lower[1])

        reg_pred = predict_regular_alon_boppana(df)
        self.assertAlmostEqual(reg_pred[0], 4.0 - 2.0 * np.sqrt(3.0))
        self.assertAlmostEqual(reg_pred[1], 6.0 - 2.0 * np.sqrt(5.0))


if __name__ == "__main__":
    unittest.main()
