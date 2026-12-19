"""Unit tests for tabular model wrappers, target transforms, and leakage guards."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS
from src.models import (
    extract_feature_matrix,
    fit_tabular_model,
    inverse_transform_target,
    predict_lambda2,
    transform_target,
)


class TestTabularModels(unittest.TestCase):
    """Verify target inversion, leakage prevention, and model fit/predict."""

    def test_target_transforms_invert_exactly(self) -> None:
        y = np.array([0.002, 0.45, 8.5, 32.0])
        delta = np.array([1.0, 3.0, 10.0, 35.0])
        for mode in ("raw", "log_lambda2", "ratio_delta"):
            z = transform_target(y, delta, mode)
            recovered = inverse_transform_target(z, delta, mode)
            np.testing.assert_allclose(recovered, y, rtol=1e-10)

    def test_forbidden_columns_raise(self) -> None:
        df = pd.DataFrame({"lambda2": [1.0], "n_nodes": [20.0]})
        with self.assertRaises(ValueError):
            extract_feature_matrix(df, ["lambda2", "n_nodes"])
        with self.assertRaises(ValueError):
            extract_feature_matrix(df, ["family", "n_nodes"])

    def test_fit_and_clipped_predict_smoke(self) -> None:
        rng = np.random.default_rng(42)
        n_rows = 40
        data = {col: rng.uniform(1.0, 10.0, size=n_rows) for col in FEATURE_COLUMNS}
        data["n_nodes"] = rng.integers(20, 60, size=n_rows).astype(float)
        data["deg_min"] = rng.integers(1, 6, size=n_rows).astype(float)
        data["approx_radius"] = rng.integers(2, 8, size=n_rows).astype(float)
        data["bound_fiedler_upper"] = (data["n_nodes"] / (data["n_nodes"] - 1.0)) * data["deg_min"]
        data["bound_mohar_lower_safe"] = 4.0 / (data["n_nodes"] * 2.0 * data["approx_radius"])
        data["lambda2"] = 0.5 * (data["bound_mohar_lower_safe"] + data["bound_fiedler_upper"])
        df = pd.DataFrame(data)

        model = fit_tabular_model("Ridge", {"alpha": 1.0}, df, target_mode="log_lambda2")
        preds = predict_lambda2(model, df, target_mode="log_lambda2", clip_bounds=True)
        self.assertEqual(preds.shape, (n_rows,))
        self.assertTrue(np.all(preds >= df["bound_mohar_lower_safe"].to_numpy() - 1e-12))
        self.assertTrue(np.all(preds <= df["bound_fiedler_upper"].to_numpy() + 1e-12))


if __name__ == "__main__":
    unittest.main()
