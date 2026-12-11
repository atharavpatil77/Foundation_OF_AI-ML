from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from forecasting import (
    build_features,
    create_manager_pdf,
    make_submission,
    manager_recommendations,
    predict_future,
    temporal_split,
)


class ConstantEstimator:
    def __init__(self, value: float):
        self.value = value
        self.seen: list[pd.DataFrame] = []

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        self.seen.append(features.copy())
        return np.full(len(features), self.value)


def sample_history(days: int = 40) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "store": [1] * days,
            "item": [1] * days,
            "sales": np.arange(days, dtype=float),
        }
    )


class ForecastingTests(unittest.TestCase):
    def test_lag_and_rolling_features_use_only_prior_sales(self):
        features = build_features(sample_history())
        row = features.loc[features["date"] == pd.Timestamp("2020-01-29")].iloc[0]
        self.assertEqual(row["lag_1"], 27)
        self.assertEqual(row["lag_7"], 21)
        self.assertEqual(row["rolling_mean_7"], 24)
        self.assertEqual(row["rolling_mean_28"], 13.5)

    def test_time_split_keeps_validation_after_training(self):
        features = build_features(sample_history(80))
        training, validation, cutoff = temporal_split(features, holdout_days=14)
        self.assertLess(training["date"].max(), cutoff)
        self.assertGreaterEqual(validation["date"].min(), cutoff)
        self.assertEqual(validation["date"].nunique(), 14)

    def test_recursive_forecast_uses_prior_predictions(self):
        history = sample_history()
        estimator = ConstantEstimator(10)
        model = {"estimator": estimator}
        forecasts = predict_future(
            model,
            history,
            history["date"].max() + pd.Timedelta(days=1),
            horizon=2,
            stores=[1],
            items=[1],
        )
        self.assertEqual(forecasts["forecast_sales"].tolist(), [10.0, 10.0])
        self.assertEqual(estimator.seen[1].iloc[0]["lag_1"], 10.0)

    def test_recommendation_never_goes_below_zero(self):
        forecast = pd.DataFrame(
            {"item": [1, 1], "forecast_sales": [2.0, 3.0]}
        )
        history = sample_history().assign(item=1)
        inventory = pd.DataFrame({"item": [1], "on_hand": [100], "incoming": [0]})
        result = manager_recommendations(forecast, history, inventory)
        self.assertEqual(result.loc[0, "recommended_order"], 0)

    def test_submission_is_joined_by_date_store_item_and_sorted_by_id(self):
        test = pd.DataFrame(
            {
                "id": [1, 0],
                "date": pd.to_datetime(["2021-01-02", "2021-01-01"]),
                "store": [1, 1],
                "item": [1, 1],
            }
        )
        forecasts = pd.DataFrame(
            {
                "date": pd.to_datetime(["2021-01-01", "2021-01-02"]),
                "store": [1, 1],
                "item": [1, 1],
                "forecast_sales": [5.4, 7.6],
            }
        )
        submission = make_submission(test, forecasts)
        self.assertEqual(submission["id"].tolist(), [0, 1])
        self.assertEqual(submission["sales"].tolist(), [5, 8])

    def test_manager_sheet_is_a_pdf(self):
        recommendations = pd.DataFrame(
            {
                "item": [1],
                "on_hand": [3],
                "incoming": [0],
                "expected_7_day_demand": [24.5],
                "daily_sales_std": [2.4],
                "safety_stock": [6.0],
                "recommended_order": [28],
            }
        )
        document = create_manager_pdf(recommendations, 1, "2021-01-01")
        self.assertTrue(document.startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()
