from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from forecasting import DATA_DIR, load_model, predict_future


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load a saved Kirana model and print its next-week sales forecast."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/final_model.joblib"),
        help="Path to the joblib model produced by the Model lab.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing train.csv.",
    )
    parser.add_argument("--store", type=int, help="Limit the printed forecast to one store.")
    args = parser.parse_args()

    history = pd.read_csv(args.data_dir / "train.csv", parse_dates=["date"])
    model = load_model(args.model)
    forecast = predict_future(
        model,
        history,
        history["date"].max() + pd.Timedelta(days=1),
        horizon=7,
        stores=[args.store] if args.store is not None else None,
    )
    print(f"Model: {model['model_name']} · trained through {model['trained_through']}")
    print(forecast.to_string(index=False, formatters={"forecast_sales": "{:.1f}".format}))
    print("\nExpected units by day:")
    print(
        forecast.groupby("date", as_index=False)["forecast_sales"]
        .sum()
        .to_string(index=False, formatters={"forecast_sales": "{:.1f}".format})
    )


if __name__ == "__main__":
    main()
