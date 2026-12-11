from __future__ import annotations

from datetime import date
from itertools import product
from pathlib import Path
from typing import Any

import holidays
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_DIR = Path(__file__).resolve().parent / "Dataset"
TARGET = "sales"
CATEGORICAL_FEATURES = ["store", "item"]
NUMERIC_FEATURES = [
    "day_of_week",
    "day_of_year",
    "month",
    "week_of_year",
    "day_of_month",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "day_index",
    "is_festival",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
LAG_FEATURES = ["lag_1", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28"]
MODEL_NAMES = ("Linear Regression", "Random Forest", "XGBoost")


def load_data(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate the supplied training, test, and submission CSV files."""
    train = pd.read_csv(data_dir / "train.csv", parse_dates=["date"])
    test = pd.read_csv(data_dir / "test.csv", parse_dates=["date"])
    sample_submission = pd.read_csv(data_dir / "sample_submission.csv")

    required_train = {"date", "store", "item", TARGET}
    required_test = {"id", "date", "store", "item"}
    if not required_train.issubset(train.columns):
        raise ValueError(f"train.csv must contain {sorted(required_train)}")
    if not required_test.issubset(test.columns):
        raise ValueError(f"test.csv must contain {sorted(required_test)}")
    if not {"id", TARGET}.issubset(sample_submission.columns):
        raise ValueError(f"sample_submission.csv must contain id and {TARGET}")
    if train[list(required_train)].isna().any().any() or test[list(required_test)].isna().any().any():
        raise ValueError("The training and test files must not contain missing required values.")
    if train.duplicated(["date", "store", "item"]).any():
        raise ValueError("train.csv contains duplicate date/store/item records.")
    if test.duplicated(["date", "store", "item"]).any():
        raise ValueError("test.csv contains duplicate date/store/item records.")
    if (train[TARGET] < 0).any():
        raise ValueError("Sales values must be non-negative.")
    return (
        train.sort_values(["date", "store", "item"]).reset_index(drop=True),
        test.sort_values(["date", "store", "item"]).reset_index(drop=True),
        sample_submission,
    )


def _calendar_features(
    dates: pd.Series,
    stores: pd.Series,
    items: pd.Series,
    origin: pd.Timestamp,
) -> pd.DataFrame:
    dates = pd.to_datetime(dates)
    year_span = range(int(dates.dt.year.min()), int(dates.dt.year.max()) + 1)
    holiday_calendar = holidays.country_holidays("IN", years=year_span)
    return pd.DataFrame(
        {
            "store": stores.to_numpy(),
            "item": items.to_numpy(),
            "day_of_week": dates.dt.day_of_week.to_numpy(),
            "day_of_year": dates.dt.day_of_year.to_numpy(),
            "month": dates.dt.month.to_numpy(),
            "week_of_year": dates.dt.isocalendar().week.astype(int).to_numpy(),
            "day_of_month": dates.dt.day.to_numpy(),
            "is_weekend": dates.dt.day_of_week.isin([5, 6]).astype(int).to_numpy(),
            "is_month_start": dates.dt.is_month_start.astype(int).to_numpy(),
            "is_month_end": dates.dt.is_month_end.astype(int).to_numpy(),
            "day_index": (dates - origin).dt.days.to_numpy(),
            "is_festival": dates.dt.date.isin(holiday_calendar).astype(int).to_numpy(),
        }
    )


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and strictly historical lag/rolling features to daily sales."""
    frame = data.sort_values(["store", "item", "date"]).copy()
    frame["date"] = pd.to_datetime(frame["date"])
    origin = frame["date"].min()
    calendar = _calendar_features(frame["date"], frame["store"], frame["item"], origin)
    for column in calendar:
        frame[column] = calendar[column].to_numpy()

    grouped_sales = frame.groupby(["store", "item"], sort=False)[TARGET]
    for lag in (1, 7, 14, 28):
        frame[f"lag_{lag}"] = grouped_sales.shift(lag)
    for window in (7, 28):
        frame[f"rolling_mean_{window}"] = grouped_sales.transform(
            lambda series: series.shift(1).rolling(window=window, min_periods=window).mean()
        )
    return frame.dropna(subset=LAG_FEATURES).sort_values(["date", "store", "item"]).reset_index(drop=True)


def temporal_split(
    features: pd.DataFrame, holdout_days: int = 90
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    if holdout_days < 1:
        raise ValueError("holdout_days must be at least 1.")
    cutoff = features["date"].max() - pd.Timedelta(days=holdout_days - 1)
    train = features.loc[features["date"] < cutoff].copy()
    validation = features.loc[features["date"] >= cutoff].copy()
    if train.empty or validation.empty:
        raise ValueError("Not enough dated observations for the requested time-based holdout.")
    return train, validation, cutoff


def _xgboost_regressor() -> Any:
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError(
            "XGBoost is required for the model comparison. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=120,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=4,
        random_state=42,
    )


def _build_estimator(model_name: str) -> Pipeline:
    if model_name == "Linear Regression":
        regressor = LinearRegression()
    elif model_name == "Random Forest":
        regressor = RandomForestRegressor(
            n_estimators=40,
            max_depth=18,
            min_samples_leaf=2,
            max_features=0.85,
            n_jobs=-1,
            random_state=42,
        )
    elif model_name == "XGBoost":
        regressor = _xgboost_regressor()
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    preprocessor = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)],
        remainder="passthrough",
    )
    return Pipeline([("preprocessor", preprocessor), ("regressor", regressor)])


def _sample_training_rows(data: pd.DataFrame, max_rows: int | None) -> pd.DataFrame:
    if max_rows is None or len(data) <= max_rows:
        return data
    return data.sample(n=max_rows, random_state=42).sort_values(["date", "store", "item"])


def _importance_frame(estimator: Pipeline) -> pd.DataFrame:
    model = estimator.named_steps["regressor"]
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_).reshape(-1))
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    names = estimator.named_steps["preprocessor"].get_feature_names_out()
    grouped: dict[str, float] = {}
    for name, importance in zip(names, importances, strict=True):
        feature = name.split("__", maxsplit=1)[-1]
        if feature.startswith("store_"):
            feature = "store"
        elif feature.startswith("item_"):
            feature = "item"
        grouped[feature] = grouped.get(feature, 0.0) + float(importance)
    return (
        pd.DataFrame({"feature": list(grouped), "importance": list(grouped.values())})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def evaluate_models(
    features: pd.DataFrame, holdout_days: int = 90, max_train_rows: int | None = 100_000
) -> tuple[pd.DataFrame, dict[str, Pipeline], pd.DataFrame, pd.Timestamp]:
    """Compare the lag-7 baseline and three regressors on a chronological holdout."""
    training, validation, cutoff = temporal_split(features, holdout_days)
    train_sample = _sample_training_rows(training, max_train_rows)
    actual = validation[TARGET].to_numpy()
    baseline = np.maximum(0, validation["lag_7"].to_numpy())
    metric_rows = [
        {
            "Model": "Same as last week",
            "RMSE": float(np.sqrt(mean_squared_error(actual, baseline))),
            "MAE": float(mean_absolute_error(actual, baseline)),
            "Training rows": len(training),
        }
    ]
    fitted: dict[str, Pipeline] = {}
    for model_name in MODEL_NAMES:
        estimator = _build_estimator(model_name)
        estimator.fit(train_sample[FEATURES], train_sample[TARGET])
        predictions = np.maximum(0, estimator.predict(validation[FEATURES]))
        metric_rows.append(
            {
                "Model": model_name,
                "RMSE": float(np.sqrt(mean_squared_error(actual, predictions))),
                "MAE": float(mean_absolute_error(actual, predictions)),
                "Training rows": len(train_sample),
            }
        )
        fitted[model_name] = estimator

    metrics = pd.DataFrame(metric_rows).sort_values("RMSE").reset_index(drop=True)
    best_model_name = (
        metrics.loc[metrics["Model"].isin(MODEL_NAMES)]
        .sort_values("RMSE")
        .iloc[0]["Model"]
    )
    importance = _importance_frame(fitted[best_model_name])
    return metrics, fitted, importance, cutoff


def fit_final_model(
    features: pd.DataFrame, model_name: str, max_train_rows: int | None = 100_000
) -> dict[str, Any]:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"model_name must be one of {MODEL_NAMES}.")
    train_sample = _sample_training_rows(features, max_train_rows)
    estimator = _build_estimator(model_name)
    estimator.fit(train_sample[FEATURES], train_sample[TARGET])
    return {
        "estimator": estimator,
        "model_name": model_name,
        "features": FEATURES,
        "trained_through": pd.Timestamp(features["date"].max()).date().isoformat(),
        "training_rows": len(train_sample),
    }


def predict_future(
    model: dict[str, Any],
    history: pd.DataFrame,
    start_date: date | str | pd.Timestamp,
    horizon: int = 7,
    stores: list[int] | None = None,
    items: list[int] | None = None,
) -> pd.DataFrame:
    """Recursively forecast future dates, using predictions for later lag features."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1.")
    data = history.copy()
    data["date"] = pd.to_datetime(data["date"])
    latest = data["date"].max()
    first_date = pd.Timestamp(start_date).normalize()
    if first_date <= latest:
        raise ValueError(f"start_date must be after the latest observed date ({latest.date()}).")

    available_stores = sorted(data["store"].unique().tolist()) if stores is None else stores
    available_items = sorted(data["item"].unique().tolist()) if items is None else items
    series_history = {
        (int(store), int(item)): group.sort_values("date")[TARGET].astype(float).tolist()
        for (store, item), group in data.groupby(["store", "item"], sort=False)
    }
    pairs = list(product(available_stores, available_items))
    missing_pairs = [pair for pair in pairs if pair not in series_history]
    if missing_pairs:
        raise ValueError(f"No historical sales are available for store/item pairs: {missing_pairs[:5]}")

    origin = data["date"].min()
    estimator = model["estimator"]
    output: list[dict[str, Any]] = []
    for offset in range(horizon):
        forecast_date = first_date + pd.Timedelta(days=offset)
        calendar = holidays.country_holidays("IN", years=[forecast_date.year])
        rows = []
        for store, item in pairs:
            values = series_history[(int(store), int(item))]
            if len(values) < 28:
                raise ValueError(f"At least 28 history rows are required for store {store}, item {item}.")
            rows.append(
                {
                    "store": int(store),
                    "item": int(item),
                    "day_of_week": forecast_date.day_of_week,
                    "day_of_year": forecast_date.day_of_year,
                    "month": forecast_date.month,
                    "week_of_year": int(forecast_date.isocalendar().week),
                    "day_of_month": forecast_date.day,
                    "is_weekend": int(forecast_date.day_of_week in (5, 6)),
                    "is_month_start": int(forecast_date.is_month_start),
                    "is_month_end": int(forecast_date.is_month_end),
                    "day_index": (forecast_date - origin).days,
                    "is_festival": int(forecast_date.date() in calendar),
                    "lag_1": values[-1],
                    "lag_7": values[-7],
                    "lag_14": values[-14],
                    "lag_28": values[-28],
                    "rolling_mean_7": float(np.mean(values[-7:])),
                    "rolling_mean_28": float(np.mean(values[-28:])),
                }
            )
        features = pd.DataFrame(rows, columns=FEATURES)
        predictions = np.maximum(0, estimator.predict(features))
        for row, prediction in zip(rows, predictions, strict=True):
            prediction = float(prediction)
            series_history[(row["store"], row["item"])].append(prediction)
            output.append(
                {
                    "date": forecast_date,
                    "store": row["store"],
                    "item": row["item"],
                    "forecast_sales": prediction,
                }
            )
    return pd.DataFrame(output)


def make_submission(test: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    keyed = test[["id", "date", "store", "item"]].merge(
        forecasts, on=["date", "store", "item"], how="left", validate="one_to_one"
    )
    if keyed["forecast_sales"].isna().any():
        raise ValueError("Forecasts do not cover every test row.")
    return pd.DataFrame(
        {
            "id": keyed["id"].astype(int),
            TARGET: np.rint(keyed["forecast_sales"]).astype(int).clip(lower=0),
        }
    ).sort_values("id").reset_index(drop=True)


def manager_recommendations(
    forecasts: pd.DataFrame,
    history: pd.DataFrame,
    inventory: pd.DataFrame,
    lead_time_days: int = 2,
    service_factor: float = 1.65,
) -> pd.DataFrame:
    if lead_time_days < 1:
        raise ValueError("lead_time_days must be at least 1.")
    demand = (
        forecasts.groupby("item", as_index=False)["forecast_sales"]
        .sum()
        .rename(columns={"forecast_sales": "expected_7_day_demand"})
    )
    variability = (
        history.groupby("item")[TARGET]
        .std()
        .fillna(0)
        .rename("daily_sales_std")
        .reset_index()
    )
    result = demand.merge(variability, on="item", validate="one_to_one").merge(
        inventory, on="item", validate="one_to_one"
    )
    result["safety_stock"] = (
        service_factor * result["daily_sales_std"] * np.sqrt(lead_time_days)
    ).apply(np.ceil)
    result["recommended_order"] = np.ceil(
        result["expected_7_day_demand"]
        + result["safety_stock"]
        - result["on_hand"]
        - result["incoming"]
    ).clip(lower=0).astype(int)
    return result.sort_values("item").reset_index(drop=True)


def create_manager_pdf(
    recommendations: pd.DataFrame, store: int, forecast_start: date | str | pd.Timestamp
) -> bytes:
    from io import BytesIO

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(letter),
        rightMargin=0.45 * inch,
        leftMargin=0.45 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
    )
    styles = getSampleStyleSheet()
    elements = [
        Paragraph("Store demand & reorder plan", styles["Title"]),
        Paragraph(
            f"Store {store}  |  Forecast starts {pd.Timestamp(forecast_start).date()}  |  "
            "Seven-day demand plus lead-time safety stock",
            styles["Normal"],
        ),
        Spacer(1, 0.2 * inch),
    ]
    columns = [
        "Item",
        "On hand",
        "Incoming",
        "Expected 7-day demand",
        "Safety stock",
        "Suggested order",
    ]
    rows = [columns]
    for row in recommendations.itertuples(index=False):
        rows.append(
            [
                f"Item {row.item}",
                f"{row.on_hand:.0f}",
                f"{row.incoming:.0f}",
                f"{row.expected_7_day_demand:.1f}",
                f"{row.safety_stock:.0f}",
                f"{row.recommended_order:.0f}",
            ]
        )
    table = Table(
        rows,
        colWidths=[width * inch for width in [1.0, 1.0, 1.0, 2.0, 1.2, 1.6]],
        repeatRows=1,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#153c35")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f5f2")]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cdd9d4")),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.extend(
        [
            table,
            Spacer(1, 0.2 * inch),
            Paragraph(
                "Planning estimate only. Confirm local festival dates, supplier lead times, "
                "and on-hand counts before ordering.",
                styles["Italic"],
            ),
        ]
    )
    document.build(elements)
    return buffer.getvalue()


def save_model(model: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    model = joblib.load(path)
    if not isinstance(model, dict) or "estimator" not in model:
        raise ValueError("The file is not a compatible retail forecasting model artifact.")
    return model
