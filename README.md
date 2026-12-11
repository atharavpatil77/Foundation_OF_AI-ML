# Kirana Demand Intelligence

A manager-friendly daily sales forecasting application built around the provided Store Item Demand dataset. It combines exploratory trends, leakage-aware model evaluation, recursive forecasts, and an exportable reorder sheet.

## What is included

- **Overview:** chain and store/item weekly trends, weekday patterns, and unusually high-demand days.
- **Model lab:** same-week-last-week baseline vs Linear Regression, Random Forest, and XGBoost on a chronological holdout with RMSE and MAE; feature importance; joblib model export.
- **Store planner:** recursive next-seven-day forecasts for a store's five highest-velocity items, inventory inputs, safety-stock-adjusted order suggestions, printable PDF, and CSV export.
- **Dataset:** coverage and quality checks, plus source-data caveats.
- **Forecast CLI:** load a saved joblib estimator and print next week's daily demand.

## Data assumptions

The app expects the supplied files at:

```text
Dataset/
  train.csv
  test.csv
  sample_submission.csv
```

The training file has 913,000 rows (2013-01-01 through 2017-12-31) and 500 store/item series. The test file covers 2018-01-01 through 2018-03-31. The sample submission's constant `sales=52` values are a placeholder and are not used as labels.

The source contains no holiday/event, price, promotion, inventory, stock-out, or weather columns. The model's `is_festival` feature uses the `holidays` package's India public-holiday calendar as a proxy; it is not evidence that these events affected this source dataset. Configure the calendar for the stores' actual region before using the forecasts operationally.

Lag and rolling features are shifted by one day within each store/item series. The validation window is the most recent configured number of days (90 by default); training never includes validation rows. Evaluation is rolling one-day-ahead: each validation day's lags use only sales observed before that day. Future multi-day forecasts are recursive, so a forecast is used as the next day's lag instead of reading future test sales.

For responsive local/cloud runs, model comparisons default to a 10,000-row training sample. The store planner defaults to 100,000 rows. The full training data is used for feature history, validation, and forecasting; both training-row caps can be changed in the app.

## Run locally

Python 3.11 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally <http://localhost:8501>). The model comparison and manager forecast train on demand; the overview is available without training a model.

On macOS, install the OpenMP runtime required by XGBoost if the library cannot load:

```bash
brew install libomp
```

## Save and run a forecast

1. Open **Model lab**, select a holdout length and training-row cap, then run the comparison.
2. Select a final model and click **Fit final model & save artifact**. The app writes `artifacts/final_model.joblib` and offers a download.
3. Use the same dataset files with the CLI:

```bash
python forecast.py --model artifacts/final_model.joblib
python forecast.py --model artifacts/final_model.joblib --store 1
```

The script forecasts seven days after the final date in `train.csv`. Keep the joblib artifact and the matching dataset version together.

## Deploy on Streamlit Community Cloud

1. Push this project to GitHub, including `app.py`, `forecasting.py`, `requirements.txt`, `packages.txt`, `.streamlit/config.toml`, and the three files under `Dataset/`.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and select **Create app**.
3. Choose this repository, the `main` branch, and `app.py` as the main file path.
4. In **Advanced settings**, choose Python 3.12, then deploy. Community Cloud installs Python dependencies from `requirements.txt` and Linux packages from `packages.txt`. Linux deployments use CPU-only XGBoost to avoid installing unused GPU libraries.
5. Once the app is running, open its provided URL. Future pushes to `main` trigger a redeploy.

The overview and dataset audit are available without fitting a model. Model comparison and store forecasts train models when requested. Model artifacts written by a hosted app live on its temporary filesystem; download an artifact if it must be retained, and do not rely on local writes surviving a redeploy or restart.

## Deploy with Docker

Build and run from the project root:

```bash
docker build -t kirana-demand-intelligence .
docker run --rm -p 8501:8501 kirana-demand-intelligence
```

Open <http://localhost:8501>. The `Dataset/` folder is included in the image. For larger deployments, mount the data directory as a read-only volume and use a persistent volume only if model artifacts must remain on the container host.

## Validate

```bash
python -m unittest discover -s tests -v
```
