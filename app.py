from __future__ import annotations

from io import BytesIO

import pandas as pd
import plotly.express as px
import streamlit as st

from forecasting import (
    DATA_DIR,
    MODEL_NAMES,
    build_features,
    create_manager_pdf,
    evaluate_models,
    fit_final_model,
    load_data,
    manager_recommendations,
    predict_future,
    save_model,
)


st.set_page_config(
    page_title="Kirana | Demand intelligence",
    page_icon="K",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --ink:#16332d; --muted:#6d7f79; --green:#23745d; --mint:#eaf4ef; --cream:#f7f8f5; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background:var(--cream); }
    [data-testid="stAppViewContainer"] { color:#16332d; opacity:1 !important; }
    [data-testid="stMainBlockContainer"] { max-width:1180px; }
    [data-testid="stMainBlockContainer"] p,
    [data-testid="stMainBlockContainer"] li,
    [data-testid="stMainBlockContainer"] span,
    [data-testid="stMainBlockContainer"] label,
    [data-testid="stMainBlockContainer"] caption { color:#31473f !important; opacity:1 !important; }
    [data-testid="stHeader"] { background:rgba(247,248,245,.92); }
    [data-testid="stSidebar"] { background:#f0f4f0; border-right:1px solid #e1e9e3; }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] { color:#354c44 !important; opacity:1 !important; }
    h1, h2, h3,
    [data-testid="stMainBlockContainer"] h1,
    [data-testid="stMainBlockContainer"] h2,
    [data-testid="stMainBlockContainer"] h3 { color:#16332d !important; opacity:1 !important; font-family:'Manrope', sans-serif; letter-spacing:-.035em; }
    .eyebrow { color:var(--green); font-size:.75rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; }
    .hero { padding:1.55rem 1.7rem; border:1px solid #dfe9e2; border-radius:18px;
            background:linear-gradient(115deg,#edf6f0 0%,#f9faf7 70%); margin-bottom:1.2rem; }
    .hero h1 { margin:.25rem 0 .45rem; font-size:2.05rem; }
    .hero p { color:#52675f; margin:0; max-width:760px; }
    .card-label { color:var(--muted); font-size:.82rem; font-weight:600; }
    div[data-testid="stMetric"] { background:white; border:1px solid #e5ebe6; padding:1rem 1.1rem;
                                  border-radius:14px; box-shadow:0 2px 8px rgba(20,50,40,.025); }
    div[data-testid="stMetric"] label { color:#52675f !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:var(--ink) !important; font-family:'Manrope',sans-serif; }
    div[data-testid="stMetricDelta"] {
        background:#e4f2e9 !important;
        color:#175b46 !important;
        opacity:1 !important;
    }
    div[data-testid="stMetricDelta"] > div {
        background:#e4f2e9 !important;
        color:#175b46 !important;
        border-radius:999px;
    }
    div[data-testid="stMetricDelta"] * {
        color:#175b46 !important;
        fill:#175b46 !important;
        opacity:1 !important;
    }
    div[data-testid="stButton"] > button { border-radius:10px; font-weight:700; }
    div[data-testid="stButton"] > button[kind="primary"] {
        background:#23745d; border-color:#23745d; color:#fff;
    }
    .note { border-left:3px solid #79a892; background:#edf5ef; padding:.75rem 1rem;
            border-radius:0 9px 9px 0; color:#486258; font-size:.9rem; }
    .stDataFrame, [data-testid="stTable"] { border-radius:12px; overflow:hidden; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def workspace_data():
    return load_data(DATA_DIR)


@st.cache_data(show_spinner="Building leakage-safe calendar and lag features…")
def workspace_features():
    train, _, _ = workspace_data()
    return build_features(train)


@st.cache_data(show_spinner=False)
def cached_evaluation(holdout_days: int, max_train_rows: int):
    return evaluate_models(workspace_features(), holdout_days, max_train_rows)


@st.cache_resource(show_spinner=False)
def cached_final_model(model_name: str, max_train_rows: int):
    return fit_final_model(workspace_features(), model_name, max_train_rows)


def chart_layout(fig, height: int = 340):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=30, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#52675f"),
        xaxis=dict(
            showgrid=False,
            linecolor="#d5dfd9",
            tickfont=dict(color="#52675f"),
            title_font=dict(color="#52675f"),
        ),
        yaxis=dict(
            gridcolor="#e1e8e3",
            zeroline=False,
            tickfont=dict(color="#52675f"),
            title_font=dict(color="#52675f"),
        ),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(color="#40574f")),
    )
    return fig


def page_header(eyebrow: str, title: str, description: str):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1><p>{description}</p></div>",
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown("## KIRANA<span style='color:#23745d'>/</span>", unsafe_allow_html=True)
    st.caption("STORE DEMAND INTELLIGENCE")
    st.divider()
    page = st.radio(
        "Workspace",
        ["Overview", "Model lab", "Store planner", "Dataset"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Forecast horizon**")
    st.caption("Daily sales · 10 stores · 50 items")
    st.caption("History: Jan 2013 – Dec 2017")
    st.markdown(
        '<div class="note">Forecasts are planning estimates, not purchase orders. '
        "Review local events and inventory before acting.</div>",
        unsafe_allow_html=True,
    )

train, test, sample_submission = workspace_data()
stores = sorted(train["store"].unique().tolist())


if page == "Overview":
    page_header(
        "Retail analytics · 01",
        "Know your demand before it moves.",
        "Five years of daily store-item sales, translated into clear patterns your team can use.",
    )
    daily_total = train.groupby("date", as_index=False)["sales"].sum()
    weekly_total = daily_total.set_index("date")["sales"].resample("W-SUN").sum().reset_index()
    avg_daily = daily_total["sales"].mean()
    total_sales = train["sales"].sum()
    cols = st.columns(4)
    cols[0].metric("Daily records", f"{len(train):,}", "complete training history")
    cols[1].metric("Stores", f"{train['store'].nunique():,}", "neighbourhood locations")
    cols[2].metric("Items", f"{train['item'].nunique():,}", "tracked product lines")
    cols[3].metric("Avg. chain sales / day", f"{avg_daily:,.0f}", f"{total_sales:,.0f} units in history")

    left, right = st.columns([1.7, 1])
    with left:
        st.subheader("Weekly chain demand")
        fig = px.area(
            weekly_total,
            x="date",
            y="sales",
            color_discrete_sequence=["#39866b"],
            labels={"date": "Week", "sales": "Units sold"},
        )
        fig.update_traces(line=dict(width=2), fillcolor="rgba(57,134,107,.14)")
        st.plotly_chart(chart_layout(fig), width="stretch")
    with right:
        st.subheader("When customers shop")
        weekday = (
            train.assign(weekday=train["date"].dt.day_name())
            .groupby("weekday", as_index=False)["sales"]
            .mean()
        )
        weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        weekday["weekday"] = pd.Categorical(weekday["weekday"], weekday_order, ordered=True)
        weekday = weekday.sort_values("weekday")
        fig = px.bar(
            weekday,
            x="weekday",
            y="sales",
            color="sales",
            color_continuous_scale=["#cde3d5", "#23745d"],
            labels={"weekday": "", "sales": "Avg. units / item / day"},
        )
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(chart_layout(fig), width="stretch")

    st.subheader("Explore a store and item")
    store_col, item_col = st.columns(2)
    chosen_store = store_col.selectbox("Store", stores, key="overview_store")
    chosen_item = item_col.selectbox(
        "Item", sorted(train["item"].unique().tolist()), key="overview_item"
    )
    selected = train.loc[
        (train["store"] == chosen_store) & (train["item"] == chosen_item)
    ].copy()
    weekly = selected.groupby(
        pd.Grouper(key="date", freq="W-SUN"), as_index=False
    )["sales"].sum().rename(columns={"sales": "weekly_sales"})
    fig = px.line(
        weekly,
        x="date",
        y="weekly_sales",
        labels={"date": "Week ending", "weekly_sales": "Units sold"},
        color_discrete_sequence=["#23745d"],
    )
    fig.update_traces(line=dict(width=2))
    st.plotly_chart(chart_layout(fig, 310), width="stretch")

    st.subheader("Unusually high-demand days")
    q1, q3 = daily_total["sales"].quantile([0.25, 0.75])
    upper_fence = q3 + 1.5 * (q3 - q1)
    outliers = daily_total.loc[daily_total["sales"] > upper_fence].sort_values(
        "sales", ascending=False
    )
    if outliers.empty:
        st.info("No days exceeded the 1.5× IQR upper fence.")
    else:
        st.caption(
            f"{len(outliers):,} days exceed the chain-wide IQR threshold "
            f"({upper_fence:,.0f} units). These are statistical outliers, not confirmed events."
        )
        st.dataframe(
            outliers.head(8).rename(columns={"date": "Date", "sales": "Chain units"}),
            hide_index=True,
            width="stretch",
        )


elif page == "Model lab":
    page_header(
        "Forecasting · 02",
        "Test the signal, not the future.",
        "Compare three regressors with a chronological holdout. Lag features only look backward; the final 90 days stay out of training.",
    )
    feature_rows = max(0, len(train) - train["store"].nunique() * train["item"].nunique() * 28)
    st.markdown(
        f'<div class="note">Feature engineering keeps the complete history ({len(train):,} rows); '
        f"the comparison defaults to a 10,000-row sample for faster local and cloud runs. "
        f"About {feature_rows:,} rows remain after the 28-day lag warm-up.</div>",
        unsafe_allow_html=True,
    )
    controls = st.columns([1, 1, 1.2])
    holdout_days = controls[0].select_slider(
        "Time holdout (days)", options=[30, 60, 90, 120], value=90
    )
    max_train_rows = controls[1].select_slider(
        "Max training rows",
        options=[10_000, 25_000, 50_000, 100_000, 200_000, 300_000, 450_000],
        value=10_000,
    )
    run_comparison = controls[2].button(
        "Run model comparison", type="primary", width="stretch"
    )
    if run_comparison:
        st.session_state.pop("evaluation", None)
        st.session_state.pop("evaluation_key", None)
        try:
            with st.spinner(
                f"Data is ready. Scoring the baseline and training three models on up to "
                f"{max_train_rows:,} sampled rows…"
            ):
                result = cached_evaluation(holdout_days, max_train_rows)
                st.session_state["evaluation"] = result
                st.session_state["evaluation_key"] = (holdout_days, max_train_rows)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"Model comparison failed: {exc}")

    if "evaluation" not in st.session_state:
        st.info("Run the comparison to see holdout metrics, feature importance, and a final model export.")
    else:
        metrics, importance, cutoff = st.session_state["evaluation"]
        st.caption(
            f"Validation starts **{cutoff.date()}** and ends **{train['date'].max().date()}**. "
            "Same-week-last-week forecasts use the observed value from seven days earlier."
        )
        best_row = metrics.iloc[0]
        metric_cols = st.columns(3)
        metric_cols[0].metric("Best holdout model", best_row["Model"])
        baseline_row = metrics.loc[metrics["Model"] == "Same as last week"].iloc[0]
        best_gain = (
            (baseline_row["RMSE"] - best_row["RMSE"]) / baseline_row["RMSE"] * 100
            if baseline_row["RMSE"]
            else 0
        )
        metric_cols[1].metric("RMSE improvement vs baseline", f"{best_gain:+.1f}%")
        metric_cols[2].metric("Holdout window", f"{holdout_days} days")

        left, right = st.columns([1.1, 1])
        with left:
            st.subheader("Model scorecard")
            st.dataframe(
                metrics.style.format({"RMSE": "{:.2f}", "MAE": "{:.2f}"}),
                hide_index=True,
                width="stretch",
            )
            st.caption("Lower RMSE and MAE are better. The baseline uses lag_7.")
        with right:
            st.subheader("RMSE comparison")
            fig = px.bar(
                metrics.sort_values("RMSE"),
                x="RMSE",
                y="Model",
                orientation="h",
                color="Model",
                color_discrete_sequence=["#23745d", "#8db59f", "#e1b475", "#7891a4"],
                labels={"RMSE": "Root mean squared error", "Model": ""},
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(chart_layout(fig, 260), width="stretch")

        importance_model = (
            metrics.loc[metrics["Model"].isin(MODEL_NAMES)].sort_values("RMSE").iloc[0]["Model"]
        )
        st.subheader(f"Most useful signals · {importance_model}")
        if not importance.empty:
            importance_plot = importance.head(10).sort_values("importance")
            fig = px.bar(
                importance_plot,
                x="importance",
                y="feature",
                orientation="h",
                color_discrete_sequence=["#39866b"],
                labels={"importance": "Relative importance", "feature": ""},
            )
            st.plotly_chart(chart_layout(fig, 300), width="stretch")
        else:
            st.caption("Feature importance is available for the fitted regressors.")

        st.divider()
        st.subheader("Save a model for forecasting")
        save_col, info_col = st.columns([1, 1.7])
        selected_model = save_col.selectbox(
            "Model to save", list(MODEL_NAMES), key="save_model_choice"
        )
        if save_col.button("Fit final model & save artifact", type="primary"):
            try:
                with st.spinner(f"Fitting {selected_model} on the selected training sample…"):
                    model_pack = fit_final_model(
                        workspace_features(), selected_model, max_train_rows
                    )
                    save_model(model_pack, DATA_DIR.parent / "artifacts" / "final_model.joblib")
                    st.session_state["final_model"] = model_pack
                    st.session_state["final_model_key"] = (selected_model, max_train_rows)
                    st.session_state["model_bytes"] = None
                st.success(
                    f"Saved artifacts/final_model.joblib · "
                    f"{model_pack['training_rows']:,} rows through {model_pack['trained_through']}."
                )
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                st.error(f"Could not fit or save the model: {exc}")
        if "final_model" in st.session_state:
            if st.session_state.get("model_bytes") is None:
                model_buffer = BytesIO()
                import joblib

                joblib.dump(st.session_state["final_model"], model_buffer)
                st.session_state["model_bytes"] = model_buffer.getvalue()
            save_col.download_button(
                "Download joblib artifact",
                data=st.session_state["model_bytes"],
                file_name="kirana_forecaster.joblib",
                mime="application/octet-stream",
                width="stretch",
            )
            info_col.markdown(
                "The artifact can be loaded by `forecast.py`. Keep it beside the training CSVs; "
                "the artifact stores the fitted estimator while the script reads history from `Dataset/`."
            )


elif page == "Store planner":
    page_header(
        "Store operations · 03",
        "A practical plan for next week.",
        "Forecast the five highest-velocity items at one store, enter shelf and incoming stock, then print or export suggested reorder quantities.",
    )
    store_col, lead_col = st.columns([1, 1])
    selected_store = store_col.selectbox("Choose a store", stores, key="planner_store")
    lead_time = lead_col.slider("Supplier lead time (days)", 1, 14, 2)
    trailing_start = train["date"].max() - pd.Timedelta(days=364)
    top_items = (
        train.loc[(train["store"] == selected_store) & (train["date"] >= trailing_start)]
        .groupby("item")["sales"]
        .sum()
        .nlargest(5)
        .index.tolist()
    )
    st.caption("Key items are selected by each store's sales over the latest 365 training days.")
    forecast_store = st.session_state.get("planner_forecast_store")
    forecast_model_key = st.session_state.get("planner_forecast_model_key")
    target_model = st.selectbox(
        "Forecast model", list(MODEL_NAMES), index=2, key="planner_model_choice"
    )
    model_cap = st.select_slider(
        "Training rows", options=[100_000, 200_000, 300_000, 450_000], value=100_000,
        key="planner_training_rows",
    )
    expected_key = (selected_store, target_model, model_cap, tuple(top_items))
    if forecast_store != selected_store or forecast_model_key != expected_key:
        if st.button("Generate the next 7 days", type="primary"):
            try:
                with st.spinner("Fitting the selected model and generating recursive forecasts…"):
                    model_pack = cached_final_model(target_model, model_cap)
                    forecast = predict_future(
                        model_pack,
                        train,
                        train["date"].max() + pd.Timedelta(days=1),
                        horizon=7,
                        stores=[selected_store],
                        items=top_items,
                    )
                    st.session_state["planner_forecast"] = forecast
                    st.session_state["planner_forecast_store"] = selected_store
                    st.session_state["planner_forecast_model_key"] = expected_key
                st.success("Seven-day forecast is ready.")
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                st.error(f"Forecast generation failed: {exc}")
    if (
        st.session_state.get("planner_forecast_store") == selected_store
        and st.session_state.get("planner_forecast_model_key") == expected_key
    ):
        forecast = st.session_state["planner_forecast"]
        st.subheader("Daily forecast")
        chart = px.line(
            forecast,
            x="date",
            y="forecast_sales",
            color="item",
            markers=True,
            labels={"date": "Date", "forecast_sales": "Expected units", "item": "Item"},
            color_discrete_sequence=["#23745d", "#83a78e", "#d39a55", "#668697", "#bb7771"],
        )
        st.plotly_chart(chart_layout(chart, 300), width="stretch")

        st.subheader("Inventory & reorder sheet")
        inventory_default = pd.DataFrame(
            {"item": top_items, "on_hand": [0] * len(top_items), "incoming": [0] * len(top_items)}
        )
        inventory = st.data_editor(
            inventory_default,
            key=f"inventory_{selected_store}",
            hide_index=True,
            width="stretch",
            column_config={
                "item": st.column_config.NumberColumn("Item", disabled=True),
                "on_hand": st.column_config.NumberColumn("On hand", min_value=0, step=1),
                "incoming": st.column_config.NumberColumn("Incoming", min_value=0, step=1),
            },
        )
        store_history = train.loc[
            (train["store"] == selected_store) & train["item"].isin(top_items)
        ]
        recommendations = manager_recommendations(
            forecast, store_history, inventory, lead_time_days=lead_time
        )
        view = recommendations.rename(
            columns={
                "item": "Item",
                "on_hand": "On hand",
                "incoming": "Incoming",
                "expected_7_day_demand": "7-day demand",
                "daily_sales_std": "Daily variability",
                "safety_stock": "Safety stock",
                "recommended_order": "Suggested order",
            }
        )
        st.dataframe(
            view.style.format(
                {
                    "7-day demand": "{:.1f}",
                    "Daily variability": "{:.1f}",
                    "Safety stock": "{:.0f}",
                    "Suggested order": "{:.0f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        pdf = create_manager_pdf(
            recommendations,
            selected_store,
            train["date"].max() + pd.Timedelta(days=1),
        )
        download_cols = st.columns(2)
        download_cols[0].download_button(
            "Download printable one-page PDF",
            data=pdf,
            file_name=f"store_{selected_store}_reorder_plan.pdf",
            mime="application/pdf",
            width="stretch",
        )
        download_cols[1].download_button(
            "Download reorder CSV",
            data=recommendations.to_csv(index=False).encode("utf-8"),
            file_name=f"store_{selected_store}_reorder_plan.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption(
            "Suggested order = forecast demand for 7 days + 1.65σ lead-time safety stock "
            "− on-hand − incoming; recommendations never go below zero."
        )
    elif forecast_store is not None and forecast_store != selected_store:
        st.info("Generate a fresh forecast for the selected store and model.")


else:
    page_header(
        "Data quality · 04",
        "Know what went into the model.",
        "A quick audit of the supplied CSVs, expected coverage, and the boundaries of this dataset.",
    )
    sample_match = len(sample_submission) == len(test) and sample_submission["id"].sort_values().reset_index(
        drop=True
    ).equals(test["id"].sort_values().reset_index(drop=True))
    quality = pd.DataFrame(
        [
            {"Check": "Training rows", "Result": f"{len(train):,}"},
            {"Check": "Test rows", "Result": f"{len(test):,}"},
            {"Check": "Date coverage", "Result": f"{train['date'].min().date()} to {train['date'].max().date()}"},
            {"Check": "Test forecast period", "Result": f"{test['date'].min().date()} to {test['date'].max().date()}"},
            {"Check": "Store/item pairs", "Result": f"{train[['store', 'item']].drop_duplicates().shape[0]:,}"},
            {"Check": "Training missing values", "Result": f"{int(train.isna().sum().sum()):,}"},
            {"Check": "Duplicate train keys", "Result": f"{int(train.duplicated(['date', 'store', 'item']).sum()):,}"},
            {"Check": "Submission IDs align to test", "Result": "Yes" if sample_match else "No"},
            {"Check": "Placeholder submission values", "Result": "All 52" if sample_submission["sales"].nunique() == 1 else "Not constant"},
        ]
    )
    st.dataframe(quality, hide_index=True, width="stretch")
    st.markdown(
        """
        **Data caveats**
        - The files contain date, store, item, and sales only. They do not provide observed holidays,
          prices, promotions, weather, stock-outs, or inventory levels.
        - `is_festival` is a transparent India public-holiday calendar proxy; it is not a measured
          sales event label and does not include state- or store-specific closures.
        - Historical sales include one zero and have a mean of about 52.3 units per row. The supplied
          submission file's constant 52 is a starter placeholder, not a trained forecast.
        - Models are assessed on the latest chronological holdout; a random split would leak time
          structure and overstate performance.
        """
    )
    st.subheader("Sample submission structure")
    st.dataframe(sample_submission.head(8), hide_index=True, width="stretch")

