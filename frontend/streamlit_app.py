import os

import httpx
import pandas as pd
import streamlit as st

# =========================================================
# CONFIGURATION
# =========================================================

API_BASE_URL = os.getenv("API_URL", "http://127.0.0.1:8766").rstrip("/")
TIMEOUT = 30.0
PAGE_SIZE_OPTIONS = [10, 20, 50, 100]
ANALYTICS_RECORD_LIMIT = 5000

st.set_page_config(
    page_title="ReviewSense AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# PROFESSIONAL UI
# =========================================================

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
    );

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #f5f7fb;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1 {
        color: #14213d;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    h2, h3 {
        color: #1e293b;
        font-weight: 700 !important;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2e8f0;
        padding: 20px;
        border-radius: 14px;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    }

    [data-testid="stMetricLabel"] {
        color: #64748b;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: #1d4ed8;
        font-weight: 800;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        border-radius: 9px;
        font-weight: 600;
        min-height: 42px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        border-bottom: 1px solid #e2e8f0;
    }

    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        padding: 12px 18px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stTextArea"] textarea {
        border-radius: 10px;
    }

    hr {
        border-color: #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# API HELPERS
# =========================================================


def api_request(method, endpoint, **kwargs):
    """Send an HTTP request to the FastAPI backend."""
    try:
        response = httpx.request(
            method,
            f"{API_BASE_URL}{endpoint}",
            timeout=TIMEOUT,
            **kwargs,
        )

        response.raise_for_status()

        if response.status_code == 204:
            return {}

        if not response.content:
            return {}

        return response.json()

    except httpx.HTTPStatusError as error:
        try:
            detail = error.response.json().get(
                "detail",
                "An API error occurred.",
            )
        except ValueError:
            detail = "An API error occurred."

        st.error(f"API Error ({error.response.status_code}): {detail}")

    except httpx.RequestError:
        st.error(
            "Cannot connect to FastAPI. Please check whether the backend is running."
        )

    return None


def fetch_all_predictions(
    start_date=None,
    end_date=None,
    record_limit=ANALYTICS_RECORD_LIMIT,
):
    """
    Fetch predictions page by page.

    The backend allows up to 100 records per request.
    Analytics is limited to the latest 5,000 matching records.
    """
    records = []
    offset = 0
    page_size = 100

    params = {"limit": page_size}

    if start_date is not None:
        params["start_date"] = start_date.isoformat()

    if end_date is not None:
        params["end_date"] = end_date.isoformat()

    while len(records) < record_limit:
        params["offset"] = offset

        batch = api_request(
            "GET",
            "/predictions",
            params=params,
        )

        if batch is None:
            return None

        if not isinstance(batch, list):
            st.error("Unexpected prediction history response.")
            return None

        if not batch:
            break

        records.extend(batch)
        offset += len(batch)

        if len(batch) < page_size:
            break

    return records[:record_limit]


def build_dataframe(records):
    """Convert API prediction records into a DataFrame."""
    if not records:
        return pd.DataFrame(
            columns=[
                "ID",
                "Review",
                "Sentiment",
                "Confidence",
                "Created At",
            ]
        )

    df = pd.DataFrame(records)

    required_columns = {
        "id",
        "review",
        "sentiment",
        "confidence",
        "created_at",
    }

    missing = required_columns.difference(df.columns)

    if missing:
        st.error(
            "Prediction API response is missing fields: " + ", ".join(sorted(missing))
        )
        return pd.DataFrame()

    df["created_at"] = pd.to_datetime(
        df["created_at"],
        errors="coerce",
        utc=True,
    )

    df["confidence"] = pd.to_numeric(
        df["confidence"],
        errors="coerce",
    )

    df["sentiment"] = df["sentiment"].astype(str).str.lower()

    df = df.dropna(subset=["created_at", "confidence"])

    return df


def get_statistics():
    """Retrieve aggregate statistics from the backend."""
    return api_request("GET", "/statistics")


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.title("🤖 ReviewSense AI")
    st.caption("Customer Review Intelligence")

    st.divider()
    st.subheader("System Status")

    try:
        health = httpx.get(
            f"{API_BASE_URL}/",
            timeout=5.0,
        )
        health.raise_for_status()
        st.success("Backend Connected")

    except httpx.RequestError:
        st.error("Backend Disconnected")

    except httpx.HTTPStatusError:
        st.error("Backend Health Check Failed")

    st.divider()

    st.caption("ML Model")
    st.write("TF-IDF + Logistic Regression")

    st.caption("Backend")
    st.write("FastAPI")

    st.caption("Database")
    st.write("PostgreSQL")

    st.caption("Experiment Tracking")
    st.write("MLflow")

    st.divider()

    if st.button(
        "Refresh Application",
        key="sidebar_refresh",
        width="stretch",
    ):
        st.rerun()

    st.caption("ReviewSense AI | MVP")


# =========================================================
# HEADER
# =========================================================

st.title("🤖 ReviewSense AI")

st.caption("AI-Powered Customer Review Sentiment Intelligence Platform")

st.divider()


# =========================================================
# NAVIGATION
# =========================================================

overview_tab, analyze_tab, history_tab, analytics_tab = st.tabs(
    [
        "🏠 Overview",
        "🔍 Analyze Review",
        "📋 Prediction History",
        "📊 Advanced Analytics",
    ]
)


# =========================================================
# TAB 1: OVERVIEW DASHBOARD
# =========================================================

with overview_tab:
    st.subheader("Business Overview")

    refresh_overview = st.button(
        "Refresh Overview",
        key="refresh_overview",
    )

    if refresh_overview:
        st.rerun()

    stats = get_statistics()

    if stats is not None:
        total = stats["total_predictions"]
        positive = stats["positive_predictions"]
        negative = stats["negative_predictions"]
        average_confidence = stats["average_confidence"]

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Total Predictions",
                f"{total:,}",
            )

        with col2:
            st.metric(
                "Positive Reviews",
                f"{positive:,}",
                f"{stats['positive_percentage']:.2f}%",
            )

        with col3:
            st.metric(
                "Negative Reviews",
                f"{negative:,}",
                f"{stats['negative_percentage']:.2f}%",
            )

        with col4:
            st.metric(
                "Average Confidence",
                f"{average_confidence * 100:.2f}%",
            )

        st.divider()

        st.subheader("Overall Sentiment Distribution")

        if total > 0:
            distribution = pd.DataFrame(
                {
                    "Sentiment": ["Positive", "Negative"],
                    "Predictions": [positive, negative],
                }
            )

            col1, col2 = st.columns(2)

            with col1:
                st.bar_chart(
                    distribution,
                    x="Sentiment",
                    y="Predictions",
                    width="stretch",
                )

            with col2:
                st.write("Sentiment Summary")

                st.write(f"**Positive:** {positive:,} reviews")
                st.write(f"**Negative:** {negative:,} reviews")
                st.write(f"**Total:** {total:,} predictions")

                st.progress(
                    max(
                        0.0,
                        min(
                            1.0,
                            stats["positive_percentage"] / 100,
                        ),
                    )
                )

        else:
            st.info(
                "No predictions are available yet. "
                "Analyze your first review to populate the dashboard."
            )


# =========================================================
# TAB 2: ANALYZE REVIEW
# =========================================================

with analyze_tab:
    st.subheader("Analyze Customer Review")

    st.write("Enter a review to predict whether its sentiment is positive or negative.")

    with st.form("sentiment_analysis_form"):
        review_text = st.text_area(
            "Customer Review",
            placeholder=(
                "Example: The product quality is excellent and delivery was very fast."
            ),
            height=180,
            key="analysis_review_text",
        )

        submitted = st.form_submit_button(
            "Analyze Sentiment",
            type="primary",
            width="stretch",
        )

    if submitted:
        if not review_text.strip():
            st.warning("Please enter a review.")

        else:
            with st.spinner("Analyzing review..."):
                result = api_request(
                    "POST",
                    "/predict",
                    json={"review": review_text.strip()},
                )

            if result:
                st.session_state["latest_prediction"] = result

    if "latest_prediction" in st.session_state:
        result = st.session_state["latest_prediction"]

        st.divider()
        st.subheader("Prediction Result")

        sentiment = result["sentiment"].lower()
        confidence = float(result["confidence"])

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Predicted Sentiment",
                sentiment.upper(),
            )

        with col2:
            st.metric(
                "Confidence Score",
                f"{confidence * 100:.2f}%",
            )

        with col3:
            st.metric(
                "Prediction ID",
                result["id"],
            )

        st.progress(max(0.0, min(1.0, confidence)))

        if sentiment == "positive":
            st.success("Positive sentiment detected.")

        elif sentiment == "negative":
            st.error("Negative sentiment detected.")

        else:
            st.warning(f"Unexpected sentiment value: {sentiment}")

        with st.expander("View Submitted Review"):
            st.write(result["review"])

        st.caption(
            "Confidence is the model's predicted class probability. "
            "It is not a guarantee that the prediction is correct."
        )


# =========================================================
# TAB 3: PREDICTION HISTORY
# =========================================================

with history_tab:
    st.subheader("Prediction History")

    st.write("View, filter, export, and manage saved predictions.")

    date_col1, date_col2 = st.columns(2)

    with date_col1:
        history_start_date = st.date_input(
            "Start Date",
            value=None,
            key="history_start_date",
        )

    with date_col2:
        history_end_date = st.date_input(
            "End Date",
            value=None,
            key="history_end_date",
        )

    if (
        history_start_date is not None
        and history_end_date is not None
        and history_start_date > history_end_date
    ):
        st.error("Start Date cannot be later than End Date.")

    else:
        with st.form("history_filter_form"):
            history_col1, history_col2 = st.columns(2)

            with history_col1:
                history_limit = st.selectbox(
                    "Records per Page",
                    options=PAGE_SIZE_OPTIONS,
                    index=1,
                    key="history_records_per_page",
                )

            with history_col2:
                history_offset = st.number_input(
                    "Offset",
                    min_value=0,
                    value=0,
                    step=10,
                    key="history_offset",
                )

            apply_history_filters = st.form_submit_button(
                "Apply Filters",
                type="primary",
            )

        if apply_history_filters or "history_loaded" not in st.session_state:
            st.session_state["history_loaded"] = True

            history_params = {
                "limit": history_limit,
                "offset": int(history_offset),
            }

            if history_start_date is not None:
                history_params["start_date"] = history_start_date.isoformat()

            if history_end_date is not None:
                history_params["end_date"] = history_end_date.isoformat()

            predictions = api_request(
                "GET",
                "/predictions",
                params=history_params,
            )

            if predictions is not None:
                st.session_state["history_records"] = predictions

        predictions = st.session_state.get(
            "history_records",
            [],
        )

        if predictions:
            st.write(f"Showing {len(predictions)} prediction records.")

            history_df = pd.DataFrame(
                [
                    {
                        "ID": item["id"],
                        "Review": item["review"],
                        "Sentiment": item["sentiment"].upper(),
                        "Confidence": round(
                            item["confidence"] * 100,
                            2,
                        ),
                        "Created At": item["created_at"],
                    }
                    for item in predictions
                ]
            )

            st.dataframe(
                history_df,
                width="stretch",
                hide_index=True,
            )

            csv_data = history_df.to_csv(
                index=False,
            ).encode("utf-8-sig")

            st.download_button(
                label="Download CSV Report",
                data=csv_data,
                file_name="reviewsense_prediction_history.csv",
                mime="text/csv",
                key="history_csv_download",
            )

            st.divider()
            st.subheader("Delete a Prediction")

            prediction_ids = [item["id"] for item in predictions]

            selected_id = st.selectbox(
                "Select Prediction ID",
                options=prediction_ids,
                key="history_selected_prediction_id",
            )

            confirm_delete = st.checkbox(
                f"Confirm deletion of prediction #{selected_id}",
                key="history_confirm_delete",
            )

            if st.button(
                "Delete Selected Prediction",
                type="primary",
                disabled=not confirm_delete,
                key="history_delete_button",
            ):
                delete_result = api_request(
                    "DELETE",
                    f"/predictions/{selected_id}",
                )

                if delete_result is not None:
                    st.success(
                        delete_result.get(
                            "message",
                            "Prediction deleted successfully.",
                        )
                    )

                    st.session_state.pop(
                        "history_records",
                        None,
                    )

                    st.session_state.pop(
                        "history_confirm_delete",
                        None,
                    )

                    st.rerun()

        else:
            st.info("No prediction records found for the selected filters.")

        if st.button(
            "Refresh Prediction History",
            key="refresh_prediction_history",
        ):
            st.session_state.pop(
                "history_records",
                None,
            )
            st.rerun()


# =========================================================
# TAB 4: ADVANCED ANALYTICS
# =========================================================

with analytics_tab:
    st.subheader("Advanced Analytics Dashboard")

    st.write("Explore sentiment patterns, confidence scores, and prediction trends.")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:
        analytics_start_date = st.date_input(
            "Analytics Start Date",
            value=None,
            key="analytics_start_date",
        )

    with filter_col2:
        analytics_end_date = st.date_input(
            "Analytics End Date",
            value=None,
            key="analytics_end_date",
        )

    if (
        analytics_start_date is not None
        and analytics_end_date is not None
        and analytics_start_date > analytics_end_date
    ):
        st.error("Analytics Start Date cannot be later than End Date.")

    else:
        if st.button(
            "Generate Analytics",
            type="primary",
            key="generate_analytics",
        ):
            with st.spinner(
                "Collecting prediction records and generating analytics..."
            ):
                analytics_records = fetch_all_predictions(
                    start_date=analytics_start_date,
                    end_date=analytics_end_date,
                )

            if analytics_records is not None:
                st.session_state["analytics_records"] = analytics_records

                st.session_state["analytics_filter"] = (
                    analytics_start_date,
                    analytics_end_date,
                )

        if "analytics_records" in st.session_state:
            records = st.session_state["analytics_records"]

            df = build_dataframe(records)

            if not df.empty:
                st.caption(
                    f"Analytics generated from {len(df):,} records. "
                    f"The dashboard retrieves up to "
                    f"{ANALYTICS_RECORD_LIMIT:,} matching records."
                )

                # -------------------------------------------------
                # ANALYTICS METRICS
                # -------------------------------------------------

                total_records = len(df)

                positive_count = int((df["sentiment"] == "positive").sum())

                negative_count = int((df["sentiment"] == "negative").sum())

                average_confidence = float(df["confidence"].mean())

                positive_percentage = (positive_count / total_records) * 100

                negative_percentage = (negative_count / total_records) * 100

                metric_col1, metric_col2 = st.columns(2)
                metric_col3, metric_col4 = st.columns(2)

                with metric_col1:
                    st.metric(
                        "Analyzed Records",
                        f"{total_records:,}",
                    )

                with metric_col2:
                    st.metric(
                        "Positive Reviews",
                        f"{positive_percentage:.2f}%",
                    )

                with metric_col3:
                    st.metric(
                        "Negative Reviews",
                        f"{negative_percentage:.2f}%",
                    )

                with metric_col4:
                    st.metric(
                        "Average Confidence",
                        f"{average_confidence * 100:.2f}%",
                    )

                st.divider()

                # -------------------------------------------------
                # CHART 1: SENTIMENT DISTRIBUTION
                # -------------------------------------------------

                st.subheader("1. Sentiment Distribution")

                sentiment_counts = (
                    df["sentiment"]
                    .value_counts()
                    .reindex(
                        ["positive", "negative"],
                        fill_value=0,
                    )
                )

                sentiment_chart = pd.DataFrame(
                    {
                        "Sentiment": [
                            "Positive",
                            "Negative",
                        ],
                        "Count": [
                            int(sentiment_counts["positive"]),
                            int(sentiment_counts["negative"]),
                        ],
                    }
                )

                chart_col1, chart_col2 = st.columns(2)

                with chart_col1:
                    st.bar_chart(
                        sentiment_chart,
                        x="Sentiment",
                        y="Count",
                        width="stretch",
                    )

                with chart_col2:
                    st.write("Sentiment Breakdown")

                    st.write(f"Positive: {positive_count:,}")
                    st.write(f"Negative: {negative_count:,}")

                    st.write(f"Positive Share: {positive_percentage:.2f}%")
                    st.write(f"Negative Share: {negative_percentage:.2f}%")

                st.divider()

                # -------------------------------------------------
                # CHART 2: DAILY PREDICTION TREND
                # -------------------------------------------------

                st.subheader("2. Daily Prediction Trends")

                trend_df = df.copy()

                trend_df["Date"] = trend_df["created_at"].dt.date

                daily_trends = (
                    trend_df.groupby(["Date", "sentiment"]).size().unstack(fill_value=0)
                )

                for sentiment_name in [
                    "positive",
                    "negative",
                ]:
                    if sentiment_name not in daily_trends.columns:
                        daily_trends[sentiment_name] = 0

                daily_trends = daily_trends[["positive", "negative"]].sort_index()

                if not daily_trends.empty:
                    st.line_chart(
                        daily_trends,
                        width="stretch",
                    )
                else:
                    st.info("Not enough date information to create a trend chart.")

                st.divider()

                # -------------------------------------------------
                # CHART 3: CONFIDENCE DISTRIBUTION
                # -------------------------------------------------

                st.subheader("3. Model Confidence Distribution")

                confidence_df = df.copy()

                confidence_df["Confidence (%)"] = confidence_df["confidence"] * 100

                confidence_df["Confidence Range"] = pd.cut(
                    confidence_df["Confidence (%)"],
                    bins=[
                        0,
                        50,
                        60,
                        70,
                        80,
                        90,
                        100.0001,
                    ],
                    labels=[
                        "0–50%",
                        "50–60%",
                        "60–70%",
                        "70–80%",
                        "80–90%",
                        "90–100%",
                    ],
                    include_lowest=True,
                )

                confidence_distribution = (
                    confidence_df["Confidence Range"]
                    .value_counts(sort=False)
                    .rename_axis("Confidence Range")
                    .reset_index(name="Predictions")
                )

                st.bar_chart(
                    confidence_distribution,
                    x="Confidence Range",
                    y="Predictions",
                    width="stretch",
                )

                st.divider()

                # -------------------------------------------------
                # CHART 4: CONFIDENCE BY SENTIMENT
                # -------------------------------------------------

                st.subheader("4. Average Confidence by Sentiment")

                confidence_by_sentiment = (
                    df.groupby("sentiment")["confidence"]
                    .mean()
                    .reindex(["positive", "negative"])
                    .dropna()
                    .mul(100)
                    .rename("Average Confidence (%)")
                    .reset_index()
                )

                if not confidence_by_sentiment.empty:
                    confidence_by_sentiment["sentiment"] = confidence_by_sentiment[
                        "sentiment"
                    ].str.capitalize()

                    st.bar_chart(
                        confidence_by_sentiment,
                        x="sentiment",
                        y="Average Confidence (%)",
                        width="stretch",
                    )

                st.divider()

                # -------------------------------------------------
                # CHART 5: RECENT PREDICTIONS
                # -------------------------------------------------

                st.subheader("5. Recent Predictions")

                recent_df = (
                    df.sort_values(
                        "created_at",
                        ascending=False,
                    )
                    .head(10)
                    .copy()
                )

                recent_df["Sentiment"] = recent_df["sentiment"].str.upper()

                recent_df["Confidence (%)"] = (recent_df["confidence"] * 100).round(2)

                recent_df["Created At"] = recent_df["created_at"].dt.strftime(
                    "%Y-%m-%d %H:%M:%S UTC"
                )

                recent_display = recent_df[
                    [
                        "id",
                        "review",
                        "Sentiment",
                        "Confidence (%)",
                        "Created At",
                    ]
                ].rename(
                    columns={
                        "id": "ID",
                        "review": "Review",
                    }
                )

                st.dataframe(
                    recent_display,
                    width="stretch",
                    hide_index=True,
                )

                # -------------------------------------------------
                # ANALYTICS CSV EXPORT
                # -------------------------------------------------

                analytics_csv = df.to_csv(
                    index=False,
                ).encode("utf-8-sig")

                st.download_button(
                    "Download Analytics Dataset",
                    data=analytics_csv,
                    file_name="reviewsense_analytics.csv",
                    mime="text/csv",
                    key="analytics_csv_download",
                )

            else:
                st.info("No valid prediction records are available for analytics.")

        else:
            st.info(
                "Choose an optional date range and click "
                "'Generate Analytics' to build the dashboard."
            )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption("ReviewSense AI | AI-Powered Sentiment Intelligence Platform")

st.caption(
    "Model: TF-IDF + Logistic Regression | API: FastAPI | Database: PostgreSQL | MLflow"
)
