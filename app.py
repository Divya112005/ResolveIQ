
import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path

from src.ai.predict import predict_complaint
from src.database.db import initialize_database, save_complaints, get_complaints

from src.database.review_db import (
    save_analysis,
    get_all_reviews,
    update_review,
    get_review_statistics
)

from src.utils.data_validator import validate_complaints

from src.analytics.root_cause import (
    find_root_cause_themes,
    category_insights
)

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ResolveIQ | Complaint Intelligence",
    page_icon="🧠",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "complaints.csv"


# ==================================================
# 2. DATABASE & DATA LOADING
# ==================================================

@st.cache_data
def load_data():

    initialize_database()

    data = get_complaints()

    if data.empty and DATA_PATH.exists():

        csv_data = pd.read_csv(DATA_PATH)

        save_complaints(csv_data)

        data = get_complaints()

    return data


try:
    df = load_data()

except Exception as error:

    st.error(f"Unable to load database: {error}")

    df = pd.DataFrame()


# ==================================================
# 3. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}

h1, h2, h3 {
    color: #172554;
}

.stButton button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🧠 ResolveIQ")

st.sidebar.caption(
    "AI-Powered Complaint Intelligence"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analyze Complaint",
        "Review Queue",
        "Complaint Explorer",
        "Data Import",
        "Root Cause Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "ResolveIQ helps support teams understand "
    "customer complaints, identify patterns "
    "and improve customer experience."
)

st.sidebar.divider()

st.sidebar.caption(
    "Built with Python, Machine Learning, "
    "SQLite and Streamlit"
)


# ==================================================
# 5. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("📊 Complaint Intelligence Dashboard")

    st.write(
        "Monitor complaints, customer sentiment "
        "and support performance."
    )

    if df.empty:

        st.warning("No complaint records found.")

        st.stop()

    # KPI Metrics

    total_complaints = len(df)

    open_complaints = (
        df["status"] == "Open"
    ).sum()

    resolved_complaints = (
        df["status"] == "Resolved"
    ).sum()

    avg_satisfaction = (
        df["satisfaction_score"].mean()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Complaints",
        f"{total_complaints:,}"
    )

    col2.metric(
        "Open Complaints",
        f"{open_complaints:,}"
    )

    col3.metric(
        "Resolved Complaints",
        f"{resolved_complaints:,}"
    )

    col4.metric(
        "Avg. Satisfaction",
        f"{avg_satisfaction:.2f}/5"
    )

    st.divider()

    # Category and Sentiment Charts

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Complaints by Category")

        category_data = (
            df["category"]
            .value_counts()
            .reset_index()
        )

        category_data.columns = [
            "Category",
            "Count"
        ]

        fig = px.bar(
            category_data,
            x="Category",
            y="Count",
            color="Category",
            title="Category Distribution"
        )

        fig.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("Customer Sentiment")

        sentiment_data = (
            df["sentiment"]
            .value_counts()
            .reset_index()
        )

        sentiment_data.columns = [
            "Sentiment",
            "Count"
        ]

        fig = px.pie(
            sentiment_data,
            names="Sentiment",
            values="Count",
            hole=0.45,
            title="Sentiment Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # Status and Priority Charts

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Complaint Status")

        status_data = (
            df["status"]
            .value_counts()
            .reset_index()
        )

        status_data.columns = [
            "Status",
            "Count"
        ]

        fig = px.bar(
            status_data,
            x="Status",
            y="Count",
            color="Status",
            title="Status Distribution"
        )

        fig.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("Priority Distribution")

        priority_data = (
            df["priority"]
            .value_counts()
            .reset_index()
        )

        priority_data.columns = [
            "Priority",
            "Count"
        ]

        fig = px.pie(
            priority_data,
            names="Priority",
            values="Count",
            hole=0.45,
            title="Complaint Priority"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # Recent Complaints

    st.subheader("Recent Complaints")

    recent_df = df.copy()

    if "date" in recent_df.columns:

        recent_df = recent_df.sort_values(
            "date",
            ascending=False
        )

    st.dataframe(
        recent_df.head(10),
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# 6. AI COMPLAINT ANALYZER
# ==================================================

elif page == "Analyze Complaint":

    st.title("🔍 AI Complaint Analyzer")

    st.write(
        "Analyze customer complaints using "
        "machine learning and sentiment analysis."
    )

    complaint = st.text_area(
        "Customer Complaint",
        placeholder=(
            "Example: I was charged twice for my order "
            "and nobody is responding..."
        ),
        height=150
    )

    col1, col2 = st.columns(2)

    with col1:

        repeat_customer = st.checkbox(
            "Is this a repeat customer?"
        )

    with col2:

        satisfaction = st.selectbox(
            "Customer Satisfaction Score",
            [1, 2, 3, 4, 5],
            index=1
        )

    if st.button(
        "🤖 Analyze Complaint",
        type="primary"
    ):

        if not complaint.strip():

            st.warning(
                "Please enter a complaint first."
            )

        else:

            with st.spinner(
                "AI is analyzing the complaint..."
            ):

                result = predict_complaint(
                    complaint,
                    repeat_customer=repeat_customer,
                    satisfaction_score=satisfaction
                )

                st.session_state["analysis_result"] = result

                st.session_state["analysis_complaint"] = complaint

    # Display analysis after rerun

    if "analysis_result" in st.session_state:

        result = st.session_state["analysis_result"]

        analyzed_complaint = (
            st.session_state["analysis_complaint"]
        )

        st.divider()

        st.subheader("AI Analysis Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Category",
            result["category"]
        )

        col2.metric(
            "Sentiment",
            result["sentiment"]
        )

        col3.metric(
            "Priority",
            result["priority"]
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Model Confidence",
            f'{result["confidence"]:.2f}%'
        )

        col2.metric(
            "Customer Risk",
            result["customer_risk"]
        )

        col3.metric(
            "Risk Score",
            f'{result["risk_score"]}/100'
        )

        # Sentiment visualization

        st.subheader("Sentiment Analysis")

        sentiment_df = pd.DataFrame({
            "Sentiment": [
                "Positive",
                "Neutral",
                "Negative"
            ],
            "Score": [
                result["sentiment_scores"]["pos"],
                result["sentiment_scores"]["neu"],
                result["sentiment_scores"]["neg"]
            ]
        })

        fig = px.bar(
            sentiment_df,
            x="Sentiment",
            y="Score",
            color="Sentiment",
            range_y=[0, 1]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Resolution recommendation

        st.subheader("💡 Recommended Resolution")

        st.info(
            result["recommendation"]
        )

        # Human review submission

        st.subheader("🧑‍💼 Human Review")

        st.write(
            "Submit this AI analysis to the review queue "
            "for a human agent to verify."
        )

        if st.button(
            "📥 Save to Review Queue",
            key="save_review"
        ):

            review_id = save_analysis(
                analyzed_complaint,
                result
            )

            st.success(
                f"Saved successfully! Review ID: {review_id}"
            )

        st.caption(
            "AI recommendations should be reviewed "
            "before communicating with customers."
        )


# ==================================================
# 7. HUMAN REVIEW QUEUE
# ==================================================

elif page == "Review Queue":

    st.title("🧑‍💼 Human Review Queue")

    st.write(
        "Review, edit, approve or reject AI-generated resolutions."
    )

    stats = get_review_statistics()

    total_reviews = stats[0] or 0
    pending_reviews = stats[1] or 0
    approved_reviews = stats[2] or 0
    rejected_reviews = stats[3] or 0

    # Review metrics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Reviews",
        total_reviews
    )

    col2.metric(
        "Pending",
        pending_reviews
    )

    col3.metric(
        "Approved",
        approved_reviews
    )

    col4.metric(
        "Rejected",
        rejected_reviews
    )

    st.divider()

    reviews = get_all_reviews()

    if not reviews:

        st.info(
            "No complaints submitted for review yet. "
            "Analyze a complaint and save it to the queue."
        )

    else:

        for review in reviews:

            (
                review_id,
                created_at,
                complaint_text,
                category,
                sentiment,
                priority,
                customer_risk,
                risk_score,
                recommendation,
                agent_response,
                review_status
            ) = review

            with st.expander(
                f"Review #{review_id} | "
                f"{category} | "
                f"{priority} | "
                f"{review_status}"
            ):

                st.caption(
                    f"Created: {created_at}"
                )

                st.subheader("Customer Complaint")

                st.write(complaint_text)

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Category",
                    category
                )

                col2.metric(
                    "Sentiment",
                    sentiment
                )

                col3.metric(
                    "Customer Risk",
                    customer_risk
                )

                st.write(
                    f"Risk Score: **{risk_score}/100**"
                )

                st.subheader("Original AI Recommendation")

                st.info(recommendation)

                edited_response = st.text_area(
                    "Agent Response / Edited Resolution",
                    value=agent_response or recommendation,
                    key=f"response_{review_id}",
                    height=120
                )

                st.write(
                    f"Current Review Status: **{review_status}**"
                )

                col1, col2 = st.columns(2)

                with col1:

                    if st.button(
                        "✅ Approve Resolution",
                        key=f"approve_{review_id}"
                    ):

                        update_review(
                            review_id,
                            edited_response,
                            "Approved"
                        )

                        st.success(
                            "Resolution approved successfully."
                        )

                        st.rerun()

                with col2:

                    if st.button(
                        "❌ Reject Resolution",
                        key=f"reject_{review_id}"
                    ):

                        update_review(
                            review_id,
                            edited_response,
                            "Rejected"
                        )

                        st.warning(
                            "Resolution rejected."
                        )

                        st.rerun()


# ==================================================
# DATA IMPORT
# ==================================================

elif page == "Data Import":

    st.title("📤 Import Complaint Dataset")

    st.write(
        "Upload a CSV file containing customer complaints. "
        "ResolveIQ will validate and import the records."
    )

    uploaded_file = st.file_uploader(
        "Choose a complaint CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            st.subheader("Dataset Preview")

            st.write(f"Uploaded records: {len(uploaded_df)}")

            st.dataframe(
                uploaded_df.head(10),
                use_container_width=True,
                hide_index=True
            )

            if st.button(
                "Validate Dataset",
                type="primary"
            ):

                validated_df, messages = validate_complaints(
                    uploaded_df
                )

                if validated_df is None:

                    for message in messages:
                        st.error(message)

                else:

                    st.session_state["validated_upload"] = (
                        validated_df
                    )

                    st.session_state["upload_messages"] = messages

                    st.success(
                        f"{len(validated_df)} valid records found."
                    )

                    for message in messages:
                        st.warning(message)

        except Exception as error:

            st.error(f"Unable to read CSV: {error}")

    if "validated_upload" in st.session_state:

        validated_df = st.session_state["validated_upload"]

        st.subheader("Validated Dataset")

        st.dataframe(
            validated_df.head(10),
            use_container_width=True,
            hide_index=True
        )

        st.warning(
            "Importing this dataset replaces the existing "
            "complaints table. Download or back up your current "
            "data before continuing."
        )

        if st.button(
            "Import Dataset into ResolveIQ",
            type="primary"
        ):

            try:

                save_complaints(validated_df)

                load_data.clear()

                del st.session_state["validated_upload"]

                st.success(
                    "Dataset successfully imported into SQLite!"
                )

                st.rerun()

            except Exception as error:

                st.error(f"Import failed: {error}")


# ==================================================
# ROOT CAUSE ANALYSIS
# ==================================================

elif page == "Root Cause Analysis":

    st.title("🔎 Root Cause & Complaint Themes")

    st.write(
        "Discover recurring complaint themes and "
        "identify categories requiring attention."
    )

    if df.empty:

        st.warning("No complaint data available.")

        st.stop()

    st.subheader("Most Common Complaint Themes")

    themes = find_root_cause_themes(df)

    if themes.empty:

        st.info("Not enough complaint text to identify themes.")

    else:

        fig = px.bar(
            themes.sort_values("Importance"),
            x="Importance",
            y="Theme",
            orientation="h",
            title="Top Complaint Themes",
            color="Importance"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            themes,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Category Performance Insights")

    insights = category_insights(df)

    if not insights.empty:

        st.dataframe(
            insights,
            use_container_width=True,
            hide_index=True
        )

        fig = px.scatter(
            insights,
            x="Average_Resolution_Days",
            y="Average_Satisfaction",
            size="Total_Complaints",
            color="category",
            hover_name="category",
            title="Resolution Time vs Customer Satisfaction"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ==================================================
# 8. COMPLAINT EXPLORER
# ==================================================

elif page == "Complaint Explorer":

    st.title("📁 Complaint Explorer")

    st.write(
        "Search, filter and explore customer complaints."
    )

    if df.empty:

        st.warning(
            "No complaint records available."
        )

        st.stop()

    # Search

    search = st.text_input(
        "Search complaint text or customer ID"
    )

    # Category filter

    categories = st.multiselect(
        "Filter by Category",
        options=sorted(
            df["category"].dropna().unique()
        ),
        default=[]
    )

    # Status filter

    statuses = st.multiselect(
        "Filter by Status",
        options=sorted(
            df["status"].dropna().unique()
        ),
        default=[]
    )

    filtered_df = df.copy()

    # Search filtering

    if search:

        text_match = (
            filtered_df["complaint_text"]
            .astype(str)
            .str.contains(
                search,
                case=False,
                na=False
            )
        )

        customer_match = (
            filtered_df["customer_id"]
            .astype(str)
            .str.contains(
                search,
                case=False,
                na=False
            )
        )

        filtered_df = filtered_df[
            text_match | customer_match
        ]

    # Category filtering

    if categories:

        filtered_df = filtered_df[
            filtered_df["category"].isin(categories)
        ]

    # Status filtering

    if statuses:

        filtered_df = filtered_df[
            filtered_df["status"].isin(statuses)
        ]

    st.write(
        f"### {len(filtered_df)} complaints found"
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    # CSV export

    csv = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Filtered Complaints",
        data=csv,
        file_name="resolveiq_complaints.csv",
        mime="text/csv"
    )


# ==================================================
# 9. FOOTER
# ==================================================

st.sidebar.divider()

st.sidebar.caption(
    "ResolveIQ | AI Complaint Intelligence"
)

st.sidebar.caption(
    "Python • Scikit-learn • SQLite • Streamlit"
)
