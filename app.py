import streamlit as st
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Nexus AI",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #050916, #101b35);
    color: #e2e8f0;
}
[data-testid="stSidebar"] {
    background: #0b1224;
}
[data-testid="stMetric"] {
    background: #111c30;
    border: 1px solid #2563eb;
    border-radius: 15px;
    padding: 18px;
}
h1, h2, h3 {
    color: #38bdf8 !important;
}
.stButton > button {
    background: #2563eb;
    color: white;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🧠 NEXUS AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Mission Control",
        "Dataset Lab",
        "Model Intelligence",
        "Agent Monitoring",
        "AI Assistant",
        "AutoML Studio",
        "Reports"
    ]
)

st.sidebar.markdown("---")
st.sidebar.write("Developed by Abhay Chaudhary")
st.sidebar.write("MCA - Generative AI")

df = pd.read_csv(BASE / "dataset.csv")

performance = pd.read_csv(
    BASE / "model_performance.csv"
)

leaderboard = pd.read_csv(
    BASE / "model_leaderboard.csv"
)

drift = pd.read_csv(
    BASE / "data_drift_report.csv"
)

anomalies = pd.read_csv(
    BASE / "anomaly_results.csv"
)

activity = pd.read_csv(
    BASE / "agent_activity.csv"
)

st.title("NEXUS AI")
st.caption("Multi-Agent Data Science Platform")

if page == "Mission Control":

    st.header("Mission Control")

    a, b, c, d = st.columns(4)

    a.metric("Specialized Agents", 8)
    b.metric("Dataset Records", len(df))
    c.metric("Models Evaluated", len(leaderboard))
    d.metric(
        "Anomalies",
        int((anomalies["Anomaly"] == "Anomaly").sum())
    )

    st.subheader("Agent Activity")
    st.dataframe(activity)

    st.subheader("Historical Demand")

    if "cnt" in df.columns:
        st.line_chart(df["cnt"])


elif page == "Dataset Lab":

    st.header("Intelligent Dataset Lab")

    uploaded = st.file_uploader(
        "Upload CSV or Excel Dataset",
        type=["csv", "xlsx"]
    )

    data = df.copy()

    if uploaded is not None:

        try:
            if uploaded.name.lower().endswith(".csv"):
                data = pd.read_csv(uploaded)
            else:
                data = pd.read_excel(uploaded)

        except Exception as error:
            st.error(str(error))
            st.stop()

    st.subheader("Dataset Preview")
    st.dataframe(data.head(100))

    a, b, c = st.columns(3)

    a.metric("Rows", data.shape[0])
    b.metric("Columns", data.shape[1])
    c.metric("Missing Values", int(data.isna().sum().sum()))

    st.subheader("Data Quality Report")

    quality = pd.DataFrame({
        "Missing Values": data.isna().sum(),
        "Unique Values": data.nunique(),
        "Data Type": data.dtypes.astype(str)
    })

    st.dataframe(quality)

    numeric = data.select_dtypes(include=np.number)

    if not numeric.empty:

        st.subheader("Statistical Analysis")
        st.dataframe(numeric.describe())

        column = st.selectbox(
            "Select Feature",
            numeric.columns.tolist()
        )

        st.line_chart(numeric[column])

        st.subheader("Correlation Matrix")
        st.dataframe(numeric.corr())


elif page == "Model Intelligence":

    st.header("Model Intelligence")

    a, b, c = st.columns(3)

    a.metric(
        "Best Model",
        performance["Model"].iloc[0]
    )

    b.metric(
        "R2 Score",
        round(performance["R2 Score"].iloc[0], 4)
    )

    c.metric(
        "RMSE",
        round(performance["RMSE"].iloc[0], 2)
    )

    st.subheader("Model Leaderboard")
    st.dataframe(leaderboard)

    st.bar_chart(
        leaderboard.set_index("Model")[["MAE", "RMSE"]]
    )

    st.subheader("Actual vs Predicted")

    predictions = pd.read_csv(
        BASE / "predictions.csv"
    )

    st.line_chart(predictions)


elif page == "Agent Monitoring":

    st.header("Agent Monitoring")

    st.subheader("Data Drift Analysis")
    st.dataframe(drift)

    st.bar_chart(
        drift.set_index("Feature")["Drift Score"]
    )

    st.subheader("Anomaly Detection")

    st.bar_chart(
        anomalies["Anomaly"].value_counts()
    )

    st.dataframe(anomalies)

    st.subheader("Agent Execution Logs")
    st.dataframe(activity)


elif page == "AI Assistant":

    st.header("Nexus Intelligent Assistant")

    st.caption(
        "Answers based on saved project results."
    )

    knowledge = [
        f"Dataset contains {len(df)} records.",

        f"Best model is {performance['Model'].iloc[0]}.",

        f"Model R2 score is {performance['R2 Score'].iloc[0]:.4f}.",

        f"Model RMSE is {performance['RMSE'].iloc[0]:.4f}.",

        f"Detected anomalies: "
        f"{(anomalies['Anomaly'] == 'Anomaly').sum()}.",

        f"Features requiring drift review: "
        f"{(drift['Status'] == 'Review Required').sum()}.",

        "Nexus AI uses eight specialized agents."
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    vectors = vectorizer.fit_transform(knowledge)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input(
        "Ask Nexus AI about your project..."
    )

    if question:

        scores = cosine_similarity(
            vectorizer.transform([question]),
            vectors
        )[0]

        answer = (
            knowledge[scores.argmax()]
            if scores.max() >= 0.10
            else "This question is not covered by my knowledge base."
        )

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        st.rerun()


elif page == "AutoML Studio":

    from automl_ui import render_automl

    render_automl(df)


elif page == "Reports":

    st.header("Intelligent Reports")

    report = (
        BASE / "AI_Analysis_Report.md"
    ).read_text(encoding="utf-8")

    st.markdown(report)

    st.download_button(
        "Download Analysis Report",
        data=report,
        file_name="Nexus_AI_Report.md",
        mime="text/markdown"
    )

    st.download_button(
        "Download Model Performance",
        data=performance.to_csv(index=False),
        file_name="model_performance.csv",
        mime="text/csv"
    )

st.markdown("---")
st.caption(
    "Nexus AI | Multi-Agent Data Science | Abhay Chaudhary"
)
