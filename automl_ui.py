
import streamlit as st
import pandas as pd

from automl_engine import run_automl


def render_automl(default_data):

    st.header("Autonomous ML Studio")

    st.caption(
        "Upload, train, evaluate and compare ML models."
    )

    uploaded = st.file_uploader(
        "Upload Training Dataset",
        type=["csv", "xlsx"],
        key="automl_upload"
    )

    data = default_data.copy()

    if uploaded is not None:

        try:
            if uploaded.name.lower().endswith(".csv"):
                data = pd.read_csv(uploaded)
            else:
                data = pd.read_excel(uploaded)

        except Exception as error:
            st.error(str(error))
            return

    if data.shape[1] < 2:
        st.error("At least two columns are required.")
        return

    if len(data) > 20000:
        st.warning("Please use up to 20,000 rows.")
        return

    st.subheader("Dataset Preview")
    st.dataframe(data.head(20))

    target = st.selectbox(
        "Select Target Column",
        data.columns.tolist(),
        index=(
            data.columns.tolist().index("cnt")
            if "cnt" in data.columns else 0
        )
    )

    available = [
        col for col in data.columns
        if col != target
    ]

    excluded = ["instant", "dteday", "casual", "registered"] \
        if target == "cnt" else []

    features = st.multiselect(
        "Select Input Features",
        available,
        default=[
            col for col in available
            if col not in excluded
        ][:20]
    )

    task = st.radio(
        "Machine Learning Task",
        ["Regression", "Classification"]
    )

    ordered = st.checkbox(
        "Use time-ordered split (data must already be sorted)",
        value=uploaded is None
    )

    st.warning(
        "Exclude IDs and features that leak the target."
    )

    if st.button("Launch AutoML Training"):

        if not features or len(features) > 30:
            st.error("Select 1 to 30 features.")
            return

        try:

            with st.spinner("Nexus AI is training models..."):

                leaderboard, final = run_automl(
                    data,
                    target,
                    features,
                    task,
                    ordered
                )

            st.success("AutoML Training Completed!")

            st.subheader("Model Leaderboard")

            st.dataframe(leaderboard)

            st.subheader("Final Test Performance")

            st.dataframe(pd.DataFrame([final]))

            st.success(
                f"Best Model: {final['Model']}"
            )

            chart_column = (
                "F1 Score"
                if task == "Classification"
                else "MAE"
            )

            st.bar_chart(
                leaderboard.set_index("Model")[
                    chart_column
                ]
            )

        except Exception as error:

            st.error(str(error))
