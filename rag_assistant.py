from pathlib import Path

import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_knowledge(base):

    base = Path(base)
    documents = []

    files = [
        "AI_Analysis_Report.md",
        "model_performance.csv",
        "model_leaderboard.csv",
        "data_drift_report.csv",
        "anomaly_results.csv",
        "agent_activity.csv"
    ]

    for name in files:

        path = base / name

        if not path.exists():
            continue

        if path.suffix == ".md":

            content = path.read_text(encoding="utf-8")

            documents.append({
                "source": name,
                "content": content
            })

        else:

            data = pd.read_csv(path)

            documents.append({
                "source": name,
                "content": (
                    f"File: {name}\n"
                    f"Records: {len(data)}\n"
                    f"Columns: {', '.join(data.columns)}\n"
                    f"{data.head(10).to_string(index=False)}"
                )
            })

    dataset = base / "dataset.csv"

    if dataset.exists():

        df = pd.read_csv(dataset)

        documents.append({
            "source": "dataset.csv",
            "content": (
                f"Dataset records: {len(df)}\n"
                f"Dataset features: {len(df.columns)}\n"
                f"Columns: {', '.join(df.columns)}\n"
                f"Missing values: {df.isna().sum().sum()}"
            )
        })

    return documents


def retrieve_context(question, documents):

    if not documents:
        return []

    texts = [
        doc["source"] + " " + doc["content"]
        for doc in documents
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    matrix = vectorizer.fit_transform(texts)

    query = vectorizer.transform([question])

    scores = cosine_similarity(
        query, matrix
    ).flatten()

    indices = scores.argsort()[::-1][:3]

    results = []

    for i in indices:

        if scores[i] > 0.05:

            results.append({
                "source": documents[i]["source"],
                "content": documents[i]["content"],
                "score": float(scores[i])
            })

    return results


def render_rag(base):

    st.header("Nexus AI Intelligence Assistant")

    st.caption(
        "Source-Grounded Data Science Assistant"
    )

    documents = load_knowledge(base)

    st.metric(
        "Connected Knowledge Sources",
        len(documents)
    )

    if not documents:
        st.warning("Knowledge sources not found.")
        return

    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = []

    if st.button("Clear Conversation"):
        st.session_state.rag_messages = []
        st.rerun()

    st.markdown("### Suggested Questions")

    st.markdown("""
    - How many records are in the dataset?
    - What is the model performance?
    - Show the model leaderboard.
    - Show anomaly detection results.
    - Show the data drift report.
    - Show agent activity.
    """)

    for message in st.session_state.rag_messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask Nexus AI about your project..."
    )

    if question:

        st.session_state.rag_messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching knowledge sources..."):

                results = retrieve_context(
                    question, documents
                )

                if results:

                    answer = "### Retrieved Insights\n\n"

                    for result in results:

                        answer += (
                            f"**Source: {result['source']}**\n\n"
                            f"```text\n"
                            f"{result['content']}\n"
                            f"```\n\n"
                        )

                else:

                    answer = (
                        "I could not find relevant information. "
                        "Please try a more specific question."
                    )

                st.markdown(answer)

        st.session_state.rag_messages.append({
            "role": "assistant",
            "content": answer
        })