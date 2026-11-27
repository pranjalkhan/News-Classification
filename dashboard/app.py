"""
dashboard/app.py
Multi-page Streamlit dashboard for the News Classification System.

Run:
    streamlit run dashboard/app.py
"""

import os
import sys
import json
from pathlib import Path
from io import StringIO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="📰 News Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("📰 News Classifier")
st.sidebar.markdown("**Intelligent News Categorization**")
st.sidebar.markdown("---")

PAGES = [
    "🏠 Home",
    "🔍 Classify Article",
    "📂 Batch Classification",
    "📊 Model Performance",
    "📈 Model Comparison",
    "🕐 Prediction History",
]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")

# Session state for history
if "history" not in st.session_state:
    st.session_state.history = []

CATEGORY_COLORS = {
    "World": "#4C72B0",
    "Sports": "#DD8452",
    "Business": "#55A868",
    "Sci/Tech": "#C44E52",
}
CATEGORY_ICONS = {"World": "🌍", "Sports": "⚽", "Business": "💼", "Sci/Tech": "🔬"}


def api_predict(text: str) -> dict | None:
    try:
        r = requests.post(f"{API_URL}/predict", json={"text": text}, timeout=30)
        if r.ok:
            return r.json()
        st.error(f"API error {r.status_code}: {r.text}")
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot connect to the API. Make sure it's running: `uvicorn api.main:app --reload`")
    return None


def show_prediction(result: dict, article_preview: str = ""):
    cat = result["predicted_category"]
    conf = result["confidence"]
    icon = CATEGORY_ICONS.get(cat, "📰")
    color = CATEGORY_COLORS.get(cat, "#888")

    col1, col2, col3 = st.columns([2, 2, 3])
    with col1:
        st.markdown(
            f"<div style='background:{color};padding:20px;border-radius:12px;text-align:center;"
            f"color:white;font-size:1.3em;font-weight:bold'>{icon} {cat}</div>",
            unsafe_allow_html=True,
        )
    with col2:
        st.metric("Confidence", f"{conf:.1%}")
    with col3:
        words = result.get("top_words", [])
        if words:
            st.caption("**Key words influencing prediction:**")
            st.write(" · ".join(f"`{w}`" for w in words[:8]))

    # Probability bar chart
    probs = result.get("probabilities", {})
    if probs:
        prob_df = pd.DataFrame(probs.items(), columns=["Category", "Probability"])
        fig = px.bar(
            prob_df, x="Category", y="Probability",
            color="Category",
            color_discrete_map=CATEGORY_COLORS,
            title="Category Probability Distribution",
            text_auto=".1%",
        )
        fig.update_layout(showlegend=False, height=300, margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Home
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("📰 Intelligent News Classification System")
    st.markdown(
        """
        This dashboard uses **classical NLP + Machine Learning** to automatically 
        classify news articles into one of four categories.
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    for col, (cat, icon) in zip(
        [col1, col2, col3, col4],
        CATEGORY_ICONS.items(),
    ):
        col.markdown(
            f"<div style='background:{CATEGORY_COLORS[cat]};padding:15px;border-radius:10px;"
            f"text-align:center;color:white;font-weight:bold'>{icon}<br>{cat}</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("How it works")
    cols = st.columns(4)
    steps = [
        ("1️⃣ Input", "Paste or upload news article text"),
        ("2️⃣ Clean", "Text is normalized and cleaned"),
        ("3️⃣ TF-IDF", "Converted to numerical features"),
        ("4️⃣ Predict", "ML model predicts the category"),
    ]
    for col, (title, desc) in zip(cols, steps):
        col.info(f"**{title}**\n\n{desc}")

    st.markdown("---")
    st.subheader("API Status")
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        if r.ok:
            info = r.json()
            st.success(f"✅ API is running — Model loaded: {info.get('model_loaded', False)}")
        else:
            st.warning("⚠️ API responded with an error.")
    except Exception:
        st.error("❌ API is offline. Start it with: `uvicorn api.main:app --reload`")

    st.subheader("Dataset")
    st.markdown("""
    | Category | Label | Training Examples |
    |----------|-------|-------------------|
    | World    | 0     | 30,000            |
    | Sports   | 1     | 30,000            |
    | Business | 2     | 30,000            |
    | Sci/Tech | 3     | 30,000            |
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Classify Article
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Classify Article":
    st.title("🔍 Classify a News Article")

    example_articles = {
        "Sports example": "The national football team secured a dramatic victory in extra time, winning the championship after a penalty shootout.",
        "Tech example": "A leading technology firm unveiled a new artificial intelligence chip that processes data ten times faster than its predecessor.",
        "Business example": "The company reported record quarterly earnings driven by strong demand across all product lines and global markets.",
        "World example": "World leaders gathered at the United Nations summit to discuss climate policy and international trade agreements.",
    }

    col1, col2 = st.columns([3, 1])
    with col2:
        example = st.selectbox("Load example", ["— custom —"] + list(example_articles.keys()))

    with col1:
        default_text = example_articles.get(example, "") if example != "— custom —" else ""
        article = st.text_area(
            "News article text",
            value=default_text,
            height=200,
            placeholder="Paste your news article here …",
        )

    if st.button("🚀 Classify News", type="primary"):
        if len(article.strip()) < 10:
            st.warning("Please enter a longer article (at least 10 characters).")
        else:
            with st.spinner("Classifying …"):
                result = api_predict(article)
            if result:
                st.success("Classification complete!")
                show_prediction(result, article[:80])
                st.session_state.history.append({
                    "text": article[:120] + "…",
                    "category": result["predicted_category"],
                    "confidence": result["confidence"],
                })


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Batch Classification
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📂 Batch Classification":
    st.title("📂 Batch News Classification")
    st.markdown("Upload a CSV file with a **`text`** column to classify multiple articles at once.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        if "text" not in df.columns:
            st.error("CSV must have a column named `text`.")
        else:
            st.info(f"Loaded {len(df)} articles.")
            st.dataframe(df.head())

            if st.button("🚀 Classify All", type="primary"):
                results = []
                progress = st.progress(0)
                for i, text in enumerate(df["text"]):
                    r = api_predict(str(text))
                    if r:
                        results.append({
                            "text": str(text)[:100],
                            "predicted_category": r["predicted_category"],
                            "confidence": r["confidence"],
                            **{f"prob_{k}": v for k, v in r.get("probabilities", {}).items()},
                        })
                    else:
                        results.append({"text": str(text)[:100], "predicted_category": "error"})
                    progress.progress((i + 1) / len(df))

                result_df = pd.DataFrame(results)
                st.success(f"✅ Classified {len(results)} articles.")
                st.dataframe(result_df)

                # Category distribution pie
                fig = px.pie(
                    result_df, names="predicted_category",
                    color="predicted_category",
                    color_discrete_map=CATEGORY_COLORS,
                    title="Predicted Category Distribution",
                )
                st.plotly_chart(fig, use_container_width=True)

                # Download
                csv_buf = result_df.to_csv(index=False)
                st.download_button(
                    "⬇️ Download results CSV",
                    data=csv_buf,
                    file_name="classified_news.csv",
                    mime="text/csv",
                )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Model Performance
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Performance":
    st.title("📊 Model Performance")

    report_path = ROOT / "reports" / "model_comparison.csv"
    if report_path.exists():
        df = pd.read_csv(report_path)
        st.subheader("Model Comparison (Validation Set)")
        st.dataframe(df.style.highlight_max(subset=["Accuracy", "Macro_F1"], color="#c6efce"))

        fig = px.bar(
            df.melt(id_vars="Model", var_name="Metric", value_name="Score"),
            x="Model", y="Score", color="Metric", barmode="group",
            title="Accuracy vs Macro-F1 by Model",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No comparison report found. Run training first: `python src/models/train.py`")

    # Confusion matrix images
    for cm_file in sorted((ROOT / "reports").glob("confusion_matrix_*.png")):
        st.image(str(cm_file), caption=cm_file.stem.replace("_", " ").title(), use_column_width=True)

    # Top words image
    tw_path = ROOT / "reports" / "top_words_per_class.png"
    if tw_path.exists():
        st.subheader("Top Discriminative Words per Category")
        st.image(str(tw_path), use_column_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Model Comparison
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Comparison":
    st.title("📈 Model Comparison")
    st.markdown("""
    | Model | Representation | Strengths |
    |---|---|---|
    | **Naive Bayes** | TF-IDF | Fast, probabilistic baseline |
    | **Logistic Regression** | TF-IDF | Strong sparse-feature performance, probabilities |
    | **Linear SVM** | TF-IDF | High-dimensional text, strong benchmark |
    | **DistilBERT** *(advanced)* | Contextual embeddings | Understands context, state-of-the-art |
    """)

    report_path = ROOT / "reports" / "model_comparison.csv"
    if report_path.exists():
        df = pd.read_csv(report_path)
        fig = go.Figure()
        for _, row in df.iterrows():
            fig.add_trace(go.Scatterpolar(
                r=[row["Accuracy"], row["Macro_F1"], row["Accuracy"]],
                theta=["Accuracy", "Macro-F1", "Accuracy"],
                name=row["Model"],
                fill="toself",
            ))
        fig.update_layout(title="Model Radar Chart", height=450)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Train models first to see comparison charts.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — Prediction History
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🕐 Prediction History":
    st.title("🕐 Prediction History")
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df)
        fig = px.histogram(
            history_df, x="category",
            color="category",
            color_discrete_map=CATEGORY_COLORS,
            title="Category Distribution in This Session",
        )
        st.plotly_chart(fig, use_container_width=True)

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.experimental_rerun()
    else:
        st.info("No predictions yet. Go to **Classify Article** to start.")
