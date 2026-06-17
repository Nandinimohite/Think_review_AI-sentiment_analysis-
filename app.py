import os
import io

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sentiment import classify_review
from crew_setup import run_review_analysis
from report_generator import create_pdf

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Product Review Intelligence",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 AI Product Review Intelligence")
st.caption("Upload a CSV of customer reviews to get sentiment analysis and AI-powered business insights.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    sample_size = st.slider(
        "Max reviews sent to AI (to control cost)",
        min_value=50,
        max_value=1000,
        value=200,
        step=50,
    )
    st.info(
        "Sentiment chart uses **all** reviews. "
        "Only the sampled subset is sent to the AI agents."
    )

# ── File upload ───────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("C:\\Users\\nandi\\crewai-tutorial\\cleaned_reviews (1).csv", type=["csv"])

if uploaded_file:
    try:

        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.warning("The uploaded file is empty.")
            st.stop()

        review_column = st.selectbox("Select the review text column", df.columns)


        df = df.dropna(subset=[review_column]).copy()
        df[review_column] = df[review_column].astype(str).str.strip()
        df = df[df[review_column] != ""]


        with st.spinner("Running sentiment analysis on all reviews…"):
            df["sentiment"] = df[review_column].apply(classify_review)


        st.subheader("📋 Dataset Preview")
        st.dataframe(df[[review_column, "sentiment"]].head(10), use_container_width=True)


        positive = (df["sentiment"] == "Positive").sum()
        negative = (df["sentiment"] == "Negative").sum()
        neutral  = (df["sentiment"] == "Neutral").sum()
        total    = len(df)

        st.subheader("📊 Sentiment Overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Reviews",    total)
        c2.metric("✅ Positive",      positive, f"{positive/total*100:.1f}%")
        c3.metric("❌ Negative",      negative, f"{negative/total*100:.1f}%")
        c4.metric("➖ Neutral",       neutral,  f"{neutral/total*100:.1f}%")


        st.subheader("📈 Sentiment Distribution")

        col_pie, col_bar = st.columns(2)

        with col_pie:
            fig_pie = px.pie(
                df,
                names="sentiment",
                title="Sentiment Share",
                color="sentiment",
                color_discrete_map={
                    "Positive": "#22c55e",
                    "Negative": "#ef4444",
                    "Neutral":  "#f59e0b",
                },
                hole=0.35,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_bar:
            counts = df["sentiment"].value_counts().reset_index()
            counts.columns = ["Sentiment", "Count"]
            fig_bar = px.bar(
                counts,
                x="Sentiment",
                y="Count",
                title="Review Counts by Sentiment",
                color="Sentiment",
                color_discrete_map={
                    "Positive": "#22c55e",
                    "Negative": "#ef4444",
                    "Neutral":  "#f59e0b",
                },
                text="Count",
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

        # ── Optional: sentiment over time ─────────────────────────────────────
        date_cols = [
            c for c in df.columns
            if any(kw in c.lower() for kw in ["date", "time", "created", "at"])
        ]
        if date_cols:
            date_col = st.selectbox("Optional: pick a date column for trend chart", ["(none)"] + date_cols)
            if date_col != "(none)":
                df["_date"] = pd.to_datetime(df[date_col], errors="coerce")
                trend = (
                    df.dropna(subset=["_date"])
                    .groupby([pd.Grouper(key="_date", freq="M"), "sentiment"])
                    .size()
                    .reset_index(name="count")
                )
                fig_trend = px.line(
                    trend,
                    x="_date",
                    y="count",
                    color="sentiment",
                    title="Sentiment Trend Over Time",
                    color_discrete_map={
                        "Positive": "#22c55e",
                        "Negative": "#ef4444",
                        "Neutral":  "#f59e0b",
                    },
                )
                st.plotly_chart(fig_trend, use_container_width=True)


        st.subheader("🤖 AI Business Insights")
        st.write(
            f"Click the button below to run the CrewAI agents on a sample of "
            f"up to **{sample_size}** reviews."
        )

        if st.button("🚀 Generate AI Insights", type="primary"):

            # Sample reviews to control cost / token usage
            sample_df = df.sample(min(sample_size, len(df)), random_state=42)
            reviews_text = "\n".join(sample_df[review_column].tolist())

            with st.spinner("Agents are analysing reviews — this may take a minute…"):
                try:
                    result = run_review_analysis(reviews_text)
                except Exception as agent_err:
                    st.error(f"CrewAI error: {agent_err}")
                    st.stop()

            st.markdown("### 📝 Insights Report")
            st.write(result)


            os.makedirs("data/reports", exist_ok=True)  # FIX: ensure dir exists


            pdf_path = create_pdf(result, "data/reports/review_report.pdf")


            csv_path = "data/reports/review_report.csv"
            df.to_csv(csv_path, index=False)


            txt_path = "data/reports/ai_insights.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(result)

            st.success("✅ Reports generated successfully!")


            dl1, dl2, dl3 = st.columns(3)

            with dl1:
                with open(pdf_path, "rb") as pdf_file:
                    st.download_button(
                        "⬇️ Download PDF Report",
                        data=pdf_file,
                        file_name="review_report.pdf",
                        mime="application/pdf",
                    )

            with dl2:
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download CSV with Sentiments",
                    data=csv_bytes,
                    file_name="review_report.csv",
                    mime="text/csv",
                )

            with dl3:
                st.download_button(
                    "⬇️ Download AI Insights (TXT)",
                    data=result.encode("utf-8"),
                    file_name="ai_insights.txt",
                    mime="text/plain",
                )

    except Exception as e:
        st.error(f"❌ Error: {e}")
        st.exception(e)   # shows full traceback in dev mode


# cd C:\Users\nandi\PycharmProjects\sentiment_analysis
# streamlit run app.py
