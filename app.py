
import os
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from services.llm_service import (
    llm_available,
    generate_enrichment,
    generate_insights,
    answer_research_question,
)

load_dotenv()

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🤖",
    layout="wide",
)

# -----------------------------
# Helpers
# -----------------------------
def classify_growth(value):
    if pd.isna(value):
        return "Unknown"
    if value >= 30:
        return "High Growth"
    if value >= 15:
        return "Medium Growth"
    return "Low Growth"


def classify_size(value):
    if pd.isna(value):
        return "Unknown"
    if value < 250:
        return "Small"
    if value < 1000:
        return "Medium"
    return "Large"


def prepare_data(uploaded_file):
    if uploaded_file is None:
        df = pd.read_csv("data/ai_research_practice_dataset.csv")
    else:
        name = uploaded_file.name.lower()
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif name.endswith(".xlsx"):
            df = pd.read_excel(uploaded_file)
        else:
            raise ValueError("Please upload a CSV or XLSX file.")

    # Normalize column names
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace(" ", "_", regex=False)
    )

    # Basic cleaning
    df = df.drop_duplicates().dropna(how="all").reset_index(drop=True)

    # Derived enrichment
    current_year = datetime.now().year

    if "Founded_Year" in df.columns:
        founded = pd.to_numeric(df["Founded_Year"], errors="coerce")
        df["Company_Age"] = current_year - founded

    if {"Revenue_M_USD", "Employees"}.issubset(df.columns):
        revenue = pd.to_numeric(df["Revenue_M_USD"], errors="coerce")
        employees = pd.to_numeric(df["Employees"], errors="coerce")
        df["Revenue_Per_Employee_USD"] = (
            revenue * 1_000_000 / employees.replace(0, pd.NA)
        )

    if "Revenue_Growth_Pct" in df.columns:
        growth = pd.to_numeric(df["Revenue_Growth_Pct"], errors="coerce")
        df["Growth_Category"] = growth.apply(classify_growth)

    if "Employees" in df.columns:
        employees = pd.to_numeric(df["Employees"], errors="coerce")
        df["Company_Size"] = employees.apply(classify_size)

    return df


def dataset_context(df, max_rows=30):
    # Keep the LLM payload compact and readable.
    sample = df.head(max_rows).copy()
    return sample.to_csv(index=False)


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("🤖 AI Research Assistant")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel",
    type=["csv", "xlsx"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("AI Status")

if llm_available():
    st.sidebar.success("LLM connected")
    st.sidebar.caption("AI enrichment, insights and Q&A are enabled.")
else:
    st.sidebar.warning("LLM not configured")
    st.sidebar.caption(
        "Core analytics still work. Add OPENAI_API_KEY to .env "
        "to enable AI features."
    )

# -----------------------------
# Load data
# -----------------------------
try:
    df = prepare_data(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

st.title("🤖 AI Research Assistant")
st.write(
    "An end-to-end research application that profiles, enriches, "
    "analyzes, compares and explains structured data."
)

# -----------------------------
# Overview
# -----------------------------
st.header("📊 Dataset Overview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", len(df))
c2.metric("Columns", len(df.columns))
c3.metric("Missing Values", int(df.isna().sum().sum()))
c4.metric("Duplicate Rows", int(df.duplicated().sum()))

# -----------------------------
# Tabs
# -----------------------------
tab_data, tab_analysis, tab_compare, tab_ai, tab_chat = st.tabs(
    [
        "🔍 Data & Enrichment",
        "📈 Analysis",
        "⚖️ Compare",
        "💡 AI Research",
        "💬 Ask Questions",
    ]
)

with tab_data:
    st.subheader("Enriched Dataset")
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Column Information")
    info = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str),
            "Missing Values": df.isna().sum().values,
            "Unique Values": [df[c].nunique(dropna=True) for c in df.columns],
        }
    )
    st.dataframe(info, use_container_width=True, hide_index=True)

    st.subheader("AI Enrichment")
    st.caption(
        "The deterministic enrichment above is calculated with Python. "
        "The LLM adds semantic research fields such as summary, market "
        "position, opportunities and risks."
    )

    if st.button("✨ Enrich Selected Records with AI"):
        if not llm_available():
            st.error(
                "LLM is not configured. Copy .env.example to .env and add "
                "your approved API key first."
            )
        elif "Company" not in df.columns:
            st.error("This practice AI enrichment expects a Company column.")
        else:
            selected = df.head(10).copy()
            with st.spinner("AI is researching the records..."):
                enriched_rows = []
                for _, row in selected.iterrows():
                    result = generate_enrichment(row.to_dict())
                    enriched_rows.append(
                        {
                            "Company": row["Company"],
                            "AI_Summary": result.get("summary", ""),
                            "Business_Model": result.get("business_model", ""),
                            "Market_Position": result.get("market_position", ""),
                            "Growth_Potential": result.get("growth_potential", ""),
                            "Risk_Factors": result.get("risk_factors", ""),
                            "Research_Notes": result.get("research_notes", ""),
                        }
                    )

            st.session_state["ai_enrichment"] = pd.DataFrame(enriched_rows)

    if "ai_enrichment" in st.session_state:
        st.dataframe(
            st.session_state["ai_enrichment"],
            use_container_width=True,
            hide_index=True,
        )

with tab_analysis:
    st.subheader("Statistical Analysis")

    numeric = df.select_dtypes(include="number").columns.tolist()
    if numeric:
        st.dataframe(
            df[numeric].describe().round(2),
            use_container_width=True,
        )

    if {"Industry", "Revenue_M_USD"}.issubset(df.columns):
        industry_revenue = (
            df.groupby("Industry", as_index=False)["Revenue_M_USD"]
            .mean()
            .sort_values("Revenue_M_USD", ascending=False)
        )

        fig = px.bar(
            industry_revenue,
            x="Industry",
            y="Revenue_M_USD",
            title="Average Revenue by Industry",
            labels={"Revenue_M_USD": "Average Revenue (M USD)"},
        )
        st.plotly_chart(fig, use_container_width=True)

    if {"Company", "Revenue_Growth_Pct"}.issubset(df.columns):
        top_growth = (
            df.sort_values("Revenue_Growth_Pct", ascending=False)
            .head(10)
        )
        fig = px.bar(
            top_growth,
            x="Company",
            y="Revenue_Growth_Pct",
            title="Top 10 Companies by Revenue Growth",
            labels={"Revenue_Growth_Pct": "Growth (%)"},
        )
        st.plotly_chart(fig, use_container_width=True)

    if "Growth_Category" in df.columns:
        counts = (
            df["Growth_Category"]
            .value_counts()
            .rename_axis("Growth Category")
            .reset_index(name="Companies")
        )
        fig = px.pie(
            counts,
            names="Growth Category",
            values="Companies",
            title="Growth Category Distribution",
        )
        st.plotly_chart(fig, use_container_width=True)

with tab_compare:
    st.subheader("⚖️ Company Comparison")

    if "Company" not in df.columns:
        st.warning("Comparison requires a Company column.")
    else:
        companies = df["Company"].dropna().tolist()
        a_col, b_col = st.columns(2)

        with a_col:
            company_a = st.selectbox("Company A", companies, key="company_a")

        with b_col:
            company_b = st.selectbox(
                "Company B",
                companies,
                index=1 if len(companies) > 1 else 0,
                key="company_b",
            )

        if st.button("Compare Companies"):
            a = df[df["Company"] == company_a].iloc[0]
            b = df[df["Company"] == company_b].iloc[0]

            metrics = [
                ("Revenue (M USD)", "Revenue_M_USD"),
                ("Revenue Growth (%)", "Revenue_Growth_Pct"),
                ("Employees", "Employees"),
                ("Funding (M USD)", "Funding_M_USD"),
                ("Company Age", "Company_Age"),
                ("Revenue / Employee (USD)", "Revenue_Per_Employee_USD"),
                ("Growth Category", "Growth_Category"),
                ("Company Size", "Company_Size"),
            ]

            rows = []
            for label, column in metrics:
                if column in df.columns:
                    rows.append(
                        {
                            "Metric": label,
                            company_a: a[column],
                            company_b: b[column],
                        }
                    )

            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True,
            )

            if llm_available():
                if st.button("🤖 Explain This Comparison"):
                    comparison_payload = {
                        "company_a": a.to_dict(),
                        "company_b": b.to_dict(),
                    }
                    with st.spinner("Generating comparison..."):
                        explanation = answer_research_question(
                            "Compare these two companies. Explain strengths, "
                            "weaknesses, growth potential, risks and the key "
                            "difference using only the supplied data.",
                            comparison_payload,
                        )
                    st.markdown(explanation)

with tab_ai:
    st.subheader("💡 AI-Generated Research Insights")

    st.write(
        "The LLM is used for semantic interpretation, while Pandas handles "
        "calculations and filtering."
    )

    if st.button("Generate AI Insights"):
        if not llm_available():
            st.error(
                "LLM is not configured. Add OPENAI_API_KEY to .env."
            )
        else:
            with st.spinner("Analyzing the dataset with AI..."):
                insights = generate_insights(dataset_context(df))
            st.markdown(insights)

    st.subheader("Deterministic Insights")
    deterministic = []

    if "Revenue_Growth_Pct" in df.columns:
        row = df.loc[df["Revenue_Growth_Pct"].idxmax()]
        deterministic.append(
            f"🚀 Highest growth: **{row['Company']}** "
            f"({row['Revenue_Growth_Pct']:.1f}%)."
        )

    if "Revenue_M_USD" in df.columns:
        row = df.loc[df["Revenue_M_USD"].idxmax()]
        deterministic.append(
            f"💰 Highest revenue: **{row['Company']}** "
            f"(${row['Revenue_M_USD']:.1f}M)."
        )

    if "Revenue_Growth_Pct" in df.columns:
        deterministic.append(
            f"📈 Average revenue growth: "
            f"**{df['Revenue_Growth_Pct'].mean():.1f}%**."
        )

    for item in deterministic:
        st.markdown(item)

with tab_chat:
    st.subheader("💬 Ask the Research Assistant")
    st.caption(
        "Ask numerical questions, comparisons, or qualitative research "
        "questions about the loaded dataset."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input(
        "Example: Which companies have high growth and why?"
    )

    if prompt:
        st.session_state.messages.append(
            {"role": "user", "content": prompt}
        )

        with st.chat_message("user"):
            st.markdown(prompt)

        # Fast deterministic answers for common numerical questions.
        q = prompt.lower()
        answer = None

        if "highest growth" in q or "maximum growth" in q:
            row = df.loc[df["Revenue_Growth_Pct"].idxmax()]
            answer = (
                f"**{row['Company']}** has the highest revenue growth "
                f"at **{row['Revenue_Growth_Pct']:.1f}%**."
            )

        elif "highest revenue" in q or "maximum revenue" in q:
            row = df.loc[df["Revenue_M_USD"].idxmax()]
            answer = (
                f"**{row['Company']}** has the highest revenue at "
                f"**${row['Revenue_M_USD']:.1f}M**."
            )

        elif "most employees" in q or "largest company" in q:
            row = df.loc[df["Employees"].idxmax()]
            answer = (
                f"**{row['Company']}** has the most employees: "
                f"**{int(row['Employees'])}**."
            )

        elif "average growth" in q:
            answer = (
                f"The average revenue growth is "
                f"**{df['Revenue_Growth_Pct'].mean():.1f}%**."
            )

        elif "high growth" in q and "Company" in df.columns:
            companies = df.loc[
                df["Growth_Category"] == "High Growth", "Company"
            ].tolist()
            answer = (
                "High-growth companies are: "
                + ", ".join(companies)
                + "."
            )

        elif llm_available():
            with st.spinner("Researching your question..."):
                answer = answer_research_question(
                    prompt,
                    dataset_context(df),
                )

        else:
            answer = (
                "I can answer common numerical questions locally, but "
                "broader research questions require the LLM. Configure "
                "OPENAI_API_KEY in .env."
            )

        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

# -----------------------------
# Footer
# -----------------------------
st.divider()
st.caption(
    "Architecture: LOAD → PROFILE → CLEAN → ENRICH → ANALYZE → "
    "CLASSIFY → INSIGHT → ASK"
)
