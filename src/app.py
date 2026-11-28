from pathlib import Path
import os
import re
import time
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Cyberattack Analysis",
    layout="wide",
)

st.title("Cyberattack Analysis")
st.write(
    "Exploring how reported cyber incidents across U.S. industries "
    "changed from 2014 through 2024."
)

# Find the dataset relative to this project's folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "cyber_events_2026-10-30.csv"

GEMINI_REQUEST_TIMEOUT_SECONDS = 30
GEMINI_MAX_ATTEMPTS = 1


def _safe_error_message(error, api_key):
    message = getattr(error, "message", None) or "No safe message available."
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(r"https?://\S+", "[URL REDACTED]", message)
    message = re.sub(
        r"(?i)(api[-_]?key|authorization|x-goog-api-key)\s*[:=]\s*\S+",
        r"\1=[REDACTED]",
        message,
    )
    message = re.sub(r"(?i)\bAIza[0-9A-Za-z_-]{20,}\b", "[REDACTED]", message)
    return message[:300]


def _error_diagnostics(error, api_key):
    cause = getattr(error, "__cause__", None)
    underlying = cause or error
    details = [f"Underlying exception: {type(underlying).__name__}"]

    code = getattr(error, "code", None) or getattr(underlying, "code", None)
    status_code = getattr(error, "status_code", None) or getattr(
        underlying, "status_code", None
    )
    status = getattr(error, "status", None) or getattr(underlying, "status", None)
    if status_code is not None:
        details.append(f"HTTP status: {status_code}")
    if code is not None:
        details.append(f"API error code: {code}")
    if status is not None:
        details.append(f"API status: {status}")

    details.append(f"Message: {_safe_error_message(underlying, api_key)}")
    return "\n".join(details)


@st.cache_data
def load_data(path):
    return pd.read_csv(path, low_memory=False)


if not DATA_PATH.exists():
    st.error("Dataset not found. Place the original CSV in data/raw.")
    st.stop()

data = load_data(DATA_PATH)

st.subheader("Report date completeness by year")

report_date_present = data["reported_date"].notna() & data["reported_date"].astype(
    "string"
).str.strip().ne("")
completeness_data = pd.DataFrame(
    {
        "year": pd.to_numeric(data["year"], errors="coerce"),
        "report_date_present": report_date_present,
    }
)

completeness_table = (
    completeness_data.groupby("year", dropna=False)
    .agg(
        total_records=("report_date_present", "size"),
        records_with_report_date=("report_date_present", "sum"),
    )
    .reset_index()
)
completeness_table["records_missing_report_date"] = (
    completeness_table["total_records"]
    - completeness_table["records_with_report_date"]
)
completeness_table["percent_with_report_date"] = (
    completeness_table["records_with_report_date"]
    / completeness_table["total_records"]
    * 100
).round(1)
completeness_table = completeness_table.sort_values(
    "year", na_position="last"
).reset_index(drop=True)
completeness_table["year"] = completeness_table["year"].astype("Int64").astype(
    "string"
)
completeness_table["year"] = completeness_table["year"].fillna("Unknown year")
completeness_table = completeness_table.rename(
    columns={
        "year": "Year",
        "total_records": "Total records",
        "records_with_report_date": "Records with a report date",
        "records_missing_report_date": "Records missing a report date",
        "percent_with_report_date": "Percent with a report date",
    }
)

st.caption(
    "This table measures report date availability for records grouped by the "
    "dataset's year field."
)
st.dataframe(completeness_table, hide_index=True)

chart_data = completeness_table[["Year", "Total records"]].copy()
year_order = chart_data["Year"].tolist()

annual_totals = chart_data.set_index("Year")["Total records"]
records_2024 = int(annual_totals.loc["2024"])
records_2025 = int(annual_totals.loc["2025"])
percent_change = (records_2025 - records_2024) / records_2024 * 100

records_by_year_chart = (
    alt.Chart(chart_data)
    .mark_bar()
    .encode(
        x=alt.X(
            "Year:N",
            sort=year_order,
            title="Dataset year",
            axis=alt.Axis(labelAngle=-45, labelOverlap=False),
        ),
        y=alt.Y(
            "Total records:Q",
            title="Number of records",
            scale=alt.Scale(zero=True),
        ),
        tooltip=[
            alt.Tooltip("Year:N", title="Dataset year"),
            alt.Tooltip("Total records:Q", title="Records", format=",d"),
        ],
    )
    .properties(title="Cyber Event Records by Dataset Year")
)
st.altair_chart(records_by_year_chart, use_container_width=True)
st.caption(
    f"Dataset records increased from {records_2024:,} in 2024 to "
    f"{records_2025:,} in 2025, a {percent_change:.1f}% increase. "
    "Multiple records may belong to one campaign. The 2026 bar is partial "
    "because the dataset snapshot is dated October 30, 2026."
)

st.subheader("How Did Attack Types Change from 2024 to 2025?")

attack_type = data["event_type"].astype("string").str.strip()
attack_type = attack_type.replace("", pd.NA).fillna("Unknown / missing")
attack_data = pd.DataFrame(
    {
        "year": pd.to_numeric(data["year"], errors="coerce"),
        "attack_type": attack_type,
    }
)
attack_counts = (
    attack_data[attack_data["year"].isin([2024, 2025])]
    .groupby(["attack_type", "year"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=[2024, 2025], fill_value=0)
)
attack_comparison = pd.DataFrame(
    {
        "Attack type": attack_counts.index,
        "2024 count": attack_counts[2024].astype(int).to_numpy(),
        "2024 share (%)": (
            attack_counts[2024] / records_2024 * 100
        ).to_numpy(),
        "2025 count": attack_counts[2025].astype(int).to_numpy(),
        "2025 share (%)": (
            attack_counts[2025] / records_2025 * 100
        ).to_numpy(),
    }
)
attack_comparison["Change (percentage points)"] = (
    attack_comparison["2025 share (%)"] - attack_comparison["2024 share (%)"]
)
attack_comparison = attack_comparison.sort_values(
    "Change (percentage points)", ascending=False
).reset_index(drop=True)
attack_comparison[["2024 share (%)", "2025 share (%)", "Change (percentage points)"]] = (
    attack_comparison[
        ["2024 share (%)", "2025 share (%)", "Change (percentage points)"]
    ].round(1)
)

st.dataframe(attack_comparison, hide_index=True)

st.subheader("Original Dataset")

col1, col2 = st.columns(2)
col1.metric("Records", f"{data.shape[0]:,}")
col2.metric("Columns", data.shape[1])

st.caption(
    "These totals describe the full dataset. "
    "The U.S. and year filters have not been applied yet."
)

st.dataframe(data.head(20))

with st.expander("View column names"):
    st.write(data.columns.tolist())

st.info(
    "This dataset contains publicly reported incidents. "
    "Its counts do not represent every cyberattack."
)

# Load the API key from the project's .env file.
load_dotenv(PROJECT_ROOT / ".env")

st.subheader("AI Assistant")

st.write(
    "Test the Gemini connection with a short explanation "
    "of reporting bias."
)
question = st.text_area(
    "Ask Gemini about the cyber events data",
    placeholder="Paste your question and the relevant records here.",
    height=180,
)
if st.button("Test AI connection"):
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        st.error("API key not found. Check your .env file.")
    else:
        request_started = time.perf_counter()
        try:
            with st.spinner("Waiting for Gemini..."):
                llm = ChatGoogleGenerativeAI(
                    model="gemini-3.5-flash-lite",
                    temperature=0.2,
                    google_api_key=api_key,
                    request_timeout=GEMINI_REQUEST_TIMEOUT_SECONDS,
                    retries=GEMINI_MAX_ATTEMPTS,
                )

                response = llm.invoke(question.strip() or "Reply with OK.")

                content = response.content

                if isinstance(content, str):
                    text = content
                else:
                    text = "\n\n".join(
                        block["text"]
                        for block in content
                        if isinstance(block, dict)
                        and block.get("type") == "text"
                        and isinstance(block.get("text"), str)
                    )

                st.session_state["ai_test_response"] = text

        except Exception as error:
            elapsed_seconds = time.perf_counter() - request_started
            st.error(
                "Gemini request failed. Check your network connection and API "
                "configuration, then try again."
            )
            st.caption(
                f"Request stopped after {elapsed_seconds:.1f} seconds "
                f"({type(error).__name__})."
            )
            st.code(_error_diagnostics(error, api_key))
        else:
            elapsed_seconds = time.perf_counter() - request_started
            st.caption(f"Gemini response received in {elapsed_seconds:.1f} seconds.")

if "ai_test_response" in st.session_state:
    st.write(st.session_state["ai_test_response"])
