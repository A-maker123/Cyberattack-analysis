from pathlib import Path
import os
import re
import time
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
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
