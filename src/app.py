from pathlib import Path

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