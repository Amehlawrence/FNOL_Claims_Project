# app.py
import os
import streamlit as st
import pandas as pd

from overview import customer_overview
from visualizations import fnol_visualizations
from predictions import FNOL_prediction

from retrain_dashboard import retrain_dashboard  # <- import the page function

st.set_page_config(
    page_title="FNOL Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = "FNOL_DATASET/claims_policy_merged.csv"

@st.cache_data
def load_policy_claim_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Keep this SAFE cleanup: does not change meaning, removes hidden spaces/BOM
    df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()

    date_cols = [
        "Accident_Date",
        "FNOL_Date",
        "Settlement_Date",
        "Date_of_Birth",
        "Full_License_Issue_Date",
    ]
    for c in date_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    return df

def main():
    st.sidebar.title("FNOL Navigation")

    page = st.sidebar.radio(
        "Go to:",
        ["Customer Overview", "Visualizations", "Prediction", "Retrain Dashboard"],
    )

    if not os.path.exists(DATA_PATH):
        st.error(
            f"❌ Dataset not found at `{DATA_PATH}`.\n\n"
            "Fix DATA_PATH in app.py or save the merged CSV there."
        )
        st.stop()

    policy_claim = load_policy_claim_data(DATA_PATH)

    if page == "Customer Overview":
        customer_overview(policy_claim)

    elif page == "Visualizations":
        fnol_visualizations(policy_claim)

    elif page == "Prediction":
        FNOL_prediction(policy_claim)

    elif page == "Retrain Dashboard":
        retrain_dashboard()  # <- show the retrain UI page

if __name__ == "__main__":
    main()
