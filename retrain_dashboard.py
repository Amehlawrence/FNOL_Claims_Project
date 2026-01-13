# retrain_dashboard.py
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "fnol_model.pkl")
FEATURES_PATH = os.path.join(ARTIFACT_DIR, "feature_columns.pkl")

TARGET_COL = "Ultimate_Claim_Amount"

FEATURE_COLS = [
    "Claim_Type",
    "Estimated_Claim_Amount",
    "Traffic_Condition",
    "Weather_Condition",
    "Vehicle_Type",
    "Vehicle_Year",
    "Driver_age",
    "License_age",
]

def _train_and_save(df: pd.DataFrame):
    needed = FEATURE_COLS + [TARGET_COL]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    df = df[needed].dropna()

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    # Warn if target looks log-transformed
    if pd.to_numeric(y, errors="coerce").max() < 1000:
        st.warning("⚠️ Ultimate_Claim_Amount looks small (maybe log-transformed). Make sure it is real money.")

    y_log = np.log1p(y.astype(float))
    X_encoded = pd.get_dummies(X, drop_first=False)
    feature_columns = X_encoded.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y_log, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    preds_log = model.predict(X_test)
    preds_money = np.expm1(preds_log)
    y_test_money = np.expm1(y_test)

    mae = mean_absolute_error(y_test_money, preds_money)
    rmse = mean_squared_error(y_test_money, preds_money, squared=False)
    r2 = r2_score(y_test_money, preds_money)

    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(feature_columns, FEATURES_PATH)

    return {"mae": mae, "rmse": rmse, "r2": r2, "n_rows": len(df), "n_features": len(feature_columns)}

def retrain_dashboard():
    st.header("🔁 Retrain Model")

    st.write(
        "Upload a **clean dashboard dataset CSV** (not one-hot encoded). "
        "If it has the required columns, the model will retrain and overwrite **artifacts/**."
    )

    st.info("Required columns:\n" + "\n".join([f"- {c}" for c in FEATURE_COLS + [TARGET_COL]]))

    uploaded = st.file_uploader("Upload new dataset (CSV)", type=["csv"])
    if uploaded is None:
        st.stop()

    df = pd.read_csv(uploaded)
    df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()

    st.subheader("Preview")
    st.dataframe(df.head(10), use_container_width=True)

    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        st.error(f"❌ This dataset is missing required columns: {missing}")
        st.stop()

    st.success("✅ Dataset looks compatible.")

    if st.button("🚀 Retrain using this dataset", use_container_width=True):
        with st.spinner("Training..."):
            metrics = _train_and_save(df)
        st.success("✅ Retraining complete! Model saved to artifacts/")
        st.metric("Rows used", metrics["n_rows"])
        st.metric("RMSE", f"{metrics['rmse']:,.2f}")
        st.metric("MAE", f"{metrics['mae']:,.2f}")
        st.metric("R²", f"{metrics['r2']:.4f}")
        st.info("Go to Prediction page and test. If it still uses the old model, restart Streamlit.")
