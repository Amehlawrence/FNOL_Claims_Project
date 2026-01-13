import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from huggingface_hub import hf_hub_download

# ---------------------------
# Local model paths
# ---------------------------
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_columns.pkl")

FEATURES = [
    "Claim_Type",
    "Estimated_Claim_Amount",
    "Traffic_Condition",
    "Weather_Condition",
    "Vehicle_Type",
    "Vehicle_Year",
    "Driver_age",
    "License_age"
]
TARGET = "Ultimate_Claim_Amount"


#def load_model():
#    """Load model + feature columns from local files."""
#    if not os.path.exists(MODEL_PATH):
#        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
#    if not os.path.exists(FEATURES_PATH):
#        raise FileNotFoundError(f"Feature columns not found: {FEATURES_PATH}")

#    model = joblib.load(MODEL_PATH)
#    feature_columns = joblib.load(FEATURES_PATH)
#    return model, feature_columns


REPO_ID = "Ameh55/Insurance_claim_cost"
MODEL_FILENAME = "best_model.pkl"
FEATURES_FILENAME = "feature_columns.pkl"

def load_model():
    # Download model and feature columns from Hugging Face
    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILENAME
    )

    features_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FEATURES_FILENAME
    )
    
    # LOAD artifacts
    model = joblib.load(model_path)
    feature_columns = joblib.load(features_path)

    return model, feature_columns


def save_model(model, feature_columns, versioned=False):
    """Save model + feature columns locally."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    if versioned:
        version = 1
        while os.path.exists(os.path.join(MODEL_DIR, f"best_model_v{version}.pkl")):
            version += 1
        joblib.dump(model, os.path.join(MODEL_DIR, f"best_model_v{version}.pkl"))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(feature_columns, FEATURES_PATH)
    return MODEL_PATH, FEATURES_PATH


def winsorize(df, column):
    df = df.copy()
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[column] = df[column].clip(lower, upper)
    return df


def retrain_model(new_data: pd.DataFrame):
    df = new_data.copy()

    # Ensure datetime if present
    date_cols = ["Accident_Date", "Date_of_Birth", "Full_License_Issue_Date", "FNOL_Date", "Settlement_Date"]
    for c in date_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    # Derived features if date columns exist
    if all(c in df.columns for c in ["Accident_Date", "Date_of_Birth"]):
        df["Driver_age"] = (df["Accident_Date"] - df["Date_of_Birth"]).dt.days // 365
    if all(c in df.columns for c in ["Accident_Date", "Full_License_Issue_Date"]):
        df["License_age"] = (df["Accident_Date"] - df["Full_License_Issue_Date"]).dt.days // 365

    # Validate required columns
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for retraining: {missing}")

    df = df[required].dropna()

    # Outliers
    for col in ["Estimated_Claim_Amount", TARGET]:
        df = winsorize(df, col)

    # Target log transform (matches prediction using expm1)
    y = np.log1p(df[TARGET].astype(float))
    X = df[FEATURES].copy()

    # Encode + align to production
    X_encoded = pd.get_dummies(X, drop_first=False)

    prod_model, feature_columns = load_model()
    X_encoded = X_encoded.reindex(columns=feature_columns, fill_value=0)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42
    )

    # Old model performance
    y_pred_old = prod_model.predict(X_test)
    rmse_old = mean_squared_error(y_test, y_pred_old, squared=False)

    # Train new model
    new_model = RandomForestRegressor(**prod_model.get_params())
    new_model.fit(X_train, y_train)

    y_pred_new = new_model.predict(X_test)
    rmse_new = mean_squared_error(y_test, y_pred_new, squared=False)

    promoted = False
    if rmse_new < rmse_old:
        save_model(new_model, feature_columns, versioned=True)
        promoted = True

    return {"rmse_old": rmse_old, "rmse_new": rmse_new, "promoted": promoted}
