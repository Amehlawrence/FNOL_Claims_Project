import streamlit as st
import pandas as pd
import numpy as np
from models import load_model

def FNOL_prediction(policy_claim):
    st.title(" FNOL Claim Prediction")
    st.markdown("### Predict ultimate claim amount based on incident details")

    # ✅ Safety checks (prevents KeyError)
    required_cols = ["Claim_Type", "Traffic_Condition", "Weather_Condition", "Vehicle_Type"]
    missing = [c for c in required_cols if c not in policy_claim.columns]
    if missing:
        st.error(
            "❌ Prediction page can't run because these columns are missing:\n\n"
            + "\n".join([f"- {m}" for m in missing])
            + "\n\nThis usually happens if the CSV was saved AFTER get_dummies(). "
              "Use the clean dashboard CSV."
        )
        return

    # Layout
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("🧾 Enter Claim Details")

        with st.form("prediction_form"):
            col1a, col1b = st.columns(2)

            with col1a:
                claim_type = st.selectbox(
                    "Claim Type",
                    options=policy_claim["Claim_Type"].dropna().unique()
                )

                estimated_claim = st.number_input(
                    "Estimated Claim Amount ($)",
                    min_value=0.0,
                    value=1000.0,
                    step=100.0
                )

            with col1b:
                traffic_condition = st.selectbox(
                    "Traffic Condition",
                    options=policy_claim["Traffic_Condition"].dropna().unique()
                )

                weather_condition = st.selectbox(
                    "Weather Condition",
                    options=policy_claim["Weather_Condition"].dropna().unique()
                )

                vehicle_type = st.selectbox(
                    "Vehicle Type",
                    options=policy_claim["Vehicle_Type"].dropna().unique()
                )

                vehicle_year = st.number_input(
                    "Vehicle Year",
                    min_value=1900,
                    max_value=2100,
                    value=2020
                )

                driver_age = st.number_input(
                    "Driver Age",
                    min_value=18,
                    max_value=100,
                    value=35
                )

                license_age = st.number_input(
                    "License Age (years)",
                    min_value=0,
                    max_value=80,
                    value=10
                )

            predict_button = st.form_submit_button(
                "🔮 Predict Ultimate Claim Amount",
                use_container_width=True
            )

    with col2:
        st.subheader("📋 Input Summary")
        st.info(f"""
        **Selected Parameters:**
        - Claim Type: {claim_type}
        - Vehicle Type: {vehicle_type}
        - Traffic Condition: {traffic_condition}
        - Weather Condition: {weather_condition}
        - Vehicle Year: {vehicle_year}
        - Driver Age: {driver_age}
        - License Age: {license_age}
        - Estimated Claim Amount: ${estimated_claim:,.2f}
        """)

    if predict_button:
        st.markdown("---")
        st.subheader("📊 Prediction Results")

        try:
            # Load model + feature columns
            model, feature_columns = load_model()

            input_data = pd.DataFrame({
                "Claim_Type": [str(claim_type)],
                "Estimated_Claim_Amount": [float(estimated_claim)],
                "Traffic_Condition": [str(traffic_condition)],
                "Weather_Condition": [str(weather_condition)],
                "Vehicle_Type": [str(vehicle_type)],
                "Vehicle_Year": [int(vehicle_year)],
                "Driver_age": [int(driver_age)],
                "License_age": [int(license_age)]
            })

            input_encoded = pd.get_dummies(input_data, drop_first=False)
            input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

            with st.spinner("Making prediction..."):
                prediction = model.predict(input_encoded)
                predicted_amount = np.expm1(prediction[0])

            col_result1, col_result2, col_result3 = st.columns(3)

            with col_result1:
                st.metric("Estimated Claim Amount", f"${estimated_claim:,.2f}")

            with col_result2:
                st.metric(
                    "Predicted Ultimate Amount",
                    f"${predicted_amount:,.2f}",
                    f"${predicted_amount - estimated_claim:,.2f}"
                )

            with col_result3:
                # ✅ Prevent divide-by-zero
                variance = ((predicted_amount - estimated_claim) / estimated_claim) * 100 if estimated_claim else 0.0
                st.metric("Variance", f"{variance:.1f}%")

            st.success("✅ Prediction Completed successfully!")

            if predicted_amount > estimated_claim:
                st.warning("⚠️ Predicted amount is higher than estimated. Additional review may be required.")
            else:
                st.info("ℹ️ Predicted amount is within or below the estimate.")

        except Exception as e:
            st.error(f"❌ Error making prediction: {e}")
            st.info("Please check if the model and feature columns are correctly loaded.")
