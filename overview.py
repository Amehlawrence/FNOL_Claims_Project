import pandas as pd
import streamlit as st
import numpy as np

def customer_overview(policy_claim):
    st.title(" Customer claim Overview")
    st.markdown(" ### comprehensive overview of insurance claims data and key metrics")

    # ✅ Safety checks
    required_cols = [
        "Ultimate_Claim_Amount",
        "Estimated_Claim_Amount",
        "Driver_age",
        "Claim_Type",
        "Traffic_Condition",
        "Weather_Condition",
    ]
    missing = [c for c in required_cols if c not in policy_claim.columns]
    if missing:
        st.error(
            "❌ Your dataset is missing required columns:\n\n"
            + "\n".join([f"- {m}" for m in missing])
            + "\n\nThis usually happens if you saved the CSV AFTER get_dummies() (encoded dataset). "
              "Use the clean dashboard CSV."
        )
        return

    # Convert Ultimate_Claim_Amount to money for display if it looks like log
    ultimate_series = pd.to_numeric(policy_claim["Ultimate_Claim_Amount"], errors="coerce")
    if pd.notna(ultimate_series.max()) and ultimate_series.max() < 1000:
        ultimate_money = np.expm1(ultimate_series)
    else:
        ultimate_money = ultimate_series

    # Use a temp column so sums/means are money-scale even if original is log-scale
    tmp = policy_claim.copy()
    tmp["Ultimate_Claim_Amount_money"] = ultimate_money

    # ✅ SECTION CHOOSER
    sections = st.multiselect(
        "Choose what to display:",
        [
            "Key Performance Indicators",
            "Claim Type Analysis",
            "Environment Condition Analysis",
            "Weather Impact on Claims",
            "Summary Totals"
        ],
        default=["Key Performance Indicators", "Claim Type Analysis"]
    )

    # ---------- KPIs ----------
    if "Key Performance Indicators" in sections:
        st.subheader(" key Performance Indicators")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Lowest Claim Amount", f"${ultimate_money.min():,.2f}")
        with col2:
            st.metric("Highest Claim Amount", f"${ultimate_money.max():,.2f}")
        with col3:
            st.metric("Youngest Driver Age", f"{policy_claim['Driver_age'].min()} yrs")
        with col4:
            st.metric("Oldest Driver Age", f"{policy_claim['Driver_age'].max()} yrs")

        st.markdown("---")

    # ----- Claim Type Analysis -----
    if "Claim Type Analysis" in sections:
        st.subheader(" Claim Type Analysis")

        claim_type_analysis = tmp.groupby("Claim_Type").agg({
            "Estimated_Claim_Amount": ['sum', 'mean', 'count'],
            "Ultimate_Claim_Amount_money": ['sum', 'mean']
        }).round(2)

        claim_type_analysis.columns = ['Eca_Total', 'Eca_Avg','Eca_Count', 'Uca_Total', 'Uca_Avg']
        claim_type_analysis = claim_type_analysis.reset_index()

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""Claim Type Summary""")
            st.dataframe(claim_type_analysis, use_container_width=True, hide_index=True)

        with col2:
            st.markdown("""Key Insights""")
            highest_claim_type = claim_type_analysis.loc[claim_type_analysis['Uca_Total'].idxmax()]
            lowest_claim_type = claim_type_analysis.loc[claim_type_analysis['Uca_Total'].idxmin()]
            st.info(f"**Highest Cost Type**: {highest_claim_type['Claim_Type']} (${highest_claim_type['Uca_Total']:,.2f})")
            st.info(f"**Lowest Cost Type**: {lowest_claim_type['Claim_Type']} (${lowest_claim_type['Uca_Total']:,.2f})")
            st.success(f"**Total Claims Analyzed**: {int(claim_type_analysis['Eca_Count'].sum()):,}")

        st.markdown("---")

    # ---- Environment Condition Analysis -----
    if "Environment Condition Analysis" in sections:
        st.subheader(" Environment Conditon Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("** Traffic Condition Distribution**")
            traffic_counts = policy_claim['Traffic_Condition'].value_counts()
            st.dataframe(
                traffic_counts.reset_index().rename(columns={'index': 'Traffic Condition', 'Traffic_Condition': 'Count'}),
                use_container_width=True,
                hide_index=True
            )

        with col2:
            st.markdown("** Weather Condition Distribution**")
            weather_counts = policy_claim["Weather_Condition"].value_counts()
            st.dataframe(
                weather_counts.reset_index().rename(columns={"index": "Weather Condition", "Weather_Condition": "Count"}),
                use_container_width=True,
                hide_index=True
            )

        st.markdown("---")

    # ----- Weather Impact Analysis ------
    if "Weather Impact on Claims" in sections:
        st.subheader(" Weather Impact on Claims")

        weather_impact = tmp.groupby("Weather_Condition").agg({
            'Estimated_Claim_Amount': ['sum', 'mean', 'count'],
            'Ultimate_Claim_Amount_money': ['sum', 'mean']
        }).round(2)

        weather_impact.columns = ['Eca_Total', 'Eca_Avg','Eca_Count', 'Uca_Total', 'Uca_Avg']
        weather_impact = weather_impact.reset_index().sort_values('Eca_Count', ascending=False)

        st.dataframe(weather_impact, use_container_width=True, hide_index=True)

        st.markdown("---")

    # ----- Summary Totals -----
    if "Summary Totals" in sections:
        col1, col2, col3 = st.columns(3)

        total_estimated = policy_claim['Estimated_Claim_Amount'].sum()
        total_ultimate = ultimate_money.sum()

        with col1:
            st.metric("Total Estimated Claims", f"${total_estimated:,.2f}")

        with col2:
            st.metric("Total Ultimate Claims", f"${total_ultimate:,.2f}")

        with col3:
            avg_differences = ((total_ultimate - total_estimated) / total_estimated * 100) if total_estimated else 0
            st.metric("Average Differences", f"{avg_differences:+.1f}%")
