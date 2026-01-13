import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

def fnol_visualizations(policy_claim):
    st.header("📊 FNOL Visualizations")

    viz_type = st.radio(
        "Choose visualization type:",
        [
            "Univariate Analysis",
            "Categorical Analysis",
            "Seasonal Trends",
            "Bivariate Analysis",
            "Correlation Heatmap",
        ],
        horizontal=True
    )

    # ============================
    # 1) Univariate Distributions
    # ============================
    if viz_type == "Univariate Analysis":
        st.subheader("Univariate Distributions")

        fig = plt.figure(figsize=(20, 12))

        plt.subplot(2, 3, 1)
        sns.histplot(policy_claim["Estimated_Claim_Amount"], bins=30, kde=True, color='blue')
        plt.title("Estimated Claim Amount")
        plt.xlabel("Estimated_Claim_Amount")

        plt.subplot(2, 3, 2)
        sns.histplot(policy_claim["Ultimate_Claim_Amount"], bins=30, kde=True, color='green')
        plt.title("Ultimate Claim Amount")
        plt.xlabel("Ultimate_Claim_Amount")

        plt.subplot(2, 3, 3)
        sns.histplot(policy_claim["License_age"], bins=30, kde=True, color='darkblue')
        plt.title("License Age")
        plt.xlabel("License_age")

        plt.subplot(2, 3, 4)
        sns.histplot(policy_claim["Driver_age"], bins=30, kde=True, color='pink')
        plt.title("Driver Age")
        plt.xlabel("Driver_age")

        plt.subplot(2, 3, 5)
        sns.histplot(policy_claim["fnol_delay"], bins=30, kde=True, color='blue')
        plt.title("FNOL Delay")
        plt.xlabel("fnol_delay")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ============================
    # 2) Categorical Analysis
    # ============================
    elif viz_type == "Categorical Analysis":
        st.subheader("Categorical Distributions")

        fig = plt.figure(figsize=(15, 10))

        
        plt.subplot(2, 2, 1)
        weather_counts = policy_claim["Weather_Condition"].value_counts()
        plt.pie(
            weather_counts.values,
            labels=weather_counts.index,
            autopct="%1.1f%%",
            startangle=140
        )
        plt.title("Weather Condition Distribution")
        plt.axis("equal")

        
        plt.subplot(2, 2, 2)
        traffic = policy_claim["Traffic_Condition"].value_counts()
        sns.barplot(x=traffic.index, y=traffic.values, color="green")
        plt.title("Traffic Condition")
        plt.xlabel("Traffic Condition")
        plt.ylabel("Count")
        plt.xticks(rotation=30)

        
        plt.subplot(2, 2, 3)
        claim_type_counts = policy_claim["Claim_Type"].value_counts()
        plt.pie(
            claim_type_counts.values,
            labels=claim_type_counts.index,
            autopct="%1.1f%%",
            startangle=140
        )
        plt.title("Claim Type Distribution")
        plt.axis("equal")

        
        plt.subplot(2, 2, 4)
        vehicle = policy_claim["Vehicle_Type"].value_counts()
        sns.barplot(x=vehicle.index, y=vehicle.values, color="blue")
        plt.title("Vehicle Type")
        plt.xlabel("Vehicle Type")
        plt.ylabel("Count")
        plt.xticks(rotation=90)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ============================
    # 3) Seasonal Trends
    # ============================
    elif viz_type == "Seasonal Trends":
        st.subheader("Seasonal Claim Trends")

        df = policy_claim.copy()
        df["Accident_YearMonth"] = df["Accident_Date"].dt.strftime("%Y-%m")
        df["Settlement_YearMonth"] = df["Settlement_Date"].dt.strftime("%Y-%m")

        fig = plt.figure(figsize=(20, 10))

        plt.subplot(2, 1, 1)
        monthly_claims = df.groupby("Accident_YearMonth").size()
        plt.plot(monthly_claims.index, monthly_claims.values, marker="o")
        plt.title("Monthly Claims Frequency")
        plt.xlabel("Year-Month")
        plt.ylabel("Number of Claims")
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)

        plt.subplot(2, 1, 2)
        settlement_claims = df.groupby("Settlement_YearMonth").size()
        plt.plot(settlement_claims.index, settlement_claims.values, marker="o")
        plt.title("Monthly Settlement Frequency")
        plt.xlabel("Year-Month")
        plt.ylabel("Number of Settlements")
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ============================
    # 4) Bivariate Analysis
    # ============================
    elif viz_type == "Bivariate Analysis":
        st.subheader("Bivariate Analysis (Total Ultimate Claim Amount)")

        fig = plt.figure(figsize=(15, 6))

        claim_type_amt = policy_claim.groupby("Claim_Type")["Ultimate_Claim_Amount"].sum().reset_index()
        weather_amt = policy_claim.groupby("Weather_Condition")["Ultimate_Claim_Amount"].sum().reset_index()
        vehicle_amt = policy_claim.groupby("Vehicle_Type")["Ultimate_Claim_Amount"].sum().reset_index()

        plt.subplot(1, 3, 1)
        sns.barplot(data=claim_type_amt, x="Claim_Type", y="Ultimate_Claim_Amount", color = "darkblue")
        plt.xticks(rotation=40)
        plt.title("By Claim Type")
        plt.xlabel("Claim Type")
        plt.ylabel("Total Ultimate Claim")

        plt.subplot(1, 3, 2)
        sns.barplot(data=weather_amt, x="Weather_Condition", y="Ultimate_Claim_Amount", color = "blue")
        plt.xticks(rotation=40)
        plt.title("By Weather")
        plt.xlabel("Weather")
        plt.ylabel("Total Ultimate Claim")

        plt.subplot(1, 3, 3)
        sns.barplot(data=vehicle_amt, x="Vehicle_Type", y="Ultimate_Claim_Amount", color = "green")
        plt.xticks(rotation=40)
        plt.title("By Vehicle Type")
        plt.xlabel("Vehicle Type")
        plt.ylabel("Total Ultimate Claim")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ============================
    # 5) Correlation Heatmap
    # ============================
    elif viz_type == "Correlation Heatmap":
        st.subheader("Correlation Heatmap")

        num_only = policy_claim.select_dtypes(include=["int64", "float64"])
        corr = num_only.corr()

        fig = plt.figure(figsize=(10, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
        plt.title("Correlation Matrix")
        st.pyplot(fig)
        plt.close(fig)
