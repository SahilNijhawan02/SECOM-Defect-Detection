import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load pipeline
pipeline = joblib.load("secom_pipeline.pkl")

st.set_page_config(
    page_title="SECOM Wafer Defect Detection",
    page_icon="🔬"
)

st.title("🔬 Semiconductor Wafer Defect Detection")

st.write("""
Upload a CSV file containing the 297 sensor features.

The model predicts whether a wafer will:

✅ PASS

❌ FAIL
""")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data")

        st.dataframe(data.head())

        predictions = pipeline.predict(data)

        probabilities = pipeline.predict_proba(data)

        results = []

        for pred, prob in zip(
            predictions,
            probabilities
        ):

            results.append(
                {
                    "Prediction":
                    "FAIL" if pred == 1 else "PASS",

                    "Confidence (%)":
                    round(np.max(prob) * 100, 2)
                }
            )

        result_df = pd.DataFrame(results)

        st.subheader("Prediction Results")

        st.dataframe(result_df)

        st.success(
            "Prediction completed successfully."
        )

    except Exception as e:

        st.error(
            f"Error: {e}"
        )

        st.info(
            "Please upload a CSV with the same structure as sample_data.csv"
        )