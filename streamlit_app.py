import streamlit as st
import pandas as pd
import joblib

# Load the trained model and dataset
model = joblib.load("XGBoost_tuned.joblib")
df = pd.read_csv("loa_enriched (1).csv")

# App title
st.title("Healthcare Price Predictor")

st.write(
    "Estimate healthcare procedure prices across U.S. cities."
)

# Get required model features
features = model.feature_names_in_

# User inputs
inputs = {}

for feature in features:
    label = feature.replace("_", " ").title()

    if pd.api.types.is_numeric_dtype(df[feature]):
        inputs[feature] = st.number_input(
            label,
            value=float(df[feature].median())
        )
    else:
        inputs[feature] = st.selectbox(
            label,
            sorted(df[feature].dropna().unique())
        )

# Prepare input for prediction
input_data = pd.DataFrame([inputs])

# Prediction
if st.button("Predict Healthcare Price"):
    prediction = model.predict(input_data)

    st.subheader("Estimated Healthcare Price")
    st.write(f"**${prediction[0]:,.2f}**")