from pathlib import Path
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="AI for Medicine",
    page_icon="🩺",
    layout="wide"
)

# Model loading
MODEL_PATH = Path(__file__).resolve().parent / "models/diabetes_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


artifact = load_model()

model = artifact["model"]
feature_names = artifact["feature_names"]
threshold = artifact["threshold"]

# Application header
st.title("AI for Medicine")
st.subheader("Explainable Diabetes Classification")

st.write(
    "A machine learning research project "
    "using CDC BRFSS data and SHAP explainability."
)

st.warning(
    "This application is intended for research "
    "and educational purposes only. "
    "It is not a medical diagnostic tool."
)

# Model information
st.success("Model loaded successfully.")

st.subheader("Model Information")

col1, col2, col3 = st.columns(3)

col1.metric("Model", artifact["model_name"])
col2.metric("Features", len(feature_names))
col3.metric("Threshold", threshold)