from pathlib import Path
import streamlit as st
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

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
@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(model)


explainer = load_explainer()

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



# Dataset loading
DATA_PATH = (
    Path(__file__).resolve().parent
    / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


df = load_data()

# Research sample selection
st.divider()
st.subheader("Research Sample Selection")

st.write(
    "Select a sample from the CDC BRFSS dataset "
    "to explore the model's predictions."
)

sample_index = st.number_input(
    "Sample ID",
    min_value=0,
    max_value=len(df) - 1,
    value=0,
    step=1
)

sample = df.iloc[[int(sample_index)]][feature_names]

st.subheader("Sample Features")

st.dataframe(
    sample.T.rename(columns={int(sample_index): "Value"})
)



# Prediction section
st.divider()
st.subheader("Prediction Results")

if st.button("Run Prediction", type="primary"):

    score = float(model.predict_proba(sample)[0, 1])
    prediction = int(score >= threshold)

    actual = int(
        df.iloc[int(sample_index)][artifact["target_column"]]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Model Score", f"{score:.4f}")
    col2.metric("Decision Threshold", f"{threshold:.2f}")
    col3.metric("Predicted Class", prediction)

    st.progress(score)

    if prediction == 1:
        st.info("Model prediction: Positive class")
    else:
        st.info("Model prediction: Negative class")

    st.write("Recorded class:", actual)

    if prediction == actual:
        st.success("Prediction matches the recorded class.")
    else:
        st.warning("Prediction differs from the recorded class.")

    st.caption(
        "The model score is not a calibrated clinical probability. "
        "The recorded class is based on self-reported survey data."
    )
        # SHAP explanation
    st.divider()
    st.subheader("Prediction Explanation")

    st.write(
        "Explore how individual features contributed "
        "to the model's prediction."
    )

    shap_values = explainer(sample)

    # Waterfall plot
    shap.plots.waterfall(
        shap_values[0],
        max_display=15,
        show=False
    )

    fig = plt.gcf()
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Red indicates positive contributions and blue "
        "indicates negative contributions to the raw model output. "
        "SHAP values do not establish causality."
    )