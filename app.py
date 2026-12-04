from pathlib import Path

import streamlit as st
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from prediction_explainer import generate_local_explanation

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models/diabetes_model.joblib"
DATA_PATH = BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
FIGURE_DIR = BASE_DIR / "reports/figures"
LOGO_PATH = BASE_DIR / "assets/logo.png"

st.set_page_config(
    page_title="DiaNexora",
    page_icon="🧠",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


artifact = load_model()
model = artifact["model"]
feature_names = artifact["feature_names"]
threshold = artifact["threshold"]
df = load_data()


@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(model)


FEATURE_LABELS = {
    "HighBP": "High Blood Pressure",
    "HighChol": "High Cholesterol",
    "CholCheck": "Cholesterol Check",
    "BMI": "Body Mass Index",
    "Smoker": "Smoking History",
    "Stroke": "Stroke History",
    "HeartDiseaseorAttack": "Heart Disease or Attack",
    "PhysActivity": "Physical Activity",
    "Fruits": "Daily Fruit Consumption",
    "Veggies": "Daily Vegetable Consumption",
    "HvyAlcoholConsump": "Heavy Alcohol Consumption",
    "AnyHealthcare": "Healthcare Coverage",
    "NoDocbcCost": "Healthcare Cost Barrier",
    "GenHlth": "General Health",
    "MentHlth": "Poor Mental Health Days",
    "PhysHlth": "Poor Physical Health Days",
    "DiffWalk": "Walking Difficulty",
    "Sex": "Sex",
    "Age": "Age Group",
    "Education": "Education Level",
    "Income": "Income Category"
}

AGE_GROUPS = {
    1: "18-24",
    2: "25-29",
    3: "30-34",
    4: "35-39",
    5: "40-44",
    6: "45-49",
    7: "50-54",
    8: "55-59",
    9: "60-64",
    10: "65-69",
    11: "70-74",
    12: "75-79",
    13: "80+"
}

HEALTH_GROUPS = {
    1: "Excellent",
    2: "Very Good",
    3: "Good",
    4: "Fair",
    5: "Poor"
}

EDUCATION_GROUPS = {
    1: "Never attended school / Kindergarten",
    2: "Grades 1-8",
    3: "Grades 9-11",
    4: "High School Graduate",
    5: "Some College",
    6: "College Graduate"
}

INCOME_GROUPS = {
    1: "Less than $10,000",
    2: "$10,000-$14,999",
    3: "$15,000-$19,999",
    4: "$20,000-$24,999",
    5: "$25,000-$34,999",
    6: "$35,000-$49,999",
    7: "$50,000-$74,999",
    8: "$75,000 or more"
}

BINARY_FEATURES = [
    "HighBP", "HighChol", "CholCheck",
    "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "DiffWalk"
]


def format_value(feature, value):
    value = int(value)

    if feature == "Age":
        return AGE_GROUPS.get(value, "Unknown")

    if feature == "GenHlth":
        return HEALTH_GROUPS.get(value, "Unknown")

    if feature == "Education":
        return EDUCATION_GROUPS.get(value, "Unknown")

    if feature == "Income":
        return INCOME_GROUPS.get(value, "Unknown")

    if feature == "Sex":
        return {0: "Female", 1: "Male"}.get(value, "Unknown")

    if feature in BINARY_FEATURES:
        return {0: "No", 1: "Yes"}.get(value, "Unknown")

    if feature in ["MentHlth", "PhysHlth"]:
        return f"{value} days"

    return str(value)


# Sidebar

if LOGO_PATH.exists():
    st.sidebar.image(str(LOGO_PATH), width=250)
else:
    st.sidebar.title("DiaNexora")

st.sidebar.caption("Explainable AI for Diabetes Classification")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Research Explorer",
        "Explainable AI",
        "Model Performance",
        "About"
    ]
)

st.sidebar.divider()
st.sidebar.caption("CDC BRFSS 2015 & 2017")
st.sidebar.caption("Research and educational use only.")
st.sidebar.caption("AI for Medicine Hackathon")

st.warning(
    "This application is intended for research and "
    "educational purposes only. It is not a medical "
    "diagnostic tool."
)


# Dashboard

if page == "Dashboard":

    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=450)

    st.title("DiaNexora")

    st.subheader(
        "Explainable AI for Diabetes Classification"
    )

    st.write(
        "An explainable machine learning research project "
        "using public health survey data, temporal external "
        "validation and SHAP-based interpretability."
    )

    st.success("Model loaded successfully.")

    st.subheader("Research Problem")

    st.write(
        "Machine learning models can identify patterns "
        "associated with recorded diabetes status, but "
        "their predictions may be difficult to interpret."
    )

    st.subheader("Our Objective")

    st.write(
        "DiaNexora investigates how explainable machine "
        "learning can help public health researchers "
        "understand model behavior and evaluate its "
        "performance across different survey years."
    )

    st.divider()

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("2015 Dataset Records", f"{len(df):,}")
    col2.metric("Model Features", len(feature_names))
    col3.metric("External Validation Records", "275,854")

    st.divider()

    st.subheader("External Validation Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("ROC-AUC", "0.8314")
    col2.metric("Accuracy", "77.99%")
    col3.metric("Recall", "69.29%")
    col4.metric("F1 Score", "0.4701")

    st.caption(
        "Results obtained using CDC BRFSS 2017 data."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Model:**", artifact["model_name"])
    st.write("**Decision Threshold:**", threshold)
    st.write("**Training Data Year:**", 2015)
    st.write("**External Validation Year:**", 2017)

    st.info(
        "The model classifies recorded diabetes status "
        "in survey data. It does not predict future "
        "diabetes onset."
    )


# Research Explorer

elif page == "Research Explorer":

    st.title("Research Explorer")

    st.write(
        "Explore existing survey records and examine "
        "model predictions."
    )

    st.caption(
        "Sample IDs represent dataset row positions, "
        "not personal identifiers. Samples may belong "
        "to the training or evaluation dataset."
    )

    sample_index = st.number_input(
        "Sample ID",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        step=1
    )

    sample = df.iloc[[int(sample_index)]][feature_names]

    display_data = pd.DataFrame({
        "Feature": [
            FEATURE_LABELS.get(feature, feature)
            for feature in feature_names
        ],
        "Value": [
            format_value(feature, sample.iloc[0][feature])
            for feature in feature_names
        ]
    })

    with st.expander("View Sample Features", expanded=True):
        st.dataframe(
            display_data,
            hide_index=True,
            height=400
        )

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
            "Model scores are not calibrated clinical "
            "probabilities. Recorded classes are based "
            "on self-reported survey data."
        )

        st.divider()

        st.subheader("Individual Prediction Explanation")

        explainer = load_explainer()
        shap_values = explainer(sample)

        

        explanation = generate_local_explanation(
            score=score,
            threshold=threshold,
            shap_values=shap_values[0].values,
            feature_names=feature_names,
            feature_labels=FEATURE_LABELS,
            actual=actual
        )

        st.markdown(explanation)

        st.caption(
            "This interpretation is generated using "
            "rule-based explanations of SHAP contributions."
        )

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
            "Red increases and blue decreases the raw "
            "model output. SHAP values do not establish causality."
        )


# Explainable AI

elif page == "Explainable AI":

    st.title("Explainable AI")

    st.write(
        "SHAP explains how features contribute "
        "to model predictions."
    )

    tab1, tab2, tab3 = st.tabs([
        "Feature Importance",
        "Beeswarm Analysis",
        "Individual Example"
    ])

    with tab1:
        st.subheader("Global Feature Importance")
        st.image(str(FIGURE_DIR / "shap_bar.png"))
        st.caption(
            "Mean absolute SHAP values calculated "
            "from 1,000 sampled records."
        )

    with tab2:
        st.subheader("SHAP Beeswarm Plot")
        st.image(str(FIGURE_DIR / "shap_beeswarm.png"))
        st.caption(
            "Feature values and their contributions "
            "to the raw model output."
        )

    with tab3:
        st.subheader("Individual Waterfall Example")
        st.image(str(FIGURE_DIR / "shap_waterfall.png"))
        st.caption(
            "An example explaining an individual "
            "model prediction."
        )

    st.info(
        "SHAP explains model behavior, not medical "
        "cause-and-effect relationships."
    )


# Model Performance

elif page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Comparison of internal evaluation and "
        "temporal external validation results."
    )

    performance = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "Average Precision"
        ],
        "Internal (2015)": [
            0.7766, 0.3492, 0.6985,
            0.4656, 0.8306, 0.4299
        ],
        "External (2017)": [
            0.7799, 0.3557, 0.6929,
            0.4701, 0.8314, 0.4375
        ]
    })

    st.dataframe(performance, hide_index=True)

    st.bar_chart(
        performance.set_index("Metric"),
        stack=False
    )

    st.subheader("External Validation Confusion Matrix")

    confusion_matrix = pd.DataFrame(
        [[188217, 48775], [11936, 26926]],
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    )

    st.dataframe(confusion_matrix)

    st.caption(
        "External validation was performed on "
        "275,854 processed BRFSS 2017 records."
    )

    st.subheader("Performance Interpretation")

    st.write(
        "The model achieved similar ROC-AUC values "
        "across both survey years. However, its limited "
        "precision and missed positive cases remain "
        "important limitations."
    )

    st.warning(
        "The model produces false positives and false "
        "negatives. External validation does not "
        "establish clinical suitability."
    )


# About

elif page == "About":

    st.title("About DiaNexora")

    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=350)

    st.subheader("Project Objective")

    st.write(
        "DiaNexora investigates explainable machine "
        "learning for diabetes classification using "
        "public health survey data."
    )

    st.subheader("Target Users")

    st.write(
        "Public health researchers, machine learning "
        "researchers and students exploring explainable AI."
    )

    st.subheader("Potential Benefits")

    st.markdown("""
- Understanding model behavior.
- Exploring associations in public health data.
- Comparing performance across survey years.
- Supporting educational research on explainable AI.
    """)

    st.subheader("Potential Harms")

    st.markdown("""
- Misinterpretation of model scores as clinical probabilities.
- False positive and false negative classifications.
- Potential performance differences across demographic groups.
- Inappropriate use outside the research context.
    """)

    st.subheader("Data Sources")

    st.markdown(
        "[CDC BRFSS 2015 Dataset (Kaggle)]"
        "(https://www.kaggle.com/datasets/alexteboul/"
        "diabetes-health-indicators-dataset)"
    )

    st.markdown(
        "[CDC BRFSS 2017 Dataset]"
        "(https://www.cdc.gov/brfss/annual_data/annual_2017.html)"
    )

    st.subheader("Technologies")

    st.write(
        "Python, Pandas, Scikit-learn, SHAP, "
        "Matplotlib and Streamlit."
    )

    st.subheader("Scientific Limitations")

    st.markdown("""
- Data is based on self-reported survey responses.
- The datasets represent adult US populations.
- Model scores are not calibrated clinical probabilities.
- SHAP values do not establish causality.
- Missing records were excluded during external data preparation.
- External validation uses a later release of the same survey.
- The model does not predict future diabetes onset.
- The application is not intended for medical diagnosis.
    """)

    st.subheader("Future Work")

    st.markdown("""
- Evaluate performance across demographic groups.
- Assess and improve model calibration.
- Investigate missing-data selection bias.
- Validate the model using independent clinical datasets.
    """)

    st.subheader("AI Usage Disclosure")

    st.write(
        "ChatGPT was used to assist with development, "
        "documentation and logo design."
    )

    st.divider()

    st.caption(
        "DiaNexora — Developed for the AI for Medicine Hackathon."
    )