
from pathlib import Path
import hashlib
import json
import logging

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import streamlit as st


from prediction_explainer import generate_local_explanation


# ============================================================
# 1. Application configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models/diabetes_model.joblib"
DATA_PATH = BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
SPLIT_PATH = BASE_DIR / "models/research_split.npz"

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
LOGO_PATH = BASE_DIR / "assets/logo.png"

LOGGER = logging.getLogger(__name__)

st.set_page_config(
    page_title="DiaNexora",
    page_icon="🧠",
    layout="wide"
)


# ============================================================
# 2. Constants and feature labels
# ============================================================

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

BINARY_FEATURES = {
    "HighBP", "HighChol", "CholCheck",
    "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "DiffWalk"
}

METRIC_LABELS = {
    "Accuracy": "Accuracy",
    "Balanced_Accuracy": "Balanced Accuracy",
    "Precision": "Precision",
    "Recall": "Recall",
    "Specificity": "Specificity",
    "Negative_Predictive_Value": "Negative Predictive Value",
    "F1": "F1 Score",
    "ROC_AUC": "ROC-AUC",
    "Average_Precision": "Average Precision",
    "Brier_Score": "Brier Score",
    "False_Positive_Rate": "False Positive Rate",
    "False_Negative_Rate": "False Negative Rate"
}

DEMOGRAPHIC_LABELS = {
    "Sex": "Sex",
    "Age": "Age Group",
    "Education": "Education Level",
    "Income": "Income Category"
}


# ============================================================
# 3. File loading and integrity verification
# ============================================================

def file_signature(path):

    if not path.is_file():
        raise FileNotFoundError(path.name)

    info = path.stat()

    return (
        str(path),
        info.st_size,
        info.st_mtime_ns
    )


@st.cache_data(show_spinner=False)
def calculate_sha256(signature):

    path = Path(signature[0])
    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


@st.cache_resource(show_spinner=False)
def load_model(signature):

    artifact = joblib.load(signature[0])

    required_keys = {
        "model",
        "model_name",
        "feature_names",
        "threshold",
        "target_column",
        "training_records",
        "internal_test_records",
        "external_validation_records",
        "training_year",
        "external_validation_year",
        "internal_metrics",
        "external_metrics",
        "dataset_fingerprints",
        "split_fingerprints",
        "random_state"
    }

    missing = required_keys - set(artifact)

    if missing:
        raise ValueError(
            f"Missing model metadata: {missing}"
        )

    if not 0 < artifact["threshold"] < 1:
        raise ValueError("Invalid decision threshold.")

    model = artifact["model"]

    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected model classes.")

    if list(model.feature_names_in_) != list(
        artifact["feature_names"]
    ):
        raise ValueError("Model feature names do not match.")

    return artifact


@st.cache_data(show_spinner=False)
def load_csv(signature):

    return pd.read_csv(signature[0])


@st.cache_data(show_spinner=False)
def load_json(signature):

    with open(signature[0], encoding="utf-8") as file:

        return json.load(file)


def read_report_csv(filename):

    return load_csv(
        file_signature(REPORT_DIR / filename)
    )


def read_report_json(filename):

    return load_json(
        file_signature(REPORT_DIR / filename)
    )


def verify_model_integrity():

    metadata = read_report_json(
        "external_validation_metadata.json"
    )

    actual_hash = calculate_sha256(
        file_signature(MODEL_PATH)
    )

    if actual_hash != metadata["model_sha256"]:
        raise ValueError("Model fingerprint mismatch.")

    return metadata


def verify_report_metadata(metadata):

    if metadata["model_name"] != artifact["model_name"]:
        raise ValueError("Report model name mismatch.")

    if not np.isclose(
        metadata["decision_threshold"],
        threshold
    ):
        raise ValueError("Report threshold mismatch.")

    if metadata["random_state"] != artifact["random_state"]:
        raise ValueError("Report random state mismatch.")

    if "model_sha256" in metadata:

        if metadata["model_sha256"] != model_hash:
            raise ValueError("Report model fingerprint mismatch.")

    if "internal_records" in metadata:

        if metadata["internal_records"] != artifact[
            "internal_test_records"
        ]:
            raise ValueError("Internal record count mismatch.")

    if "external_records" in metadata:

        if metadata["external_records"] != artifact[
            "external_validation_records"
        ]:
            raise ValueError("External record count mismatch.")


def load_research_data():

    signature = file_signature(DATA_PATH)

    expected_hash = artifact["dataset_fingerprints"][
        "training_dataset_sha256"
    ]

    if calculate_sha256(signature) != expected_hash:
        raise ValueError("Research dataset fingerprint mismatch.")

    df = load_csv(signature)

    required_columns = set(
        feature_names + [target_column]
    )

    if not required_columns.issubset(df.columns):
        raise ValueError("Missing dataset columns.")

    expected_records = (
        artifact["training_records"]
        + artifact["internal_test_records"]
    )

    if len(df) != expected_records:
        raise ValueError("Dataset record count mismatch.")

    return df


# ============================================================
# 4. Research split loading and verification
# ============================================================

@st.cache_data(show_spinner=False)
def load_research_split(
    signature,
    expected_train_hash,
    expected_test_hash,
    expected_train_count,
    expected_test_count
):
    with np.load(signature[0], allow_pickle=False) as data:
        train_idx = data["train_idx"]
        test_idx = data["test_idx"]

    total_records = expected_train_count + expected_test_count

    for indices, expected_hash, expected_count in [
        (train_idx, expected_train_hash, expected_train_count),
        (test_idx, expected_test_hash, expected_test_count)
    ]:
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise ValueError("Invalid split indices.")

        if len(indices) != expected_count:
            raise ValueError("Split record count mismatch.")

        if np.any(indices < 0) or np.any(indices >= total_records):
            raise ValueError("Split index out of range.")

        digest = hashlib.sha256(
            np.asarray(indices, dtype="<i8").tobytes()
        ).hexdigest()

        if digest != expected_hash:
            raise ValueError("Split fingerprint mismatch.")

    combined = np.concatenate([train_idx, test_idx])

    if len(np.unique(combined)) != total_records:
        raise ValueError("Split overlap or duplicate indices detected.")

    return train_idx, test_idx


@st.cache_resource(show_spinner=False)
def load_explainer(model_signature):

    loaded_artifact = load_model(model_signature)

    return shap.TreeExplainer(
        loaded_artifact["model"],
        model_output="raw"
    )


# ============================================================
# 5. Shared interface helpers
# ============================================================

def show_logo(width=350):

    if LOGO_PATH.is_file():
        st.image(str(LOGO_PATH), width=width)


def show_figure(filename, caption=None):

    path = FIGURE_DIR / filename

    if not path.is_file():

        st.warning(
            f"Figure unavailable: {path.name}"
        )

        return

    st.image(str(path))

    if caption:
        st.caption(caption)


def format_value(feature, value):

    if pd.isna(value):
        return "Missing"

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
        return {0: "Female", 1: "Male"}.get(
            value, "Unknown"
        )

    if feature in BINARY_FEATURES:
        return {0: "No", 1: "Yes"}.get(
            value, "Unknown"
        )

    if feature in ["MentHlth", "PhysHlth"]:
        return f"{value} days"

    return str(value)


def display_table(df):

    st.dataframe(
        df,
        hide_index=True
    )


def download_table(df, filename):

    st.download_button(
        label="Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=f"download_{filename}"
    )


def show_error(message, exception):

    LOGGER.exception(message)

    st.error(message)

    st.caption(
        "Check the required project files and "
        "the application terminal for details."
    )


# ============================================================
# 6. Application initialization
# ============================================================

try:

    with st.spinner("Loading research model..."):

        validation_metadata = verify_model_integrity()

        model_signature = file_signature(MODEL_PATH)

        artifact = load_model(model_signature)

        model_hash = calculate_sha256(model_signature)

        model = artifact["model"]

        feature_names = list(artifact["feature_names"])

        target_column = artifact["target_column"]

        threshold = float(artifact["threshold"])

        internal_metrics = artifact["internal_metrics"]

        external_metrics = artifact["external_metrics"]

        for key in [
            "model_name",
            "feature_names",
            "threshold",
            "internal_metrics",
            "external_metrics"
        ]:

            if artifact[key] != validation_metadata[key]:
                raise ValueError(
                    f"Model metadata mismatch: {key}"
                )

except Exception as error:

    show_error(
        "The research model could not be initialized.",
        error
    )

    st.stop()


# ============================================================
# 7. Sidebar navigation
# ============================================================

if LOGO_PATH.is_file():

    st.sidebar.image(
        str(LOGO_PATH),
        width=250
    )

else:

    st.sidebar.title("DiaNexora")

st.sidebar.caption(
    "Explainable AI for Diabetes Classification"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Research Explorer",
        "Explainable AI",
        "Model Performance",
        "Demographic Analysis",
        "Confidence Intervals",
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


# ============================================================
# 8. Dashboard
# ============================================================

def render_dashboard():

    show_logo(450)

    st.title("DiaNexora")

    st.subheader(
        "Explainable AI for Diabetes Classification"
    )

    st.write(
        "An explainable machine learning research project "
        "combining public health survey data, temporal "
        "external validation, SHAP explanations, demographic "
        "performance analysis and statistical uncertainty."
    )

    st.success(
        "Research model loaded. Model fingerprint verified."
    )

    st.subheader("Research Problem")

    st.write(
        "Machine learning models can identify associations "
        "with recorded diabetes status, but their behavior, "
        "limitations and demographic performance differences "
        "may be difficult to interpret."
    )

    st.subheader("Research Objective")

    st.write(
        "DiaNexora helps public health and machine learning "
        "researchers investigate classification performance, "
        "model explanations and statistical uncertainty "
        "across two BRFSS survey releases."
    )

    st.divider()

    st.subheader("Dataset Overview")

    total_2015 = (
        artifact["training_records"]
        + artifact["internal_test_records"]
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "2015 Dataset",
        f"{total_2015:,}"
    )

    col2.metric(
        "Training Records",
        f"{artifact['training_records']:,}"
    )

    col3.metric(
        "Internal Test Records",
        f"{artifact['internal_test_records']:,}"
    )

    col4.metric(
        "2017 External Records",
        f"{artifact['external_validation_records']:,}"
    )

    st.divider()

    st.subheader("External Validation Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "ROC-AUC",
        f"{external_metrics['ROC_AUC']:.4f}"
    )

    col2.metric(
        "Accuracy",
        f"{external_metrics['Accuracy']:.2%}"
    )

    col3.metric(
        "Recall",
        f"{external_metrics['Recall']:.2%}"
    )

    col4.metric(
        "F1 Score",
        f"{external_metrics['F1']:.4f}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Precision",
        f"{external_metrics['Precision']:.2%}"
    )

    col2.metric(
        "Specificity",
        f"{external_metrics['Specificity']:.2%}"
    )

    col3.metric(
        "Average Precision",
        f"{external_metrics['Average_Precision']:.4f}"
    )

    st.caption(
        "Unweighted evaluation of processed BRFSS 2017 "
        "survey records."
    )

    st.divider()

    st.subheader("Model Information")

    display_table(
        pd.DataFrame({
            "Property": [
                "Model",
                "Input Features",
                "Decision Threshold",
                "Training Year",
                "External Validation Year",
                "Clinical Calibration"
            ],
            "Value": [
                artifact["model_name"],
                str(len(feature_names)),
                f"{threshold:.2f}",
                str(artifact["training_year"]),
                str(artifact["external_validation_year"]),
                "Not calibrated"
            ]
        })
    )

    st.subheader("Research Components")

    st.markdown("""
- Group-separated internal evaluation.
- Cross-validation and hyperparameter optimization.
- Temporal external validation.
- SHAP-based model interpretability.
- Demographic performance analysis.
- Bootstrap confidence intervals.
- Automated software and reproducibility tests.
    """)

    st.info(
        "The model classifies recorded diabetes status. "
        "It does not predict future diabetes onset."
    )


# ============================================================
# 9. Research Explorer
# ============================================================

def render_research_explorer():

    st.title("Research Explorer")

    st.write(
        "Explore existing public survey records and "
        "investigate individual model behavior."
    )

    st.caption(
        "Sample IDs are dataset row positions, "
        "not personal identifiers. Personal health "
        "information should not be entered."
    )

    with st.spinner("Preparing research records..."):

        df = load_research_data()

        train_idx, test_idx = load_research_split(
            file_signature(SPLIT_PATH),
            artifact["split_fingerprints"][
                "training_indices_sha256"
            ],
            artifact["split_fingerprints"][
                "test_indices_sha256"
            ],
            artifact["training_records"],
            artifact["internal_test_records"]
        )

    source = st.selectbox(
        "Research Dataset",
        [
            "Held-out Internal Test Set",
            "Training Set"
        ]
    )

    if source == "Held-out Internal Test Set":

        available_indices = test_idx

        st.info(
            "These records were excluded from final "
            "model fitting. The dataset has been "
            "previously inspected during research."
        )

    else:

        available_indices = train_idx

        st.warning(
            "Training examples are useful for explanation, "
            "but do not provide independent evidence "
            "of model performance."
        )

    sample_position = st.number_input(
        "Sample Position",
        min_value=0,
        max_value=len(available_indices) - 1,
        value=0,
        step=1,
        key=f"sample_position_{source}"
    )

    sample_index = int(
        available_indices[int(sample_position)]
    )

    sample = df.iloc[[sample_index]][
        feature_names
    ].astype("float64")

    actual = int(
        df.iloc[sample_index][target_column]
    )

    st.caption(
        f"Original dataset row: {sample_index:,}"
    )

    display_data = pd.DataFrame({
        "Feature": [
            FEATURE_LABELS.get(feature, feature)
            for feature in feature_names
        ],
        "Value": [
            format_value(
                feature,
                sample.iloc[0][feature]
            )
            for feature in feature_names
        ]
    })

    with st.expander(
        "View Sample Features",
        expanded=True
    ):

        st.dataframe(
            display_data,
            hide_index=True,
            height=400
        )

    st.divider()

    st.subheader("Prediction Results")

    run_prediction = st.button(
        "Run Prediction",
        type="primary"
    )

    if not run_prediction:
        return

    with st.spinner("Generating research explanation..."):

        probabilities = model.predict_proba(sample)

        if probabilities.shape != (1, 2):
            raise ValueError("Unexpected prediction shape.")

        if not np.isfinite(probabilities).all():
            raise ValueError("Invalid prediction values.")

        score = float(probabilities[0, 1])

        if not 0 <= score <= 1:
            raise ValueError("Invalid model score.")

        prediction = int(score >= threshold)

        explainer = load_explainer(model_signature)

        shap_result = explainer(sample)

        values = np.asarray(
            shap_result[0].values
        )

        base_value = float(
            shap_result[0].base_values
        )

        raw_output = float(
            model.decision_function(sample)[0]
        )

        reconstructed = base_value + values.sum()

        additivity_error = abs(
            reconstructed - raw_output
        )

        if not np.isfinite(additivity_error):
            raise ValueError("Invalid SHAP reconstruction.")

        if additivity_error > 1e-6:
            raise ValueError("SHAP additivity check failed.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Model Score", f"{score:.4f}")

    col2.metric(
        "Decision Threshold",
        f"{threshold:.2f}"
    )

    col3.metric("Predicted Class", prediction)

    col4.metric("Recorded Class", actual)

    outcome_type = {
        (0, 0): "True Negative",
        (1, 1): "True Positive",
        (0, 1): "False Positive",
        (1, 0): "False Negative"
    }[(actual, prediction)]

    if prediction == actual:

        st.success(
            f"{outcome_type}: prediction matches "
            "the recorded survey class."
        )

    else:

        st.warning(
            f"{outcome_type}: prediction differs "
            "from the recorded survey class."
        )

    st.caption(
        "Model scores are not calibrated clinical probabilities."
    )

    st.divider()

    st.subheader("Individual Prediction Explanation")

    explanation = generate_local_explanation(
        score=score,
        threshold=threshold,
        shap_values=values,
        feature_names=feature_names,
        feature_labels=FEATURE_LABELS,
        actual=actual
    )

    st.markdown(explanation)

    st.caption(
        "Generated using deterministic, rule-based "
        "interpretation of SHAP contributions."
    )

    st.subheader("SHAP Waterfall Plot")

    fig = None

    try:

        plt.figure()

        shap.plots.waterfall(
            shap_result[0],
            max_display=15,
            show=False
        )

        fig = plt.gcf()
        fig.tight_layout()

        st.pyplot(fig)

    finally:

        if fig is not None:
            plt.close(fig)

    st.caption(
        "Positive contributions increase the raw model "
        "output; negative contributions decrease it."
    )

    with st.expander("Technical Verification"):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Base Value",
            f"{base_value:.6f}"
        )

        col2.metric(
            "Raw Model Output",
            f"{raw_output:.6f}"
        )

        col3.metric(
            "Additivity Error",
            f"{additivity_error:.2e}"
        )

        st.success("SHAP additivity check passed.")

        contributions = pd.DataFrame({
            "Feature": feature_names,
            "SHAP Contribution": values,
            "Absolute Contribution": np.abs(values)
        }).sort_values(
            "Absolute Contribution",
            ascending=False
        )

        display_table(contributions)


# ============================================================
# 10. Explainable AI
# ============================================================

def render_explainable_ai():

    st.title("Explainable AI")

    metadata = read_report_json(
        "shap_analysis_metadata.json"
    )

    verify_report_metadata(metadata)

    st.write(
        "SHAP analysis investigates how individual "
        "features contribute to the model output."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Internal Sample",
        f"{metadata['internal_sample_size']:,}"
    )

    col2.metric(
        "External Sample",
        f"{metadata['external_sample_size']:,}"
    )

    col3.metric(
        "Rank Correlation",
        f"{metadata['rank_correlation']:.4f}"
    )

    col4.metric(
        "Shared Top 5 Features",
        f"{metadata['top5_overlap_count']}/5"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Internal Analysis",
        "External Analysis",
        "Temporal Comparison",
        "Classification Examples"
    ])

    with tab1:

        st.subheader("2015 Internal Feature Importance")

        show_figure(
            "shap_bar.png",
            "Mean absolute SHAP values from sampled "
            "held-out internal test records."
        )

        show_figure(
            "shap_beeswarm.png",
            "Feature values and contributions "
            "to the raw model output."
        )

        display_table(
            read_report_csv(
                "shap_internal_importance.csv"
            )
        )

    with tab2:

        st.subheader("2017 External Feature Importance")

        show_figure("shap_external_bar.png")

        show_figure("shap_external_beeswarm.png")

        display_table(
            read_report_csv(
                "shap_external_importance.csv"
            )
        )

    with tab3:

        st.subheader("Temporal SHAP Comparison")

        show_figure(
            "shap_importance_comparison.png"
        )

        comparison = read_report_csv(
            "shap_importance_comparison.csv"
        )

        display_table(comparison)

        download_table(
            comparison,
            "shap_importance_comparison.csv"
        )

        st.write(
            "**Shared top features:**",
            ", ".join(
                FEATURE_LABELS.get(feature, feature)
                for feature in metadata[
                    "shared_top5_features"
                ]
            )
        )

        st.info(
            "Similar feature rankings indicate descriptive "
            "agreement across the selected samples, "
            "not causal or statistical equivalence."
        )

    with tab4:

        st.subheader("Individual Classification Examples")

        examples = {
            "True Negative":
                "shap_true_negative_waterfall.png",
            "True Positive":
                "shap_true_positive_waterfall.png",
            "False Positive":
                "shap_false_positive_waterfall.png",
            "False Negative":
                "shap_false_negative_waterfall.png"
        }

        selected = st.selectbox(
            "Classification Outcome",
            list(examples)
        )

        show_figure(examples[selected])

        display_table(
            read_report_csv(
                "shap_individual_examples.csv"
            )
        )

        st.caption(
            "These examples are illustrative and "
            "are not representative of every record "
            "in their classification category."
        )

    with st.expander("SHAP Technical Details"):

        st.write(
            "Internal additivity error:",
            f"{metadata['internal_additivity_max_error']:.2e}"
        )

        st.write(
            "External additivity error:",
            f"{metadata['external_additivity_max_error']:.2e}"
        )

        st.write(
            "SHAP version:",
            metadata["shap_version"]
        )

        st.write(
            "Output space:",
            metadata["shap_output_space"]
        )

    st.warning(
        "SHAP describes model behavior, not medical "
        "cause-and-effect relationships."
    )


# ============================================================
# 11. Model Performance
# ============================================================

def render_model_performance():

    st.title("Model Performance")

    st.write(
        "Compare held-out internal evaluation and "
        "temporal external validation."
    )

    performance = pd.DataFrame({
        "Metric": list(METRIC_LABELS.values()),

        "Internal (2015)": [
            internal_metrics[key]
            for key in METRIC_LABELS
        ],

        "External (2017)": [
            external_metrics[key]
            for key in METRIC_LABELS
        ]
    })

    performance["Difference"] = (
        performance["External (2017)"]
        - performance["Internal (2015)"]
    )

    display_table(performance.round(4))

    download_table(
        performance,
        "model_performance_comparison.csv"
    )

    selected_metrics = st.multiselect(
        "Metrics to Display",
        [
            label
            for key, label in METRIC_LABELS.items()
            if key != "Brier_Score"
        ],
        default=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "Average Precision"
        ]
    )

    if selected_metrics:

        chart_data = performance[
            performance["Metric"].isin(
                selected_metrics
            )
        ].set_index("Metric")

        st.bar_chart(
            chart_data[
                ["Internal (2015)", "External (2017)"]
            ],
            stack=False
        )

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Discrimination",
        "Confusion Matrices",
        "Calibration",
        "Threshold Analysis"
    ])

    with tab1:

        show_figure("external_roc_curve.png")

        show_figure(
            "external_precision_recall_curve.png"
        )

        st.caption(
            "ROC-AUC evaluates ranking discrimination. "
            "Average precision summarizes precision-recall "
            "performance and depends on class prevalence."
        )

    with tab2:

        for title, metrics in [
            ("2015 Internal", internal_metrics),
            ("2017 External", external_metrics)
        ]:

            st.subheader(title)

            matrix = pd.DataFrame(
                [
                    [
                        metrics["True_Negatives"],
                        metrics["False_Positives"]
                    ],
                    [
                        metrics["False_Negatives"],
                        metrics["True_Positives"]
                    ]
                ],
                index=[
                    "Recorded Negative",
                    "Recorded Positive"
                ],
                columns=[
                    "Predicted Negative",
                    "Predicted Positive"
                ]
            )

            st.dataframe(matrix)

        show_figure(
            "external_confusion_matrices.png"
        )

        show_figure(
            "external_normalized_confusion_matrices.png"
        )

    with tab3:

        col1, col2 = st.columns(2)

        col1.metric(
            "Internal Brier Score",
            f"{internal_metrics['Brier_Score']:.4f}"
        )

        col2.metric(
            "External Brier Score",
            f"{external_metrics['Brier_Score']:.4f}"
        )

        show_figure(
            "external_calibration_curve.png"
        )

        show_figure(
            "external_score_distributions.png"
        )

        st.info(
            "Lower Brier scores indicate lower squared "
            "probability prediction error. Brier score "
            "alone does not establish calibration."
        )

        st.warning(
            "The model scores have not been calibrated "
            "as clinical probabilities."
        )

    with tab4:

        optimization = read_report_json(
            "optimization_metadata.json"
        )

        if optimization["selected_model"] != artifact[
            "model_name"
        ]:
            raise ValueError("Optimization model mismatch.")

        if not np.isclose(
            optimization["selected_threshold"],
            threshold
        ):
            raise ValueError("Optimization threshold mismatch.")

        st.metric(
            "Selected Decision Threshold",
            f"{threshold:.2f}"
        )

        st.write(
            optimization["threshold_selection_rule"]
        )

        show_figure(
            "threshold_comparison.png"
        )

        display_table(
            read_report_csv(
                "threshold_comparison.csv"
            )
        )

        st.caption(
            "Threshold selection used training-set "
            "cross-validation predictions. The selection "
            "rule was retrospective."
        )

    st.warning(
        "Similar performance across survey years does "
        "not establish clinical suitability. False positives "
        "and missed positive records remain important limitations."
    )


# ============================================================
# 12. Demographic Analysis
# ============================================================

def render_demographic_analysis():

    st.title("Demographic Analysis")

    metadata = read_report_json(
        "fairness_analysis_metadata.json"
    )

    verify_report_metadata(metadata)

    groups = read_report_csv(
        "fairness_all_groups.csv"
    )

    st.write(
        "Investigate differences in model performance "
        "across demographic groups."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Evaluated Group Rows",
        metadata["evaluated_group_rows"]
    )

    col2.metric(
        "Low-Support Group Rows",
        metadata["low_support_group_rows"]
    )

    col3.metric(
        "Minimum Group Size",
        metadata["minimum_group_size"]
    )

    st.caption(
        "Supported groups must also contain at least "
        f"{metadata['minimum_class_size']} positive and "
        f"{metadata['minimum_class_size']} negative records."
    )

    demographic = st.selectbox(
        "Demographic Feature",
        list(DEMOGRAPHIC_LABELS),
        format_func=lambda value: DEMOGRAPHIC_LABELS[value]
    )

    metric = st.selectbox(
        "Performance Metric",
        [
            "ROC_AUC",
            "Recall",
            "Precision",
            "False_Positive_Rate",
            "False_Negative_Rate"
        ],
        format_func=lambda value: METRIC_LABELS[value]
    )

    show_figure(
        f"fairness/{demographic.lower()}_{metric.lower()}.png"
    )

    filtered = groups[
        groups["Demographic"].astype(str).str.lower()
        == demographic.lower()
    ].copy()

    supported_only = st.checkbox(
        "Show supported groups only",
        value=True
    )

    if supported_only:

        supported = (
            filtered["Sufficient_Support"]
            .astype(str)
            .str.lower()
            .isin(["true", "1", "1.0"])
        )

        filtered = filtered[supported]

    columns = [
        "Dataset",
        "Group",
        "Records",
        "Positive_Records",
        "Negative_Records",
        "Positive_Prevalence",
        metric,
        "Sufficient_Support"
    ]

    if filtered.empty:

        st.info("No matching demographic records.")

    else:

        display_table(
            filtered[columns].round(4)
        )

        download_table(
            filtered,
            f"demographic_{demographic.lower()}.csv"
        )

    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "Performance Disparities",
        "Temporal Comparison",
        "Low-Support Groups"
    ])

    with tab1:

        show_figure(
            "fairness/disparity_heatmap_2015_internal.png"
        )

        show_figure(
            "fairness/disparity_heatmap_2017_external.png"
        )

        display_table(
            read_report_csv(
                "fairness_disparities.csv"
            )
        )

    with tab2:

        display_table(
            read_report_csv(
                "fairness_temporal_comparison.csv"
            )
        )

    with tab3:

        display_table(
            read_report_csv(
                "fairness_low_support_groups.csv"
            )
        )

        st.warning(
            "Small groups may produce unstable "
            "performance estimates."
        )

    st.subheader("Interpretation and Limitations")

    st.markdown("""
- Performance disparities are descriptive findings.
- Differences alone do not establish discrimination.
- Similar performance does not establish fairness.
- Class prevalence can influence performance metrics.
- Intersectional groups were not evaluated.
- Survey weights were not applied.
- The same decision threshold was used for every group.
    """)

    st.info(
        "See Confidence Intervals for bootstrap "
        "uncertainty estimates for supported groups."
    )


# ============================================================
# 13. Confidence Intervals
# ============================================================

def render_confidence_intervals():

    st.title("Confidence Intervals")

    metadata = read_report_json(
        "confidence_interval_metadata.json"
    )

    verify_report_metadata(metadata)

    overall = read_report_csv(
        "confidence_intervals_overall.csv"
    )

    subgroups = read_report_csv(
        "confidence_intervals_subgroups.csv"
    )

    st.write(
        "Bootstrap confidence intervals quantify "
        "sampling uncertainty for selected model "
        "performance estimates."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Confidence Level",
        f"{metadata['confidence_level']:.0%}"
    )

    col2.metric(
        "Bootstrap Iterations",
        f"{metadata['bootstrap_iterations']:,}"
    )

    col3.metric(
        "Valid Intervals",
        metadata["valid_interval_rows"]
    )

    col4.metric(
        "Subgroup Intervals",
        metadata["subgroup_metric_rows"]
    )

    tab1, tab2, tab3 = st.tabs([
        "Overall Performance",
        "Demographic Groups",
        "Statistical Method"
    ])

    with tab1:

        show_figure(
            "confidence_intervals/"
            "overall_confidence_intervals.png"
        )

        dataset = st.selectbox(
            "Evaluation Dataset",
            ["All"] + sorted(
                overall["Dataset"].unique().tolist()
            )
        )

        filtered = overall.copy()

        if dataset != "All":

            filtered = filtered[
                filtered["Dataset"] == dataset
            ]

        display_table(
            filtered[[
                "Dataset",
                "Metric",
                "Point_Estimate",
                "CI_Lower",
                "CI_Upper",
                "CI_Width",
                "Valid_Iterations"
            ]].round(4)
        )

        download_table(
            filtered,
            "overall_confidence_intervals.csv"
        )

    with tab2:

        demographic = st.selectbox(
            "Demographic Group",
            list(DEMOGRAPHIC_LABELS),
            format_func=lambda value:
                DEMOGRAPHIC_LABELS[value],
            key="ci_demographic"
        )

        metric = st.selectbox(
            "Subgroup Metric",
            [
                "Recall",
                "Precision",
                "False_Positive_Rate",
                "False_Negative_Rate"
            ],
            format_func=lambda value:
                METRIC_LABELS[value],
            key="ci_metric"
        )

        show_figure(
            "confidence_intervals/"
            f"{demographic.lower()}_{metric.lower()}_ci.png"
        )

        filtered = subgroups[
            (
                subgroups["Demographic"]
                .astype(str)
                .str.lower()
                == demographic.lower()
            )
            & (subgroups["Metric"] == metric)
        ]

        display_table(
            filtered[[
                "Dataset",
                "Group",
                "Records",
                "Positive_Records",
                "Point_Estimate",
                "CI_Lower",
                "CI_Upper",
                "Valid_Iterations"
            ]].round(4)
        )

        download_table(
            filtered,
            f"confidence_{demographic.lower()}_{metric}.csv"
        )

    with tab3:

        st.subheader("Bootstrap Methodology")

        st.write(
            "**Method:**",
            metadata["confidence_interval_method"]
        )

        st.write(
            "**Minimum group size:**",
            metadata["minimum_group_size"]
        )

        st.write(
            "**Minimum class size:**",
            metadata["minimum_class_size"]
        )

        st.write(
            "**Random state:**",
            metadata["random_state"]
        )

        st.subheader("Excluded Low-Support Groups")

        display_table(
            read_report_csv(
                "confidence_intervals_skipped_groups.csv"
            )
        )

        st.subheader("Statistical Limitations")

        st.markdown("""
- Intervals are conditional on the fixed fitted model.
- Model training uncertainty is not included.
- Bootstrap resampling assumes independent records.
- Complex survey design and survey weights are not included.
- Multiple-comparison adjustments were not performed.
- No formal subgroup difference tests were performed.
- Both survey datasets were previously inspected.
        """)

    st.warning(
        "Confidence intervals describe statistical "
        "uncertainty under the selected assumptions. "
        "They are not individual clinical risk intervals "
        "and do not establish clinical validity."
    )


# ============================================================
# 14. About
# ============================================================

def render_about():

    st.title("About DiaNexora")

    show_logo(350)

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
- Understanding machine learning model behavior.
- Exploring associations in public health data.
- Comparing performance across survey years.
- Investigating demographic performance differences.
- Understanding statistical uncertainty.
- Supporting reproducible educational research.
    """)

    st.subheader("Potential Harms")

    st.markdown("""
- Misinterpreting model scores as clinical probabilities.
- False positive and false negative classifications.
- Misinterpreting SHAP contributions as medical causes.
- Overlooking demographic performance disparities.
- Overinterpreting confidence intervals.
- Using the model outside its intended research context.
    """)

    st.subheader("Data Sources")

    st.markdown("""
- [CDC BRFSS 2015 Dataset — Kaggle](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
- [UCI CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)
- [CDC BRFSS 2017 Dataset](https://www.cdc.gov/brfss/annual_data/annual_2017.html)
    """)

    st.subheader("Technologies")

    st.write(
        "Python, NumPy, Pandas, Scikit-learn, SHAP, "
        "Matplotlib, Joblib, Streamlit and unittest."
    )

    st.subheader("Scientific Limitations")

    st.markdown("""
- Diabetes status is based on self-reported survey responses.
- The datasets contain adult US survey respondents.
- The model does not predict future diabetes onset.
- Model scores are not calibrated clinical probabilities.
- SHAP contributions do not establish medical causality.
- External data preparation used complete-case selection.
- Excluding incomplete records may introduce selection bias.
- External validation uses a later release of the same survey.
- Both datasets were previously inspected during development.
- Threshold selection was retrospective.
- Survey weights and complex survey design were not incorporated.
- Demographic analysis does not establish algorithmic fairness.
- Bootstrap intervals do not include model training uncertainty.
- Multiple-comparison adjustments were not performed.
- No independent clinical validation has been performed.
    """)

    st.subheader("Software Verification")

    st.write(
        "The project includes automated tests for model "
        "integrity, dataset fingerprints, prediction "
        "reproducibility, SHAP explanations and report consistency."
    )

    st.caption(
        "Software verification does not establish "
        "clinical safety or clinical validity."
    )

    st.subheader("Future Work")

    st.markdown("""
- Improve model calibration.
- Investigate missing-data selection bias.
- Incorporate survey weights and complex survey design.
- Evaluate intersectional demographic groups.
- Quantify uncertainty from model training.
- Conduct formal subgroup difference analyses.
- Evaluate independent datasets under appropriate oversight.
    """)

    st.subheader("AI Usage Disclosure")

    st.write(
        "ChatGPT was used to assist with software "
        "development, testing, documentation and logo design."
    )

    st.write(
        "Individual prediction explanations are generated "
        "using deterministic SHAP-based rules, not a "
        "generative medical advice system."
    )

    st.divider()

    st.caption(
        "DiaNexora — Developed for the AI for Medicine Hackathon."
    )


# ============================================================
# 15. Page routing and error handling
# ============================================================

PAGES = {
    "Dashboard": render_dashboard,
    "Research Explorer": render_research_explorer,
    "Explainable AI": render_explainable_ai,
    "Model Performance": render_model_performance,
    "Demographic Analysis": render_demographic_analysis,
    "Confidence Intervals": render_confidence_intervals,
    "About": render_about
}

try:

    PAGES[page]()

except Exception as error:

    show_error(
        f"The {page} page could not be loaded.",
        error
    )