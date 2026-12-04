
import json
import hashlib
import joblib
import sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.calibration import calibration_curve

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)


# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = (
    BASE_DIR / "data/diabetes_binary_health_indicators_BRFSS2015.csv"
)

EXTERNAL_PATH = (
    BASE_DIR / "data/diabetes_external_2017.csv"
)

OPTIMIZATION_PATH = (
    BASE_DIR / "reports/optimization_metadata.json"
)

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "diabetes_model.joblib"

for directory in [REPORT_DIR, FIGURE_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

plt.style.use("default")


# 2. Required File Validation

for path in [TRAIN_PATH, EXTERNAL_PATH, OPTIMIZATION_PATH]:

    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


# 3. Load Optimization Metadata

with OPTIMIZATION_PATH.open("r", encoding="utf-8") as file:
    optimization = json.load(file)

MODEL_NAME = optimization["selected_model"]
BEST_PARAMS = optimization["best_parameters"]

TARGET_COL = optimization["target_column"]
FEATURE_COLS = optimization["feature_names"]

THRESHOLD = float(optimization["selected_threshold"])
RANDOM_STATE = optimization["random_state"]
CV_FOLDS = optimization["cv_folds"]

if MODEL_NAME != "Histogram Gradient Boosting":
    raise ValueError(f"Unsupported model: {MODEL_NAME}")

if not 0 < THRESHOLD < 1:
    raise ValueError("Invalid decision threshold.")

if len(FEATURE_COLS) != len(set(FEATURE_COLS)):
    raise ValueError("Duplicate feature names detected.")

if TARGET_COL in FEATURE_COLS:
    raise ValueError("Target leakage detected in feature names.")

print("\n--- Optimization Metadata ---")
print("Selected model:", MODEL_NAME)
print("Best parameters:", BEST_PARAMS)
print("Decision threshold:", THRESHOLD)
print("Random state:", RANDOM_STATE)
print("CV folds:", CV_FOLDS)
print("Selection metric:", optimization["selection_metric"])


# 4. Dataset Validation

FEATURE_RANGES = {
    "BMI": (12, 98),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "GenHlth": (1, 5),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
}


def validate_dataset(data, name):

    print(f"\n--- Validating {name} ---")

    required_columns = FEATURE_COLS + [TARGET_COL]

    if data.columns.duplicated().any():
        raise ValueError(f"{name}: Duplicate column names.")

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name}: Missing columns: {missing_columns}"
        )

    if data.empty:
        raise ValueError(f"{name}: Dataset is empty.")

    data = data[required_columns].copy()

    for column in required_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

    if data.isna().any().any():
        raise ValueError(f"{name}: Missing values detected.")

    if not np.isfinite(data.to_numpy()).all():
        raise ValueError(f"{name}: Non-finite values detected.")

    if set(data[TARGET_COL].unique()) != {0, 1}:
        raise ValueError(f"{name}: Invalid target classes.")

    for feature in FEATURE_COLS:

        if feature in FEATURE_RANGES:

            minimum, maximum = FEATURE_RANGES[feature]

            valid = (
                data[feature].between(minimum, maximum)
                & (data[feature] % 1 == 0)
            )

        else:
            valid = data[feature].isin([0, 1])

        if not valid.all():

            invalid_count = int((~valid).sum())

            raise ValueError(
                f"{name}: {invalid_count} invalid values "
                f"in {feature}"
            )

    # Preserve the original numeric feature representation
    data[FEATURE_COLS] = data[FEATURE_COLS].astype("float64")

    data[TARGET_COL] = data[TARGET_COL].astype(int)

    print("Records:", len(data))
    print("Features:", len(FEATURE_COLS))
    print("Missing values:", data.isna().sum().sum())
    print("Duplicate rows:", data.duplicated().sum())

    print("\nClass distribution:")
    print(data[TARGET_COL].value_counts())

    print("Dataset validation passed.")

    return data


# 5. Load Datasets

df = validate_dataset(
    pd.read_csv(TRAIN_PATH),
    "2015 BRFSS"
)

external = validate_dataset(
    pd.read_csv(EXTERNAL_PATH),
    "2017 BRFSS"
)

X = df[FEATURE_COLS]
y = df[TARGET_COL]

X_external = external[FEATURE_COLS]
y_external = external[TARGET_COL]


# 6. Reproduce Original Train-Test Split

groups = pd.util.hash_pandas_object(
    X,
    index=False
)

splitter = StratifiedGroupKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

groups_train = groups.iloc[train_idx]
groups_test = groups.iloc[test_idx]

if not set(groups_train).isdisjoint(set(groups_test)):
    raise RuntimeError("Feature-group leakage detected.")

if len(X_train) != optimization["training_records"]:
    raise RuntimeError("Training record count mismatch.")

if len(X_test) != optimization["reserved_test_records"]:
    raise RuntimeError("Test record count mismatch.")

if set(train_idx).intersection(test_idx):
    raise RuntimeError("Train-test index overlap detected.")

if len(train_idx) + len(test_idx) != len(df):
    raise RuntimeError("Incomplete train-test split.")

print("\n--- Dataset Split ---")
print("Training records:", len(X_train))
print("Internal test records:", len(X_test))
print("External validation records:", len(X_external))
print("Feature-group separation check passed.")

print("\nTraining class proportions:")
print(y_train.value_counts(normalize=True))

print("\nInternal test class proportions:")
print(y_test.value_counts(normalize=True))


# 7. Initialize Optimized Model

model = HistGradientBoostingClassifier(
    **BEST_PARAMS,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

print("\nTraining optimized model...", flush=True)

# Only 2015 training records are used for fitting
model.fit(X_train, y_train)

if list(model.classes_) != [0, 1]:
    raise RuntimeError("Unexpected model class ordering.")

print("Model training completed.")


# 8. Model Evaluation Function

def evaluate_model(name, X_data, y_data):

    scores = model.predict_proba(X_data)[:, 1]

    if not np.isfinite(scores).all():
        raise RuntimeError(f"{name}: Invalid model scores.")

    if not ((scores >= 0) & (scores <= 1)).all():
        raise RuntimeError(f"{name}: Scores outside valid range.")

    predictions = (scores >= THRESHOLD).astype(int)

    matrix = confusion_matrix(
        y_data,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0.0
    )

    negative_predictive_value = (
        tn / (tn + fn)
        if (tn + fn) > 0 else 0.0
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0 else 0.0
    )

    false_negative_rate = (
        fn / (fn + tp)
        if (fn + tp) > 0 else 0.0
    )

    metrics = {
        "Dataset": name,
        "Samples": int(len(y_data)),
        "Threshold": THRESHOLD,
        "Positive_Prevalence": float(y_data.mean()),
        "Accuracy": float(
            accuracy_score(y_data, predictions)
        ),
        "Balanced_Accuracy": float(
            balanced_accuracy_score(y_data, predictions)
        ),
        "Precision": float(
            precision_score(
                y_data, predictions, zero_division=0
            )
        ),
        "Recall": float(
            recall_score(
                y_data, predictions, zero_division=0
            )
        ),
        "Specificity": float(specificity),
        "Negative_Predictive_Value": float(
            negative_predictive_value
        ),
        "F1": float(
            f1_score(
                y_data, predictions, zero_division=0
            )
        ),
        "ROC_AUC": float(
            roc_auc_score(y_data, scores)
        ),
        "Average_Precision": float(
            average_precision_score(y_data, scores)
        ),
        "Brier_Score": float(
            brier_score_loss(y_data, scores)
        ),
        "Mean_Model_Score": float(scores.mean()),
        "False_Positive_Rate": float(false_positive_rate),
        "False_Negative_Rate": float(false_negative_rate),
        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp),
    }

    print(f"\n===== {name} =====")

    for metric, value in metrics.items():

        if metric == "Dataset":
            continue

        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(
        classification_report(
            y_data,
            predictions,
            labels=[0, 1],
            digits=4,
            zero_division=0
        )
    )

    return {
        "metrics": metrics,
        "scores": scores,
        "predictions": predictions,
        "actual": y_data.to_numpy(),
        "confusion_matrix": matrix,
    }


# 9. Internal and External Validation

internal_result = evaluate_model(
    "2015 Internal Test",
    X_test,
    y_test
)

external_result = evaluate_model(
    "2017 External Validation",
    X_external,
    y_external
)

evaluation_results = [
    internal_result,
    external_result,
]


# 10. Performance Comparison

results_df = pd.DataFrame([
    result["metrics"]
    for result in evaluation_results
])

RESULTS_PATH = REPORT_DIR / "external_validation_results.csv"

results_df.to_csv(
    RESULTS_PATH,
    index=False
)

comparison_metrics = [
    "Accuracy",
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "ROC_AUC",
    "Average_Precision",
    "Brier_Score",
]

comparison_rows = []

for metric in comparison_metrics:

    internal_value = internal_result["metrics"][metric]
    external_value = external_result["metrics"][metric]

    comparison_rows.append({
        "Metric": metric,
        "Internal_2015": internal_value,
        "External_2017": external_value,
        "Difference": external_value - internal_value,
    })

comparison_df = pd.DataFrame(comparison_rows)

COMPARISON_PATH = (
    REPORT_DIR / "external_performance_comparison.csv"
)

comparison_df.to_csv(
    COMPARISON_PATH,
    index=False
)

print("\n===== PERFORMANCE COMPARISON =====")
print(comparison_df.round(4).to_string(index=False))

print("\nResults saved:", RESULTS_PATH)
print("Comparison saved:", COMPARISON_PATH)


# 11. Figure Saving Function

def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    print("Figure saved:", path)

    plt.show()
    plt.close(fig)


# 12. ROC Curve

fig, ax = plt.subplots(figsize=(9, 7))

for result in evaluation_results:

    name = result["metrics"]["Dataset"]
    auc = result["metrics"]["ROC_AUC"]

    fpr, tpr, _ = roc_curve(
        result["actual"],
        result["scores"]
    )

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{name} (AUC={auc:.4f})"
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random classifier"
)

ax.set_title("Internal and External ROC Curves")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
ax.legend(loc="lower right")

save_figure(fig, "external_roc_curve.png")


# 13. Precision-Recall Curve

fig, ax = plt.subplots(figsize=(9, 7))

for result in evaluation_results:

    name = result["metrics"]["Dataset"]
    ap = result["metrics"]["Average_Precision"]

    precision, recall, _ = precision_recall_curve(
        result["actual"],
        result["scores"]
    )

    line, = ax.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{name} (AP={ap:.4f})"
    )

    ax.axhline(
        result["metrics"]["Positive_Prevalence"],
        linestyle="--",
        color=line.get_color(),
        alpha=0.6,
        label=f"{name} prevalence baseline"
    )

ax.set_title("Internal and External Precision-Recall Curves")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
ax.legend()

save_figure(fig, "external_precision_recall_curve.png")


# 14. Confusion Matrix Comparison

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)

for ax, result in zip(axes, evaluation_results):

    display = ConfusionMatrixDisplay(
        confusion_matrix=result["confusion_matrix"],
        display_labels=["Negative", "Positive"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    ax.set_title(result["metrics"]["Dataset"])

fig.suptitle(
    f"Confusion Matrices — Threshold {THRESHOLD:.2f}"
)

save_figure(fig, "external_confusion_matrices.png")


# 15. Normalized Confusion Matrices

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)

for ax, result in zip(axes, evaluation_results):

    matrix = result["confusion_matrix"]

    normalized_matrix = (
        matrix / matrix.sum(axis=1, keepdims=True)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=normalized_matrix,
        display_labels=["Negative", "Positive"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format=".2%"
    )

    display.im_.set_clim(0, 1)

    ax.set_title(result["metrics"]["Dataset"])

fig.suptitle("Row-Normalized Confusion Matrices")

save_figure(
    fig,
    "external_normalized_confusion_matrices.png"
)


# 16. Calibration Analysis

fig, ax = plt.subplots(figsize=(9, 7))

calibration_rows = []

for result in evaluation_results:

    name = result["metrics"]["Dataset"]

    fraction_positive, mean_score = calibration_curve(
        result["actual"],
        result["scores"],
        n_bins=10,
        strategy="uniform"
    )

    brier = result["metrics"]["Brier_Score"]

    ax.plot(
        mean_score,
        fraction_positive,
        marker="o",
        linewidth=2,
        label=f"{name} (Brier={brier:.4f})"
    )

    for score, fraction in zip(
        mean_score,
        fraction_positive
    ):

        calibration_rows.append({
            "Dataset": name,
            "Mean_Model_Score": float(score),
            "Observed_Positive_Fraction": float(fraction),
        })

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Perfect calibration"
)

ax.set_title("Calibration Assessment of Uncalibrated Scores")
ax.set_xlabel("Mean Model Score")
ax.set_ylabel("Observed Positive Fraction")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
ax.legend()

calibration_df = pd.DataFrame(calibration_rows)

calibration_df.to_csv(
    REPORT_DIR / "external_calibration_results.csv",
    index=False
)

save_figure(fig, "external_calibration_curve.png")


# 17. Model Score Distribution

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5),
    sharey=True
)

bins = np.linspace(0, 1, 31)

for ax, result in zip(axes, evaluation_results):

    actual = result["actual"]
    scores = result["scores"]

    ax.hist(
        scores[actual == 0],
        bins=bins,
        density=True,
        alpha=0.55,
        label="Recorded negative"
    )

    ax.hist(
        scores[actual == 1],
        bins=bins,
        density=True,
        alpha=0.55,
        label="Recorded positive"
    )

    ax.axvline(
        THRESHOLD,
        color="black",
        linestyle="--",
        label=f"Threshold ({THRESHOLD:.2f})"
    )

    ax.set_title(result["metrics"]["Dataset"])
    ax.set_xlabel("Model Score")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 1)
    ax.legend()
    ax.grid(alpha=0.2)

fig.suptitle("Model Score Distributions by Recorded Class")

save_figure(fig, "external_score_distributions.png")


# 18. Performance Comparison Figure

plot_metrics = [
    "Accuracy",
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "ROC_AUC",
    "Average_Precision",
]

plot_data = (
    comparison_df
    .set_index("Metric")
    .loc[plot_metrics, ["Internal_2015", "External_2017"]]
)

fig, ax = plt.subplots(figsize=(12, 8))

plot_data.plot(
    kind="barh",
    ax=ax,
    width=0.75
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

ax.set_title("Internal vs External Model Performance")
ax.set_xlabel("Metric Score")
ax.set_ylabel("Evaluation Metric")
ax.set_xlim(0, 1.10)
ax.grid(axis="x", alpha=0.3)
ax.legend(["2015 Internal", "2017 External"])
ax.invert_yaxis()

save_figure(fig, "external_performance_comparison.png")


# 19. File Fingerprinting

def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


dataset_fingerprints = {
    "training_dataset_sha256": calculate_sha256(TRAIN_PATH),
    "external_dataset_sha256": calculate_sha256(EXTERNAL_PATH),
    "optimization_metadata_sha256": calculate_sha256(
        OPTIMIZATION_PATH
    ),
}

split_fingerprints = {
    "training_indices_sha256": hashlib.sha256(
        np.asarray(train_idx, dtype="<i8").tobytes()
    ).hexdigest(),

    "test_indices_sha256": hashlib.sha256(
        np.asarray(test_idx, dtype="<i8").tobytes()
    ).hexdigest(),
}


# 20. Scientific Limitations

scientific_limitations = [
    "The target represents self-reported diabetes status.",
    "The model does not predict future diabetes onset.",
    "The datasets represent adult survey respondents.",
    "Survey weights were not used.",
    "The external dataset uses complete-case analysis.",
    "Record exclusion may introduce selection bias.",
    "Survey measurement differences may exist between years.",
    "External validation uses a later release of the same survey system.",
    "The model uses balanced class weights.",
    "Model scores are not calibrated clinical probabilities.",
    "Calibration analysis evaluates scores without recalibrating the model.",
    "Hyperparameter and threshold selection reused training CV folds.",
    "The threshold selection tolerance was defined retrospectively.",
    "Internal test results have been inspected during earlier development.",
    "External results have also been inspected previously.",
    "The evaluation does not constitute a new blinded validation.",
    "Reported metrics are point estimates without confidence intervals.",
    "False positive and false negative classifications remain possible.",
    "Similar performance across years does not establish clinical validity.",
    "Results are intended for research and educational use only.",
]


# 21. Save Model Artifact

model_artifact = {
    "model": model,
    "model_name": MODEL_NAME,
    "threshold": THRESHOLD,
    "feature_names": FEATURE_COLS,
    "target_column": TARGET_COL,
    "training_year": 2015,
    "external_validation_year": 2017,
    "random_state": RANDOM_STATE,
    "sklearn_version": sklearn.__version__,
    "best_parameters": BEST_PARAMS,
    "class_weight": "balanced",
    "training_records": int(len(X_train)),
    "internal_test_records": int(len(X_test)),
    "external_validation_records": int(len(X_external)),
    "selection_metric": optimization["selection_metric"],
    "threshold_selection_rule": optimization[
        "threshold_selection_rule"
    ],
    "internal_metrics": internal_result["metrics"],
    "external_metrics": external_result["metrics"],
    "dataset_fingerprints": dataset_fingerprints,
    "split_fingerprints": split_fingerprints,
    "scientific_limitations": scientific_limitations,
    "calibrated": False,
}

joblib.dump(
    model_artifact,
    MODEL_PATH,
    compress=3
)

print("\nModel saved:", MODEL_PATH)


# 22. Verify Saved Model

loaded_artifact = joblib.load(MODEL_PATH)

if loaded_artifact["feature_names"] != FEATURE_COLS:
    raise RuntimeError("Saved feature metadata mismatch.")

if loaded_artifact["threshold"] != THRESHOLD:
    raise RuntimeError("Saved threshold mismatch.")

if loaded_artifact["best_parameters"] != BEST_PARAMS:
    raise RuntimeError("Saved parameter mismatch.")

if loaded_artifact["sklearn_version"] != sklearn.__version__:
    raise RuntimeError("Scikit-learn version mismatch.")

for name, X_data, result in [
    ("Internal", X_test, internal_result),
    ("External", X_external, external_result),
]:

    loaded_scores = (
        loaded_artifact["model"]
        .predict_proba(X_data)[:, 1]
    )

    if not np.array_equal(
        result["scores"],
        loaded_scores
    ):
        raise RuntimeError(
            f"{name}: Saved model score mismatch."
        )

    loaded_predictions = (
        loaded_scores >= THRESHOLD
    ).astype(int)

    if not np.array_equal(
        result["predictions"],
        loaded_predictions
    ):
        raise RuntimeError(
            f"{name}: Saved model prediction mismatch."
        )

    print(f"{name} model verification passed.")

model_sha256 = calculate_sha256(MODEL_PATH)


# 23. Save Validation Metadata

validation_metadata = {
    "model_name": MODEL_NAME,
    "best_parameters": BEST_PARAMS,
    "class_weight": "balanced",
    "threshold": THRESHOLD,
    "random_state": RANDOM_STATE,
    "cv_folds": CV_FOLDS,
    "training_year": 2015,
    "external_validation_year": 2017,
    "training_records": int(len(X_train)),
    "internal_test_records": int(len(X_test)),
    "external_validation_records": int(len(X_external)),
    "feature_names": FEATURE_COLS,
    "target_column": TARGET_COL,
    "selection_metric": optimization["selection_metric"],
    "threshold_selection_rule": optimization[
        "threshold_selection_rule"
    ],
    "threshold_rule_retrospective": optimization[
        "threshold_rule_retrospective"
    ],
    "internal_metrics": internal_result["metrics"],
    "external_metrics": external_result["metrics"],
    "performance_differences": comparison_rows,
    "dataset_fingerprints": dataset_fingerprints,
    "split_fingerprints": split_fingerprints,
    "model_sha256": model_sha256,
    "sklearn_version": sklearn.__version__,
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "model_verification_passed": True,
    "calibrated": False,
    "scientific_limitations": scientific_limitations,
}

METADATA_PATH = (
    REPORT_DIR / "external_validation_metadata.json"
)

with METADATA_PATH.open("w", encoding="utf-8") as file:

    json.dump(
        validation_metadata,
        file,
        indent=4,
        allow_nan=False
    )

print("\nValidation metadata saved:", METADATA_PATH)


# 24. Final Summary

print("\n--- Model Summary ---")
print("Model:", MODEL_NAME)
print("Decision threshold:", THRESHOLD)
print("Feature count:", len(FEATURE_COLS))
print("Scikit-learn version:", sklearn.__version__)
print("Model SHA-256:", model_sha256)
print("Model verification: Successful")

print("\n--- Scientific Limitations ---")

for limitation in scientific_limitations:
    print(f"- {limitation}")

print("\nExternal validation completed successfully.")
