
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_score,
    cross_val_predict,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# 1. Configuration

DATA_PATH = Path("data/diabetes_binary_health_indicators_BRFSS2015.csv")

TARGET_COL = "Diabetes_binary"

FEATURE_COLS = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

RANDOM_STATE = 42


# 2. Load and prepare data

df = pd.read_csv(DATA_PATH)

required_columns = FEATURE_COLS + [TARGET_COL]

# Required column validation

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Missing value analysis

print("\n--- Missing Values ---")
print(df[required_columns].isnull().sum())

initial_rows = len(df)

df = df.dropna(subset=required_columns).copy()

print(f"\nRemoved rows: {initial_rows - len(df)}")

# Numeric data validation

for column in required_columns:

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Non-numeric column: {column}")

    if not np.isfinite(df[column]).all():
        raise ValueError(f"Non-finite values in {column}")

# Target validation before conversion

if set(df[TARGET_COL].unique()) != {0, 1}:
    raise ValueError("Invalid target classes detected.")

df[TARGET_COL] = df[TARGET_COL].astype(int)

# Feature value validation

feature_ranges = {
    "BMI": (12, 98),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "GenHlth": (1, 5),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
}

for feature in FEATURE_COLS:

    if feature in feature_ranges:

        minimum, maximum = feature_ranges[feature]

        valid = (
            df[feature].between(minimum, maximum)
            & (df[feature] % 1 == 0)
        )

    else:
        valid = df[feature].isin([0, 1])

    if not valid.all():
        raise ValueError(
            f"Invalid values detected in {feature}"
        )

print("\nData validation completed successfully.")

X = df[FEATURE_COLS]
y = df[TARGET_COL]

# Group identical feature rows

groups = pd.util.hash_pandas_object(X, index=False)

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

groups_train = groups.iloc[train_idx]
groups_test = groups.iloc[test_idx]

# Data leakage check

if set(groups_train).intersection(groups_test):
    raise ValueError(
        "Identical feature groups found in both splits."
    )

print("Feature-group separation check passed.")


# 3. Evaluation function

def evaluate_model(name, y_true, y_pred, y_prob):

    print(f"\n--- {name} ---")

    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1 Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_true, y_prob):.4f}")
    print(f"Average Precision: {average_precision_score(y_true, y_prob):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            digits=4,
            zero_division=0,
        )
    )


# 4. Baseline: Majority Class

baseline_model = DummyClassifier(
    strategy="most_frequent"
)

baseline_model.fit(X_train, y_train)

baseline_pred = baseline_model.predict(X_test)
baseline_prob = baseline_model.predict_proba(X_test)[:, 1]

evaluate_model(
    "Majority Class Baseline",
    y_test,
    baseline_pred,
    baseline_prob,
)


# 5. Standard Logistic Regression

standard_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),
)

standard_model.fit(X_train, y_train)

standard_pred = standard_model.predict(X_test)
standard_prob = standard_model.predict_proba(X_test)[:, 1]

evaluate_model(
    "Standard Logistic Regression",
    y_test,
    standard_pred,
    standard_prob,
)


# 6. Balanced Logistic Regression

balanced_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),
)

balanced_model.fit(X_train, y_train)

balanced_pred = balanced_model.predict(X_test)
balanced_prob = balanced_model.predict_proba(X_test)[:, 1]

evaluate_model(
    "Balanced Logistic Regression",
    y_test,
    balanced_pred,
    balanced_prob,
)


# 7. Group-Based 5-Fold Cross Validation

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

cv_scores = cross_val_score(
    balanced_model,
    X_train,
    y_train,
    groups=groups_train,
    cv=cv,
    scoring="roc_auc",
)

print("\n--- 5-Fold Cross Validation ---")

print(f"ROC-AUC Scores: {np.round(cv_scores, 4)}")
print(f"Mean ROC-AUC:   {cv_scores.mean():.4f}")
print(f"Std Deviation:  {cv_scores.std():.4f}")


# 8. Threshold Comparison (Training CV)

validation_prob = cross_val_predict(
    balanced_model,
    X_train,
    y_train,
    groups=groups_train,
    cv=cv,
    method="predict_proba",
)[:, 1]

print("\n--- Threshold Comparison (Training CV) ---")

for threshold in [0.30, 0.40, 0.50, 0.60, 0.70]:

    threshold_pred = (
        validation_prob >= threshold
    ).astype(int)

    print(f"\nThreshold: {threshold:.2f}")

    print(f"Accuracy:  {accuracy_score(y_train, threshold_pred):.4f}")
    print(f"Precision: {precision_score(y_train, threshold_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_train, threshold_pred, zero_division=0):.4f}")
    print(f"F1 Score:  {f1_score(y_train, threshold_pred, zero_division=0):.4f}")


# 9. Error Analysis (Balanced Logistic Regression)

results = X_test.copy()

results["actual"] = y_test.values
results["model_score"] = balanced_prob
results["pred"] = balanced_pred

results["correct"] = (
    results["actual"] == results["pred"]
)

borderline = results[
    (results["model_score"] >= 0.40) &
    (results["model_score"] <= 0.60)
]

errors = results[~results["correct"]]

false_positives = results[
    (results["actual"] == 0) &
    (results["pred"] == 1)
]

false_negatives = results[
    (results["actual"] == 1) &
    (results["pred"] == 0)
]

print("\n--- Balanced Logistic Regression Error Analysis ---")

print(f"\nBorderline Cases: {len(borderline)}")
print(borderline.head(8).to_string(index=False))

print(f"\nMisclassified Cases: {len(errors)}")
print(errors.head(8).to_string(index=False))

print(f"\nFalse Positives: {len(false_positives)}")
print(f"False Negatives: {len(false_negatives)}")


# 10. Dataset Summary

print("\n--- Dataset Summary ---")

print(f"Rows used: {len(df)}")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")
print(f"Number of features: {len(FEATURE_COLS)}")
print(f"Duplicate rows: {df.duplicated().sum()}")

print("\nClass Distribution:")
print(y.value_counts())

print("\nTraining Class Distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting Class Distribution:")
print(y_test.value_counts(normalize=True))


# 11. Scientific Limitations

print("\n--- Scientific Limitations ---")

print("- The target represents self-reported diabetes status.")
print("- Model scores are not calibrated clinical probabilities.")
print("- Classification does not establish medical causality.")
print("- The model does not predict future diabetes onset.")
print("- Results are intended for research and educational use.")
