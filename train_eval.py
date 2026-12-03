
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# 1. Configuration

DATA_PATH = Path("data/VBT_Diyabet_Veriler2.csv")

TARGET_COL = "Outcome"

FEATURE_COLS = [
    "Pregnancies",
    "Glucose",
    "Insulin",
    "BMI",
    "Age",
]

ZERO_AS_MISSING_COLS = ["Insulin", "BMI"]

RANDOM_STATE = 42


# 2. Load and prepare data

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()

df[TARGET_COL] = df[TARGET_COL].round().astype(int)

X = df[FEATURE_COLS]
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,
)


# 3. Evaluation function

def evaluate_model(name, y_true, y_pred, y_prob):

    print(f"\n--- {name} ---")

    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1 Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_true, y_prob):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))


# 4. Baseline: Glucose threshold

baseline_pred = (X_test["Glucose"] >= 126).astype(int)

baseline_score = X_test["Glucose"]

evaluate_model(
    "Baseline - Glucose Threshold",
    y_test,
    baseline_pred,
    baseline_score,
)


# 5. Raw Logistic Regression

raw_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),
)

raw_model.fit(X_train, y_train)

raw_pred = raw_model.predict(X_test)
raw_prob = raw_model.predict_proba(X_test)[:, 1]

evaluate_model(
    "Raw Logistic Regression",
    y_test,
    raw_pred,
    raw_prob,
)


# 6. Imputed Logistic Regression

X_train_imp = X_train.copy()
X_test_imp = X_test.copy()

X_train_imp[ZERO_AS_MISSING_COLS] = (
    X_train_imp[ZERO_AS_MISSING_COLS].replace(0, np.nan)
)

X_test_imp[ZERO_AS_MISSING_COLS] = (
    X_test_imp[ZERO_AS_MISSING_COLS].replace(0, np.nan)
)

imp_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),
)

imp_model.fit(X_train_imp, y_train)

imp_pred = imp_model.predict(X_test_imp)
imp_prob = imp_model.predict_proba(X_test_imp)[:, 1]

evaluate_model(
    "Imputed Logistic Regression",
    y_test,
    imp_pred,
    imp_prob,
)


# 7. Stratified 5-Fold Cross Validation

cv_scores = cross_val_score(
    imp_model,
    X_train_imp,
    y_train,
    cv=5,
    scoring="roc_auc",
)

print("\n--- 5-Fold Cross Validation ---")
print(f"ROC-AUC Scores: {np.round(cv_scores, 4)}")
print(f"Mean ROC-AUC:   {cv_scores.mean():.4f}")
print(f"Std Deviation:  {cv_scores.std():.4f}")


# 8. Threshold comparison

print("\n--- Threshold Comparison (Test Set) ---")

for threshold in [0.40, 0.50, 0.60]:

    threshold_pred = (imp_prob >= threshold).astype(int)

    print(f"\nThreshold: {threshold:.2f}")
    print(f"Accuracy: {accuracy_score(y_test, threshold_pred):.4f}")
    print(f"Precision: {precision_score(y_test, threshold_pred, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_test, threshold_pred, zero_division=0):.4f}")
    print(f"F1 Score: {f1_score(y_test, threshold_pred, zero_division=0):.4f}")


# 9. Error analysis

results = X_test.copy()

results["actual"] = y_test.values
results["prob_1"] = imp_prob.round(4)
results["pred"] = imp_pred
results["correct"] = results["actual"] == results["pred"]

borderline = results[
    (results["prob_1"] >= 0.40) &
    (results["prob_1"] <= 0.60)
]

errors = results[~results["correct"]]

print(f"\nBorderline Cases: {len(borderline)}")
print(borderline.head(8).to_string(index=False))

print(f"\nMisclassified Cases: {len(errors)}")
print(errors.head(8).to_string(index=False))


# 10. Dataset summary

print("\n--- Dataset Summary ---")

print(f"Rows used: {len(df)}")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")

print("\nClass Distribution:")
print(y.value_counts())
