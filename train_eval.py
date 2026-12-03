from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/VBT_Diyabet_Veriler2.csv")
TARGET_COL = "Outcome"
FEATURE_COLS = ["Pregnancies", "Glucose", "Insulin", "BMI", "Age"]
ZERO_AS_MISSING_COLS = ["Insulin", "BMI"]

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()
df[TARGET_COL] = df[TARGET_COL].round().astype(int)

X = df[FEATURE_COLS]
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 1) Baseline: Simple glucose threshold rule
baseline_pred = (X_test["Glucose"] >= 126).astype(int)
baseline_acc = accuracy_score(y_test, baseline_pred)

# 2) Raw Model: Standardized Logistic Regression on raw values
raw_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42),
)
raw_model.fit(X_train, y_train)
raw_pred = raw_model.predict(X_test)
raw_acc = accuracy_score(y_test, raw_pred)

# 3) Imputed Model: Treat 0 in Insulin/BMI as missing -> median imputation -> scale -> logreg
X_train_imp = X_train.copy()
X_test_imp = X_test.copy()
X_train_imp[ZERO_AS_MISSING_COLS] = X_train_imp[ZERO_AS_MISSING_COLS].replace(0, np.nan)
X_test_imp[ZERO_AS_MISSING_COLS] = X_test_imp[ZERO_AS_MISSING_COLS].replace(0, np.nan)

imp_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42),
)
imp_model.fit(X_train_imp, y_train)
imp_pred = imp_model.predict(X_test_imp)
imp_prob = imp_model.predict_proba(X_test_imp)[:, 1]
imp_acc = accuracy_score(y_test, imp_pred)

print(f"Rows used: {len(df)} | Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Baseline Accuracy (Glucose >= 126):       {baseline_acc:.4f}")
print(f"Raw Model Accuracy (Logistic Regression): {raw_acc:.4f}")
print(f"Imputed Model Accuracy (0->NaN + Median): {imp_acc:.4f}\n")

print("--- Classification Report (Imputed Model on Test Set) ---")
print(classification_report(y_test, imp_pred, digits=4))

results = X_test.copy()
results["actual"] = y_test.values
results["prob_1"] = imp_prob.round(4)
results["pred"] = imp_pred
results["baseline_pred"] = baseline_pred.values
results["correct"] = results["actual"] == results["pred"]

borderline = results[(results["prob_1"] >= 0.40) & (results["prob_1"] <= 0.60)]
print(f"--- Borderline Cases (0.40 <= prob <= 0.60): {len(borderline)} ---")
print(borderline.head(8).to_string(index=False))

errors = results[~results["correct"]]
print(f"\n--- Misclassified Cases (Imputed Model): {len(errors)} ---")
print(errors.head(8).to_string(index=False))